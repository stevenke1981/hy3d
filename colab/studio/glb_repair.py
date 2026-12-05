"""Conservative triangle repairs that leave all non-index GLB data intact."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
import struct
from typing import Any, Iterable

import numpy as np

OPERATIONS = ("clean_triangles", "close_small_holes")
MAX_GLB_BYTES = 64 * 1024**2
MAX_VERTICES = 1_500_000  # Also bounds the packed vertex IDs used by the topology scan.
MAX_TRIANGLES = 1_000_000
MAX_HOLES_PER_MESH = 32
MAX_HOLE_EDGES = 12
MAX_BOUNDARY_SCAN = 100_000


class RepairError(ValueError):
    """The input cannot be repaired as a supported, self-contained GLB."""


@dataclass
class _Primitive:
    index: int
    points: np.ndarray
    faces: np.ndarray
    clean_faces: np.ndarray
    degenerate: int
    duplicate: int
    deforming_zero_area: int
    holes: list[np.ndarray] = field(default_factory=list)


@dataclass
class _Mesh:
    index: int
    primitives: list[_Primitive]
    skipped: int


@dataclass
class Analysis:
    payload: bytes
    report: dict[str, Any]
    available_operations: tuple[str, ...]
    _document: dict[str, Any]
    _binary: memoryview
    _meshes: list[_Mesh]


def _list(document: dict, name: str) -> list:
    value = document.get(name, [])
    if not isinstance(value, list) or any(not isinstance(item, dict) for item in value):
        raise RepairError(f"GLB 的 {name} 資料格式無效。")
    return value


def _integer(value: Any, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise RepairError("GLB 網格的數值欄位格式錯誤。")
    return value


def _item(values: list, index: Any) -> dict:
    offset = _integer(index)
    if offset >= len(values):
        raise RepairError("GLB 參照了不存在的資料位置。")
    return values[offset]


def _reject_constant(_value: str) -> None:
    raise ValueError("Nonfinite JSON number")


def _finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite JSON number")
    return result


def _extensions(entry: dict) -> dict:
    value = entry.get("extensions", {})
    if not isinstance(value, dict):
        raise RepairError("GLB 的延伸資料格式無效。")
    return value


def _unpack(payload: bytes, size_limit: int) -> tuple[dict, memoryview]:
    if not 36 <= len(payload) <= size_limit:
        raise RepairError("GLB 檔案太大或格式不完整。")
    magic, version, total, json_size, json_tag = struct.unpack_from("<4sIII4s", payload)
    if (
        (magic, version, total, json_tag) != (b"glTF", 2, len(payload), b"JSON")
        or not 4 <= json_size <= min(len(payload) - 28, 4 * 1024**2)
        or json_size % 4
    ):
        raise RepairError("上傳檔案需要是完整的 GLB 2.0。")
    cursor = 20 + json_size
    binary_size, binary_tag = struct.unpack_from("<I4s", payload, cursor)
    cursor += 8
    if binary_tag != b"BIN\x00" or binary_size % 4 or cursor + binary_size != len(payload):
        raise RepairError("請使用包含標準內嵌 BIN 區塊的 GLB。")
    try:
        document = json.loads(
            payload[20:20 + json_size].decode("utf-8"),
            parse_constant=_reject_constant, parse_float=_finite_float,
        )
    except (ValueError, RecursionError) as error:
        raise RepairError("GLB 的場景資訊無法讀取。") from error
    if not isinstance(document, dict) or not _list(document, "meshes"):
        raise RepairError("GLB 裡沒有可檢查的網格。")
    asset = document.get("asset")
    if not isinstance(asset, dict) or asset.get("version") != "2.0":
        raise RepairError("GLB 場景須使用 glTF 2.0。")
    buffers = _list(document, "buffers")
    if len(buffers) != 1 or "uri" in buffers[0]:
        raise RepairError("請先將幾何和貼圖內嵌在同一個 GLB。")
    declared = _integer(buffers[0].get("byteLength"), 1)
    if not 0 <= binary_size - declared <= 3:
        raise RepairError("GLB 內嵌緩衝區大小不符。")
    views = _list(document, "bufferViews")
    for view in views:
        offset = _integer(view.get("byteOffset", 0))
        length = _integer(view.get("byteLength"), 1)
        if _integer(view.get("buffer")) != 0 or offset + length > declared:
            raise RepairError("GLB 內嵌資料的位置超出緩衝區。")
    for image in _list(document, "images"):
        if "uri" in image:
            raise RepairError("請先將貼圖內嵌在同一個 GLB。")
        _item(views, image.get("bufferView"))
    return document, memoryview(payload)[cursor:]


def _dense_view(views: list, accessor: dict) -> dict | None:
    if "sparse" in accessor or "bufferView" not in accessor:
        return None
    view = _item(views, accessor["bufferView"])
    extensions = _extensions(view)
    if "EXT_meshopt_compression" in extensions or "KHR_meshopt_compression" in extensions:
        return None
    return view


def _read_accessor(
    binary: memoryview, view: dict, accessor: dict, dtype: str, columns: int
) -> np.ndarray:
    component_bytes = np.dtype(dtype).itemsize
    row_bytes = columns * component_bytes
    stride = _integer(view.get("byteStride", row_bytes), row_bytes)
    if "byteStride" in view and (columns == 1 or stride > 252 or stride % 4):
        raise RepairError("GLB 網格的資料排列無效。")
    offset = _integer(accessor.get("byteOffset", 0))
    count = _integer(accessor.get("count"), 1)
    absolute_offset = _integer(view.get("byteOffset", 0)) + offset
    if (
        offset % component_bytes or absolute_offset % component_bytes
        or offset + (count - 1) * stride + row_bytes > view["byteLength"]
    ):
        raise RepairError("GLB 網格位置或索引超出內嵌資料。")
    return np.ndarray(
        (count, columns), dtype=dtype, buffer=binary,
        offset=absolute_offset, strides=(stride, component_bytes),
    )


def _triangle_cross(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (points[faces[:, corner]].astype(np.float64) for corner in range(3))
    return np.cross(b - a, c - a)


def _clean_faces(
    points: np.ndarray, faces: np.ndarray, deforming: bool
) -> tuple[np.ndarray, int, int, int]:
    # A skin or morph can open a rest-pose collinear triangle with distinct vertex IDs.
    # Repeated IDs cannot acquire area under any deformation.
    zero_area = ~np.any(_triangle_cross(points, faces) != 0, axis=1)
    if deforming:
        repeated_index = np.any(faces == np.roll(faces, -1, axis=1), axis=1)
        preserve = int(np.count_nonzero(zero_area & ~repeated_index))
        complete = faces[~repeated_index]
    else:
        preserve = 0
        complete = faces[~zero_area]
    # Rotate winding-equivalent triangles to the same key. Opposite faces may be intentional.
    ordered = np.take_along_axis(complete, (complete.argmin(axis=1)[:, None] + np.arange(3)) % 3, axis=1)
    ordered = ordered.astype(np.uint64, copy=False)
    key = (ordered[:, 0] << 42) | (ordered[:, 1] << 21) | ordered[:, 2]
    _, keep = np.unique(key, return_index=True)
    return complete[np.sort(keep)], len(faces) - len(complete), len(complete) - len(keep), preserve


def _load_meshes(document: dict, binary: memoryview) -> list[_Mesh]:
    views, accessors = _list(document, "bufferViews"), _list(document, "accessors")
    meshes = []
    vertex_total = face_total = 0
    index_formats = {5121: "u1", 5123: "<u2", 5125: "<u4"}
    for mesh_index, mesh in enumerate(document["meshes"]):
        primitives = _list(mesh, "primitives")
        if not primitives:
            raise RepairError("GLB 含有空白網格。")
        supported = []
        for primitive_index, primitive in enumerate(primitives):
            mode = _integer(primitive.get("mode", 4))
            if mode > 6:
                raise RepairError("GLB 的網格繪製模式無效。")
            if mode != 4 or "KHR_draco_mesh_compression" in _extensions(primitive):
                continue
            attributes = primitive.get("attributes")
            if not isinstance(attributes, dict) or "POSITION" not in attributes:
                raise RepairError("GLB 的三角網格沒有頂點座標。")
            pos = _item(accessors, attributes["POSITION"])
            if pos.get("type") != "VEC3":
                raise RepairError("GLB 的頂點座標維度無效。")
            pos_view = _dense_view(views, pos)
            if pos_view is None or pos.get("componentType") != 5126:
                continue
            point_count = _integer(pos.get("count"), 1)
            if "indices" in primitive:
                indices = _item(accessors, primitive["indices"])
                if indices.get("type") != "SCALAR" or indices.get("normalized"):
                    raise RepairError("GLB 的頂點索引格式無效。")
                index_view = _dense_view(views, indices)
                if index_view is None:
                    continue
                dtype = index_formats.get(_integer(indices.get("componentType")))
                if dtype is None:
                    raise RepairError("GLB 的頂點索引格式無效。")
                index_count = _integer(indices.get("count"), 1)
            else:
                indices = index_view = dtype = None
                index_count = point_count
            vertex_total += point_count
            face_total += index_count // 3
            if index_count % 3:
                raise RepairError("GLB 的三角索引長度不正確。")
            if vertex_total > MAX_VERTICES or face_total > MAX_TRIANGLES:
                raise RepairError("GLB 網格超過 150 萬頂點或 100 萬三角面。")
            points = _read_accessor(binary, pos_view, pos, "<f4", 3)
            if not np.isfinite(points).all():
                raise RepairError("GLB 含有無效的頂點座標。")
            if indices is None:
                raw = np.arange(point_count, dtype=np.uint32)
            else:
                data = _read_accessor(binary, index_view, indices, dtype, 1).ravel()
                # glTF prohibits the component type's primitive-restart value.
                if int(data.max()) >= min(point_count, np.iinfo(dtype).max):
                    raise RepairError("GLB 含有超出網格範圍的頂點索引。")
                raw = data.astype(np.uint32, copy=False)
            faces = raw.reshape(-1, 3)
            deforming = "JOINTS_0" in attributes or bool(primitive.get("targets"))
            clean, degenerate, duplicate, preserved = _clean_faces(points, faces, deforming)
            supported.append(_Primitive(primitive_index, points, faces, clean, degenerate, duplicate, preserved))
        meshes.append(_Mesh(mesh_index, supported, len(primitives) - len(supported)))
    return meshes


def _edge_key(start, end) -> np.ndarray:
    return (np.minimum(start, end).astype(np.uint64) << 32) | np.maximum(start, end).astype(np.uint64)


def _boundary_rings(start, end, edges, unsafe_vertices):
    # Directed boundaries with exactly one incoming and one outgoing edge can form a cap.
    incoming = Counter(int(end[edge]) for edge in edges)
    outgoing: dict[int, int] = {}
    for edge in edges:
        point = int(start[edge])
        outgoing[point] = -1 if point in outgoing else int(edge)
    visited = set()
    for first in outgoing:
        ring = []
        point = first
        while point not in visited and point not in unsafe_vertices and incoming[point] == 1:
            edge = outgoing.get(point, -1)
            if edge < 0:
                break
            visited.add(point)
            ring.append(edge)
            point = int(end[edge])
        if point == first and 3 <= len(ring) <= MAX_HOLE_EDGES:
            yield np.asarray(ring, dtype=np.intp)


def _cap_ring(points: np.ndarray, adjacent: np.ndarray, diameter: float) -> bool:
    offsets = points - points[0]
    span = float(np.linalg.norm(np.ptp(points, axis=0)))
    if span <= 0 or span > 0.12 * diameter:
        return False
    area_vector = np.cross(offsets, np.roll(offsets, -1, axis=0)).sum(axis=0)
    length = np.linalg.norm(area_vector)
    tolerance = span**2 * 1e-8
    if length <= tolerance:
        return False
    normal = area_vector / length
    if np.max(np.abs(offsets @ normal)) > 0.035 * span:
        return False
    # Compare the cap to its neighboring face normals. This rejects open cuffs,
    # cylinder ends and the outer boundary of a planar surface.
    if np.any(adjacent @ normal < 0.70 * np.linalg.norm(adjacent, axis=1)):
        return False
    lines = np.roll(offsets, -1, axis=0) - offsets
    for corner, line in enumerate(lines):
        sides = np.cross(line, offsets - offsets[corner]) @ normal
        corners = (np.arange(len(offsets)) - corner) % len(offsets)
        if np.any(sides[corners > 1] <= tolerance):
            return False
    return True


def _inspect_topology(mesh: _Mesh) -> tuple[int, int, bool]:
    primitives = [prim for prim in mesh.primitives if len(prim.clean_faces)]
    if not primitives:
        return 0, 0, False

    # Position-based topology prevents exact UV, normal and material seams from
    # being mistaken for physical holes. Original attribute indices are never welded.
    points = np.concatenate([prim.points for prim in primitives])
    unique, vertex_ids = np.unique(points, axis=0, return_inverse=True)
    vertex_ids = vertex_ids.reshape(-1)
    canonical_faces = []
    topology_faces = []
    offset = 0
    for primitive in primitives:
        faces = primitive.clean_faces
        if primitive.deforming_zero_area:
            faces = faces[np.any(_triangle_cross(primitive.points, faces) != 0, axis=1)]
        topology_faces.append(faces)
        canonical_faces.append(vertex_ids[offset + faces])
        offset += len(primitive.points)
    triangles = np.concatenate(canonical_faces)

    start = triangles.ravel()
    end = np.roll(triangles, -1, axis=1).ravel()
    edge_keys, first, counts = np.unique(_edge_key(start, end), return_index=True, return_counts=True)
    boundary = first[counts == 1]
    bad = first[counts > 2]
    if mesh.skipped or not len(boundary) or len(boundary) > MAX_BOUNDARY_SCAN:
        return len(boundary), len(bad), len(boundary) > MAX_BOUNDARY_SCAN
    unsafe_vertices = set(start[bad].tolist()) | set(end[bad].tolist())
    diameter = float(np.linalg.norm(np.ptp(unique.astype(np.float64), axis=0)))
    last_face = np.cumsum([len(faces) for faces in topology_faces])
    cap_count = 0
    for ring in _boundary_rings(start, end, boundary, unsafe_vertices):
        face_ids, corners = np.divmod(ring, 3)
        owners = np.searchsorted(last_face, face_ids, side="right")
        owner = int(owners[0])
        if np.any(owners != owner):
            continue
        primitive = primitives[owner]
        if primitive.deforming_zero_area:
            continue
        faces = topology_faces[owner][face_ids - (last_face[owner - 1] if owner else 0)]
        raw = faces[np.arange(len(ring)), corners]
        next_raw = faces[np.arange(len(ring)), (corners + 1) % 3]
        if not np.array_equal(next_raw, np.roll(raw, -1)):
            continue
        reverse = raw[::-1]
        adjacent = _triangle_cross(primitive.points, faces)
        if not _cap_ring(primitive.points[reverse].astype(np.float64), adjacent, diameter):
            continue
        cap_vertices = start[ring][::-1]
        diagonals = _edge_key(cap_vertices[0], cap_vertices[2:-1])
        offsets = np.searchsorted(edge_keys, diagonals)
        if np.any(edge_keys[np.minimum(offsets, len(edge_keys) - 1)] == diagonals):
            continue
        primitive.holes.append(np.column_stack((
            np.full(len(reverse) - 2, reverse[0], dtype=np.uint32), reverse[1:-1], reverse[2:],
        )))
        cap_count += 1
        if cap_count >= MAX_HOLES_PER_MESH:
            break
    return len(boundary), len(bad), False


def _analyze(payload: bytes, size_limit: int) -> Analysis:
    document, binary = _unpack(payload, size_limit)
    meshes = _load_meshes(document, binary)
    primitives = [prim for mesh in meshes for prim in mesh.primitives]
    topology = [_inspect_topology(mesh) for mesh in meshes]
    holes = sum(len(prim.holes) for prim in primitives)
    preserved = sum(prim.deforming_zero_area for prim in primitives)
    skipped = sum(mesh.skipped for mesh in meshes)
    warnings = []
    if skipped:
        warnings.append("部分網格採用壓縮、稀疏資料或非三角繪製模式，已保留原樣。")
    if any(not len(prim.clean_faces) for prim in primitives):
        warnings.append("部分網格只含退化三角面，保留原檔並交由人工檢查。")
    if preserved:
        warnings.append("為保護蒙皮及形變，已保留部分僅在靜止姿勢下沒有面積的三角面。")
    if any(boundary_count > 0 for _, boundary_count, _ in topology):
        warnings.append("模型含重合位置的非流形邊，工作臺會避開這些區域。")
    if any(limited for _, _, limited in topology):
        warnings.append("部分網格的開放邊界過多，請人工檢查。")
    report = {
        "triangles": sum(len(prim.faces) for prim in primitives),
        "degenerate_triangles": sum(prim.degenerate for prim in primitives),
        "duplicate_triangles": sum(prim.duplicate for prim in primitives),
        "deforming_zero_area_triangles": preserved,
        "boundary_edges": sum(boundary for boundary, _, _ in topology),
        "nonmanifold_edges": sum(nonmanifold for _, nonmanifold, _ in topology),
        "repairable_holes": holes,
        "supported_primitives": len(primitives),
        "skipped_primitives": skipped,
        "skins": len(_list(document, "skins")),
        "animations": len(_list(document, "animations")),
        "embedded_images": len(_list(document, "images")),
        "warnings": warnings,
    }
    can_clean = any(0 < len(prim.clean_faces) < len(prim.faces) for prim in primitives)
    available = tuple(op for op, possible in zip(OPERATIONS, (can_clean, holes > 0)) if possible)
    return Analysis(payload, report, available, document, binary, meshes)


def analyze(payload: bytes) -> Analysis:
    """Read an embedded GLB and count defects. Boundary counts use virtual cleaned faces."""
    return _analyze(payload, MAX_GLB_BYTES)


def _append_indices(document: dict, binary: bytearray, faces: np.ndarray) -> int:
    largest = int(faces.max())
    dtype, accessor_type = ("<u2", 5123) if largest < 65535 else ("<u4", 5125)
    packed = faces.astype(dtype, copy=False).tobytes()
    view_index = len(document["bufferViews"])
    document["bufferViews"].append({
        "buffer": 0, "byteOffset": len(binary), "byteLength": len(packed), "target": 34963,
    })
    binary.extend(packed)
    binary.extend(b"\x00" * (-len(binary) % 4))
    accessors = document["accessors"]
    accessors.append({
        "bufferView": view_index, "componentType": accessor_type,
        "type": "SCALAR", "count": int(faces.size), "min": [int(faces.min())], "max": [largest],
    })
    return len(accessors) - 1


def _pack(document: dict, binary: bytearray) -> bytes:
    document["buffers"][0]["byteLength"] = len(binary)
    header = json.dumps(document, ensure_ascii=True, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    result = struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary), len(header), b"JSON")
    return b"".join((result, header, struct.pack("<I4s", len(binary), b"BIN\x00"), binary))


def repair(analysis: Analysis, operations: Iterable[str]) -> tuple[bytes, dict[str, Any]]:
    """Append corrected index data, then verify defect counts and original BIN bytes."""
    selected = frozenset(operations)
    if not selected.issubset(OPERATIONS):
        raise RepairError("請選擇工作臺支援的修復操作。")
    before = analysis.report
    report = {
        "before": before, "after": before, "changed": False, "applied_operations": [],
        "holes_closed": 0, "triangles_removed": 0, "warnings": list(before["warnings"]),
    }
    modifications = []
    removed = added = degenerate = duplicate = holes = 0
    for mesh in analysis._meshes:
        for primitive in mesh.primitives:
            clean = primitive.clean_faces
            cleaning = "clean_triangles" in selected and 0 < len(clean) < len(primitive.faces)
            faces = clean if cleaning else primitive.faces
            caps = primitive.holes if "close_small_holes" in selected else []
            if caps and len(faces) == len(clean):
                faces = np.concatenate((faces, *caps))
                holes += len(caps)
                added += sum(len(cap) for cap in caps)
            elif caps:
                report["warnings"].append("先清理退化與重複三角面，才可封補相鄰的小孔。")
                caps = []
            if cleaning:
                degenerate += primitive.degenerate
                duplicate += primitive.duplicate
                removed += len(primitive.faces) - len(clean)
            if cleaning or caps:
                modifications.append((mesh.index, primitive.index, faces))
    if not modifications:
        return analysis.payload, report
    document = deepcopy(analysis._document)
    binary = bytearray(analysis._binary)
    for mesh_index, primitive_index, faces in modifications:
        accessor = _append_indices(document, binary, faces)
        document["meshes"][mesh_index]["primitives"][primitive_index]["indices"] = accessor
    candidate = _pack(document, binary)
    checked = _analyze(candidate, MAX_GLB_BYTES + 16 * 1024**2)
    after = checked.report
    if (
        checked._binary[:len(analysis._binary)] != analysis._binary
        or after["triangles"] != before["triangles"] - removed + added
        or after["degenerate_triangles"] != before["degenerate_triangles"] - degenerate
        or after["duplicate_triangles"] != before["duplicate_triangles"] - duplicate
        or after["nonmanifold_edges"] > before["nonmanifold_edges"]
        or after["boundary_edges"] > before["boundary_edges"]
        or (holes and after["boundary_edges"] == before["boundary_edges"])
    ):
        report["warnings"].append("修補候選未通過回讀驗證，已保留原模型。")
        return analysis.payload, report
    applied = []
    if removed:
        applied.append("clean_triangles")
    if holes:
        applied.append("close_small_holes")
    report.update(
        after=after, changed=True, applied_operations=applied, holes_closed=holes,
        triangles_removed=removed,
    )
    return candidate, report