"""Verify that conservative GLB repair fixes known defects and keeps non-index data."""

import json
from pathlib import Path
import struct
import sys
import unittest
import zlib

from studio.glb_repair import OPERATIONS, RepairError, analyze, repair


def whole_glb(doc, blob):
    header = json.dumps(doc, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return (
        struct.pack("<4sIII4s", b"glTF", 2, len(header) + len(blob) + 28, len(header), b"JSON")
        + header + struct.pack("<I4s", len(blob), b"BIN\x00") + blob
    )


def png_component(tag, contents):
    return (
        struct.pack(">I", len(contents)) + tag + contents
        + struct.pack(">I", zlib.crc32(tag + contents))
    )


def geometry(*, hole=False, open_cuff=False):
    size = 12
    layer = (size + 1) ** 2
    points = [
        (float(x), float(y), float(z))
        for z in (0, 1) for y in range(size + 1) for x in range(size + 1)
    ]
    faces = []
    for y in range(size):
        for x in range(size):
            a = y * (size + 1) + x
            b, c, d = a + 1, a + size + 2, a + size + 1
            if not open_cuff:
                faces += [(a, c, b), (a, d, c)]
            if not hole or (x, y) != (size // 2, size // 2):
                faces += [(a + layer, b + layer, c + layer), (a + layer, c + layer, d + layer)]
    rim = (
        list(range(size))
        + [y * (size + 1) + size for y in range(size)]
        + [size * (size + 1) + x for x in range(size, 0, -1)]
        + [y * (size + 1) for y in range(size, 0, -1)]
    )
    for a, b in zip(rim, rim[1:] + rim[:1]):
        faces += [(a, b, b + layer), (a, b + layer, a + layer)]
    if open_cuff:
        points = [(x / size, y / size, z * 100) for x, y, z in points]
    return points, faces


def fixture(*, defect=False, open_cuff=False, two_materials=False, collinear=False):
    points, faces = geometry(hole=defect, open_cuff=open_cuff)
    if defect:
        first = faces[0]
        faces += [(0, 0, 1), (first[1], first[2], first[0])]
    if collinear:
        faces += [(0, 1, 2)]
    blob = bytearray()
    doc = {
        "asset": {"version": "2.0"}, "buffers": [], "bufferViews": [], "accessors": [],
        "scenes": [{"nodes": [0, 1]}], "scene": 0,
        "nodes": [{"mesh": 0, "skin": 0}, {"name": "joint"}],
    }

    def view(payload):
        index = len(doc["bufferViews"])
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(payload)})
        blob.extend(payload)
        blob.extend(b"\x00" * (-len(blob) % 4))
        return index

    def accessor(typ, component_type, encoding, rows, **properties):
        data = b"".join(struct.pack(encoding, *row) for row in rows)
        buffer = view(data)
        own = len(doc["accessors"])
        doc["accessors"].append({
            "bufferView": buffer, "type": typ, "componentType": component_type,
            "count": len(rows), **properties,
        })
        return own

    normal = accessor("VEC3", 5126, "<fff", [(0, 0, 1)] * len(points))
    position = accessor(
        "VEC3", 5126, "<fff", points,
        min=[min(axis) for axis in zip(*points)], max=[max(axis) for axis in zip(*points)],
    )
    uv = accessor("VEC2", 5126, "<ff", [(x / 12, y / 12) for x, y, _ in points])
    joint = accessor("VEC4", 5121, "<BBBB", [(0, 0, 0, 0)] * len(points))
    weight = accessor("VEC4", 5126, "<ffff", [(1, 0, 0, 0)] * len(points))
    morph = accessor(
        "VEC3", 5126, "<fff", [(0, 0, 0.01)] * len(points),
        min=[0, 0, 0.01], max=[0, 0, 0.01],
    )
    primitives = []
    for batch in ([faces[::2], faces[1::2]] if two_materials else [faces]):
        indices = accessor("SCALAR", 5123, "<H", [(index,) for face in batch for index in face])
        primitives.append({
            "indices": indices, "targets": [{"POSITION": morph}], "material": len(primitives),
            "attributes": {
                "POSITION": position, "NORMAL": normal, "TEXCOORD_0": uv,
                "JOINTS_0": joint, "WEIGHTS_0": weight,
            },
        })
    doc["meshes"] = [{"primitives": primitives, "weights": [0.0]}]
    matrix = tuple(1.0 if i % 5 == 0 else 0.0 for i in range(16))
    bind = accessor("MAT4", 5126, "<" + "f" * 16, [matrix])
    doc["skins"] = [{"joints": [1], "inverseBindMatrices": bind}]
    times = accessor("SCALAR", 5126, "<f", [(0,), (1,)], min=[0], max=[1])
    shifts = accessor("VEC3", 5126, "<fff", [(0, 0, 0), (0, 0, 0.05)])
    doc["animations"] = [{
        "name": "JointMove",
        "samplers": [{"input": times, "output": shifts, "interpolation": "LINEAR"}],
        "channels": [{"sampler": 0, "target": {"node": 1, "path": "translation"}}],
    }]
    png = (
        b"\x89PNG\r\n\x1a\n"
        + png_component(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
        + png_component(b"IDAT", zlib.compress(b"\x00\xfa\xa0\x70\x72\xa9\xf4" * 2))
        + png_component(b"IEND", b"")
    )
    doc["images"] = [{"bufferView": view(png), "mimeType": "image/png"}]
    doc["textures"] = [{"source": 0}]
    doc["materials"] = [
        {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "roughnessFactor": 0.7}}
        for _ in primitives
    ]
    doc["buffers"] = [{"byteLength": len(blob)}]
    return whole_glb(doc, bytes(blob))


def split_glb(payload):
    size, = struct.unpack_from("<I", payload, 12)
    return json.loads(payload[20:20 + size]), payload[28 + size:]


class RepairTests(unittest.TestCase):
    def test_closes_mesh_hole_and_keeps_materials_skin_animation_and_shape_keys(self):
        damaged = fixture(defect=True)
        original = analyze(damaged)
        self.assertEqual(original.available_operations, OPERATIONS)
        self.assertEqual(original.report["boundary_edges"], 4)
        self.assertEqual(original.report["duplicate_triangles"], 1)
        self.assertEqual(original.report["degenerate_triangles"], 1)
        candidate, report = repair(original, OPERATIONS)
        self.assertTrue(report["changed"])
        self.assertEqual(report["holes_closed"], 1)
        self.assertEqual(report["triangles_removed"], 2)
        self.assertEqual(report["after"]["nonmanifold_edges"], 0)
        self.assertEqual(report["after"]["boundary_edges"], 0)
        self.assertEqual(report["after"]["duplicate_triangles"], 0)
        self.assertEqual(report["after"]["degenerate_triangles"], 0)
        before, before_bytes = split_glb(damaged)
        after, after_bytes = split_glb(candidate)
        self.assertTrue(after_bytes.startswith(before_bytes))
        self.assertEqual(before["accessors"], after["accessors"][:len(before["accessors"])])
        self.assertEqual(before["bufferViews"], after["bufferViews"][:len(before["bufferViews"])])
        for key in ("materials", "images", "textures", "skins", "nodes", "animations"):
            self.assertEqual(before[key], after[key])
        before_primitive = before["meshes"][0]["primitives"][0]
        after_primitive = after["meshes"][0]["primitives"][0]
        self.assertGreater(after_primitive.pop("indices"), before_primitive.pop("indices"))
        self.assertEqual(before_primitive, after_primitive)
        self.assertIs(repair(analyze(candidate), OPERATIONS)[0], candidate)

    def test_can_clean_separately_from_hole_fill(self):
        damaged = fixture(defect=True)
        unchanged, result = repair(analyze(damaged), ("close_small_holes",))
        self.assertIs(unchanged, damaged)
        self.assertTrue(result["warnings"])
        cleaned, report = repair(analyze(damaged), ("clean_triangles",))
        self.assertEqual(report["after"]["boundary_edges"], 4)
        self.assertEqual(report["triangles_removed"], 2)
        self.assertEqual(repair(analyze(cleaned), ("close_small_holes",))[1]["holes_closed"], 1)

    def test_keeps_intentionally_open_shell_and_cross_material_seam(self):
        for candidate in [fixture(open_cuff=True), fixture(two_materials=True)]:
            diagnosis = analyze(candidate)
            self.assertEqual(diagnosis.available_operations, ())
            result, report = repair(diagnosis, OPERATIONS)
            self.assertIs(result, candidate)
            self.assertFalse(report["changed"])

    def test_keeps_collinear_face_affected_by_skin_or_morph(self):
        payload = fixture(collinear=True)
        inspection = analyze(payload)
        self.assertEqual(inspection.report["deforming_zero_area_triangles"], 1)
        self.assertEqual(inspection.report["degenerate_triangles"], 0)
        self.assertIs(repair(inspection, OPERATIONS)[0], payload)

    def test_rejects_truncation_external_image_and_invalid_index(self):
        payload = fixture()
        doc, blob = split_glb(payload)
        doc["images"][0]["uri"] = "https://invalid.test/external.png"
        external = whole_glb(doc, blob)
        doc, blob = split_glb(payload)
        accessor_id = doc["meshes"][0]["primitives"][0]["indices"]
        index_accessor = doc["accessors"][accessor_id]
        offset = doc["bufferViews"][index_accessor["bufferView"]]["byteOffset"]
        invalid_blob = bytearray(blob)
        struct.pack_into("<H", invalid_blob, offset, 65535)
        invalid_index = whole_glb(doc, invalid_blob)
        for bad in [payload[:-4], external, invalid_index]:
            with self.assertRaises(RepairError):
                analyze(bad)


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1].endswith(".glb"):
        Path(sys.argv[1]).write_bytes(fixture(defect=True))
    else:
        unittest.main()