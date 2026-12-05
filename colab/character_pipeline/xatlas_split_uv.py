"""Unwrap bounded groups of triangles into one xatlas texture atlas."""

from __future__ import annotations

import time
from collections.abc import Iterator
from typing import TYPE_CHECKING

import numpy as np
import xatlas
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    import trimesh

MAX_GROUP_FACES = 2048
ATLAS_RESOLUTION = 4096
PIXEL_PADDING = 2


def _face_groups(
    centroids: NDArray[np.float32], face_ids: NDArray[np.intp], maximum: int
) -> Iterator[NDArray[np.intp]]:
    if len(face_ids) <= maximum:
        yield face_ids
        return

    coordinates = centroids[face_ids]
    longest_axis = int(np.argmax(np.ptp(coordinates, axis=0)))
    midpoint = len(face_ids) // 2
    order = np.argpartition(coordinates[:, longest_axis], midpoint)
    yield from _face_groups(centroids, face_ids[order[:midpoint]], maximum)
    yield from _face_groups(centroids, face_ids[order[midpoint:]], maximum)


def split_uv(
    vertices: ArrayLike,
    faces: ArrayLike,
    maximum: int = MAX_GROUP_FACES,
    padding: int = PIXEL_PADDING,
    resolution: int = ATLAS_RESOLUTION,
) -> NDArray[np.float32]:
    """Return one UV per input face corner, in the original triangle order."""
    positions = np.asarray(vertices, dtype=np.float32)
    triangles = np.asarray(faces)
    if maximum < 1 or padding < 0 or resolution < 0:
        raise ValueError("Use a positive group size and nonnegative packing options.")
    if positions.ndim != 2 or positions.shape[1] != 3 or not np.isfinite(positions).all():
        raise ValueError("Expected finite vertex positions with three coordinates each.")
    if (
        triangles.ndim != 2
        or triangles.shape[1] != 3
        or not len(triangles)
        or not np.issubdtype(triangles.dtype, np.integer)
        or triangles.min() < 0
        or triangles.max() >= len(positions)
    ):
        raise ValueError("Expected nonempty triangles with valid integer vertex indices.")

    atlas = xatlas.Atlas()
    groups = []
    centroids = positions[triangles].mean(axis=1)
    face_ids = np.arange(len(triangles), dtype=np.intp)
    for group in _face_groups(centroids, face_ids, maximum):
        used, inverse = np.unique(triangles[group].ravel(), return_inverse=True)
        local_faces = inverse.reshape(-1, 3).astype(np.uint32)
        atlas.add_mesh(np.ascontiguousarray(positions[used]), local_faces)
        groups.append((group, used))

    pack = xatlas.PackOptions()
    pack.padding = padding
    pack.resolution = resolution
    atlas.generate(pack_options=pack)
    if atlas.atlas_count != 1:
        raise RuntimeError(f"Expected one UV atlas, got {atlas.atlas_count}.")

    uv = np.empty((len(triangles), 3, 2), dtype=np.float32)
    for index, (group, used) in enumerate(groups):
        mapping, local_faces, local_uv = atlas[index]
        if not np.array_equal(used[mapping][local_faces], triangles[group]):
            raise RuntimeError("xatlas changed triangle order or orientation.")
        uv[group] = local_uv[local_faces]
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        raise RuntimeError("xatlas returned UV coordinates outside the atlas.")
    return uv


def unwrap(mesh: trimesh.Trimesh | trimesh.Scene) -> trimesh.Trimesh:
    """Provide the per-vertex UVs Hunyuan3D needs while preserving each triangle."""
    import trimesh

    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
    started = time.monotonic()
    print(f"Starting grouped xatlas for {len(mesh.faces)} faces", flush=True)
    uv = split_uv(mesh.vertices, mesh.faces)

    # Hunyuan3D uses the same indices for positions and UVs. Split at UV seams.
    corners = np.column_stack((mesh.faces.ravel(), uv.reshape(-1, 2)))
    unique, mapping = np.unique(corners, axis=0, return_inverse=True)
    wrapped = trimesh.Trimesh(
        vertices=mesh.vertices[unique[:, 0].astype(np.intp)],
        faces=mapping.reshape(-1, 3),
        visual=trimesh.visual.TextureVisuals(uv=unique[:, 1:]),
        process=False,
    )
    print(
        f"PBR UV: {len(mesh.faces)} faces, groups up to {MAX_GROUP_FACES}, "
        f"{ATLAS_RESOLUTION}px atlas, {PIXEL_PADDING}px padding, "
        f"{time.monotonic() - started:.3f}s",
        flush=True,
    )
    return wrapped
