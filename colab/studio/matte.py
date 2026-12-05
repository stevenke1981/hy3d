"""Derive a matte GLB while preserving its base-color texture and binary contents."""

import json
import struct
from pathlib import Path


def make_matte(source: Path, target: Path) -> None:
    payload = source.read_bytes()
    signature, version, length, json_size, json_kind = struct.unpack_from("<4sIIII", payload)
    if (signature, version, length, json_kind) != (b"glTF", 2, len(payload), 0x4E4F534A):
        raise ValueError("Matte calibration requires a GLB 2.0")
    scene = json.loads(payload[20:20 + json_size])
    for material in scene.get("materials", []):
        pbr = material.setdefault("pbrMetallicRoughness", {})
        pbr.pop("metallicRoughnessTexture", None)
        pbr.update(metallicFactor=0.0, roughnessFactor=0.78)
        material.setdefault("extensions", {})["KHR_materials_specular"] = {"specularFactor": 0.4}
    scene["extensionsUsed"] = sorted(set(scene.get("extensionsUsed", []) + ["KHR_materials_specular"]))
    header = json.dumps(scene, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    header += b" " * (-len(header) % 4)
    content = payload[20 + json_size:]
    with target.open("wb") as stream:
        stream.write(struct.pack("<4sIIII", b"glTF", 2, 20 + len(header) + len(content),
                                 len(header), 0x4E4F534A))
        stream.write(header)
        stream.write(content)
