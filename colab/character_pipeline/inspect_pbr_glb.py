"""Inspect a generated GLB's self-contained PBR texture channels."""
import argparse
import hashlib
import json
import struct
from pathlib import Path


def inspect(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        data = stream.read()
        digest.update(data)
    signature, version, total = struct.unpack_from("<4sII", data)
    if signature != b"glTF" or version != 2 or total != len(data):
        raise ValueError("Invalid GLB v2 header")
    json_size, json_tag = struct.unpack_from("<I4s", data, 12)
    if json_tag != b"JSON" or json_size % 4 or json_size + 28 > total:
        raise ValueError("Missing or malformed JSON chunk")
    document = json.loads(data[20 : 20 + json_size])
    bin_size, bin_tag = struct.unpack_from("<I4s", data, 20 + json_size)
    if bin_tag != b"BIN\0" or bin_size % 4 or bin_size + json_size + 28 > total:
        raise ValueError("Missing or malformed embedded BIN chunk")
    payload = memoryview(data)[28 + json_size : 28 + json_size + bin_size]
    accessors = document["accessors"]
    materials = document["materials"]
    images = document["images"]
    textures = document["textures"]
    views = document["bufferViews"]

    def image_info(texture: dict) -> dict:
        index = textures[texture["index"]]["source"]
        image = images[index]
        if "uri" in image:
            raise ValueError("Expected an embedded GLB bufferView, not a texture URI")
        view = views[image["bufferView"]]
        start = view.get("byteOffset", 0)
        length = view["byteLength"]
        if view["buffer"] != 0 or not (0 <= start < start + length <= len(payload)):
            raise ValueError("Image bufferView absent or outside the BIN chunk")
        mime = image["mimeType"]
        raw = payload[start : start + length]
        if mime == "image/png" and raw[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError("Image PNG signature mismatch")
        if mime == "image/jpeg" and raw[:2] != b"\xff\xd8":
            raise ValueError("Image JPEG signature mismatch")
        return {
            "image_index": index,
            "mime_type": mime,
            "embedded_bytes": length,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    props = []
    vertices = triangles = 0
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            attributes = primitive["attributes"]
            pos_count = accessors[attributes["POSITION"]]["count"]
            if pos_count <= 0:
                raise ValueError("Empty mesh primitive")
            vertices += pos_count
            if primitive.get("mode", 4) == 4:
                count = accessors[primitive["indices"]]["count"] if "indices" in primitive else pos_count
                triangles += count // 3
            if "material" not in primitive:
                continue
            material_index = primitive["material"]
            material = materials[material_index]
            pbr = material.get("pbrMetallicRoughness", {})
            if any(key not in pbr for key in ("baseColorTexture", "metallicRoughnessTexture")):
                continue
            for key in ("baseColorTexture", "metallicRoughnessTexture"):
                uv = pbr[key].get("texCoord", 0)
                if accessors[attributes[f"TEXCOORD_{uv}"]]["count"] != pos_count:
                    raise ValueError("UVs and vertices have mismatched counts")
            entry = {
                "material_index": material_index,
                "material_name": material.get("name"),
                "base_color": image_info(pbr["baseColorTexture"]),
                "metallic_roughness": image_info(pbr["metallicRoughnessTexture"]),
            }
            if entry not in props:
                props.append(entry)
    if not props:
        raise ValueError("No mesh primitive uses both embedded PBR texture channels")

    return {
        "path": str(path),
        "glb_bytes": total,
        "glb_sha256": digest.hexdigest(),
        "vertices_in_primitives": vertices,
        "triangles": triangles,
        "pbr_materials": props,
        "skins": len(document.get("skins", [])),
        "animation_clips": [clip.get("name") for clip in document.get("animations", [])],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(inspect(args.glb), indent=2, ensure_ascii=False) + "\n"
    if args.out:
        args.out.write_text(result, encoding="utf-8")
    print(result, end="")
