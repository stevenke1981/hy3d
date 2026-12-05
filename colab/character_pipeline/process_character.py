"""Turn one HY3D biped into separate animated and print exports in Blender."""

import argparse
import base64
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector


FRAME_END = 73
FPS = 24
MOTION_OPTIONS = ("auto", "idle", "greeting", "chase", "run", "jump", "crouch", "lie-down")
ACTION_NAME = "Greeting_Loop"
MIN_TRIANGLE_AREA_M2 = 1e-13
ANIMATION_REVIEWS = ("RestFront", "GreetingThreeQuarter", "GreetingOtherSide")
PRINT_REVIEW = "PrintThreeQuarter"
BONES = [
    ("root", None, False), ("pelvis", "root", True), ("spine", "pelvis", True),
    ("chest", "spine", True), ("neck", "chest", True), ("head", "neck", True),
]
for side in ("L", "R"):
    BONES += [
        (f"clavicle.{side}", "chest", True),
        (f"upper_arm.{side}", f"clavicle.{side}", True),
        (f"forearm.{side}", f"upper_arm.{side}", True),
        (f"hand.{side}", f"forearm.{side}", True),
        (f"thigh.{side}", "pelvis", True),
        (f"shin.{side}", f"thigh.{side}", True),
        (f"foot.{side}", f"shin.{side}", True),
        (f"toe.{side}", f"foot.{side}", True),
    ]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def parse_arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="HY3D source GLB")
    cli.add_argument("--output-dir", type=Path, required=True)
    cli.add_argument("--name", required=True, help="Asset identifier used in output filenames")
    cli.add_argument("--purpose", choices=("animation", "print", "both"), default="both",
                     help="Generate and verify the selected artifact types")
    cli.add_argument("--facing", choices=("auto", "+x", "-x", "+y", "-y"), default="auto")
    cli.add_argument("--target-height-m", type=float, default=1.60)
    cli.add_argument("--print-height-mm", type=float, default=100)
    cli.add_argument("--print-voxel-mm", type=float, default=0.32)
    cli.add_argument("--rig-type", choices=("humanoid", "quadruped"), default="humanoid")
    cli.add_argument("--rig-profile", choices=("humanoid", "compact"), default="humanoid")
    cli.add_argument("--motion", choices=MOTION_OPTIONS, default="auto",
                     help="Choose the 3-second loop independently of hair weighting")
    cli.add_argument("--motion-scale", type=float, default=1.0, help="Scale the joint angles in the loop")
    cli.add_argument("--rear-hair", action="store_true", help="Bind rear hairstyle strands toward the head")
    cli.add_argument("--twin-tails", action="store_true", help="Also keep long lateral tail ends with the head")
    cli.add_argument("--rig-landmarks", type=Path, help="JSON joint overrides in normalized Blender coordinates")
    cli.add_argument("--require-pbr", action="store_true", help="Require embedded color and metallic-roughness maps")
    cli.add_argument("--review", action="store_true", help="Render rest, gesture and print using CPU Cycles")
    cli.add_argument("--replace", action="store_true", help="Replace existing output files")
    options = cli.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", options.name), "Invalid asset identifier")
    require(0.5 <= options.target_height_m <= 3.5, "Animation height must be within 0.5–3.5 m")
    if options.purpose != "print":
        require(0.55 <= options.motion_scale <= 1.25, "Motion scale must be within 0.55–1.25")
        require(
            options.rig_type != "quadruped" or options.motion != "greeting",
            "Greeting is currently a humanoid motion. Choose idle, chase, run, jump, crouch, or lie-down for a quadruped.",
        )
    if options.purpose != "animation":
        require(40 <= options.print_height_mm <= 220, "Print height must be within 40–220 mm")
        require(0.20 <= options.print_voxel_mm <= 1.0, "Print voxel size must be within 0.20–1.0 mm")
    return options


def glb_document(path):
    with path.open("rb") as stream:
        header = stream.read(20)
        require(len(header) == 20, f"Truncated GLB {path.name}")
        magic, version, total, size, chunk = struct.unpack("<4sIIII", header)
        require(
            magic == b"glTF" and version == 2 and total == path.stat().st_size
            and chunk == 0x4E4F534A and 0 < size <= total - 20,
            f"Invalid GLB 2.0 {path.name}",
        )
        document = json.loads(stream.read(size))
    require(document.get("meshes"), f"No meshes in {path.name}")
    return document


def pbr_counts(document):
    images = document.get("images", [])
    materials = document.get("materials", [])
    material_pbr = [item.get("pbrMetallicRoughness", {}) for item in materials]
    return {
        "images": len(images),
        "embedded_images": sum("bufferView" in image or image.get("uri", "").startswith("data:") for image in images),
        "base_color_maps": sum("baseColorTexture" in material for material in material_pbr),
        "metallic_roughness_maps": sum("metallicRoughnessTexture" in material for material in material_pbr),
        "normal_maps": sum("normalTexture" in material for material in materials),
        "occlusion_maps": sum("occlusionTexture" in material for material in materials),
        "emissive_maps": sum("emissiveTexture" in material for material in materials),
        "vertex_color_primitives": sum(
            "COLOR_0" in primitive.get("attributes", {})
            for mesh in document.get("meshes", []) for primitive in mesh.get("primitives", [])
        ),
    }


def embedded_image_resources(path, document):
    images = document.get("images", [])
    if not images:
        return []
    resources = []
    with path.open("rb") as stream:
        stream.seek(12)
        json_size, _ = struct.unpack("<II", stream.read(8))
        stream.seek(json_size, os.SEEK_CUR)
        binary_header = stream.read(8)
        binary_size, binary_type = struct.unpack("<II", binary_header) if len(binary_header) == 8 else (0, 0)
        binary_start = stream.tell()
        for image_index, image in enumerate(images):
            if "bufferView" in image:
                view = document["bufferViews"][image["bufferView"]]
                offset, length = view.get("byteOffset", 0), view["byteLength"]
                require(
                    binary_type == 0x004E4942 and view["buffer"] == 0 and
                    0 <= offset < offset + length <= binary_size,
                    f"Invalid embedded image buffer view {image_index} in {path.name}",
                )
                stream.seek(binary_start + offset)
                payload = stream.read(length)
                require(len(payload) == length, f"Truncated embedded image {image_index} in {path.name}")
            elif image.get("uri", "").startswith("data:"):
                header, separator, encoded = image["uri"].partition(",")
                require(separator and header.endswith(";base64"), f"Invalid embedded image URI {image_index}")
                payload = base64.b64decode(encoded, validate=True)
            else:
                continue
            require(payload, f"Empty embedded image {image_index} in {path.name}")
            resources.append({
                "image_index": image_index,
                "name": image.get("name", ""),
                "mime_type": image.get("mimeType", ""),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            })
    return resources


def validate_material_uvs(document):
    materials = document.get("materials", [])
    textures = document.get("textures", [])
    images = document.get("images", [])
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            if "material" not in primitive:
                continue
            material = materials[primitive["material"]]
            pbr = material.get("pbrMetallicRoughness", {})
            slots = [
                pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"),
                material.get("normalTexture"), material.get("occlusionTexture"),
                material.get("emissiveTexture"),
            ]
            for slot in (entry for entry in slots if entry is not None):
                texture = textures[slot["index"]]
                image_index = texture.get("source")
                if image_index is None:
                    for extension in ("KHR_texture_basisu", "EXT_texture_webp"):
                        image_index = texture.get("extensions", {}).get(extension, {}).get("source")
                        if image_index is not None:
                            break
                require(image_index is not None and 0 <= image_index < len(images), "A material texture has no valid image")
                uv_index = slot.get("texCoord", 0)
                transform = slot.get("extensions", {}).get("KHR_texture_transform", {})
                uv_index = transform.get("texCoord", uv_index)
                require(f"TEXCOORD_{uv_index}" in primitive["attributes"], "An exported texture lost its UV coordinates")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = FRAME_END


def select_objects(*objects):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]


def points(mesh):
    data = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", data)
    return data.reshape(-1, 3)


def world_points(obj, mesh=None):
    mesh = obj.data if mesh is None else mesh
    transform = np.array(obj.matrix_world)
    return points(mesh) @ transform[:3, :3].T + transform[:3, 3]


def import_source(path, name):
    clear_scene()
    require(
        bpy.ops.import_scene.gltf(filepath=str(path.resolve()), merge_vertices=True) == {"FINISHED"},
        "Blender could not import the source GLB",
    )
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    require(meshes and all(obj.data.polygons for obj in meshes), "The source contains no polygonal mesh")
    require(not any(obj.type == "ARMATURE" for obj in bpy.context.scene.objects), "Expected an unrigged HY3D source")
    for obj in meshes:
        transform = obj.matrix_world.copy()
        obj.parent = None
        obj.data.transform(transform)
        obj.matrix_world = Matrix.Identity(4)
    select_objects(*meshes)
    if len(meshes) > 1:
        bpy.ops.object.join()
    mesh = bpy.context.object
    mesh.name = name
    for obj in tuple(bpy.context.scene.objects):
        if obj != mesh:
            bpy.data.objects.remove(obj, do_unlink=True)
    return mesh


def canonical_shape(body, input_facing, height):
    coords = points(body.data)
    require(np.isfinite(coords).all() and np.ptp(coords[:, 2]) > 1e-5, "Source bounds are invalid")
    z = (coords[:, 2] - coords[:, 2].min()) / np.ptp(coords[:, 2])
    torso = coords[(z > 0.42) & (z < 0.73)]
    if len(torso) < 32:
        torso = coords
    width = np.percentile(torso[:, :2], 96, axis=0) - np.percentile(torso[:, :2], 4, axis=0)
    if input_facing == "auto":
        forward_axis = 0 if width[1] > 1.10 * width[0] else 1
        soles = coords[(z > 0.015) & (z < 0.09), forward_axis]
        core = np.median(torso[:, forward_axis])
        displacement = np.median(soles) - core if len(soles) > 20 else 0
        input_facing = ("+" if displacement > np.ptp(coords[:, 2]) * 0.022 else "-") + "xy"[forward_axis]
    rotation = {"-y": 0, "+y": 180, "-x": 90, "+x": -90}[input_facing]
    body.data.transform(Matrix.Rotation(math.radians(rotation), 4, "Z"))
    coords = points(body.data)
    minimum, maximum = coords.min(axis=0), coords.max(axis=0)
    center = (minimum + maximum) * 0.5
    center[2] = minimum[2]
    body.data.transform(Matrix.Scale(height / (maximum[2] - minimum[2]), 4) @ Matrix.Translation(-Vector(center)))
    if not body.data.has_custom_normals:
        body.data.polygons.foreach_set("use_smooth", np.ones(len(body.data.polygons), dtype=np.bool_))
    body.data.update()
    return input_facing


def landmarks(normalized, overrides, profile):
    humanoid = profile == "humanoid"
    shoulder_height = 0.79 if humanoid else 0.695
    shoulder_limit = (0.087, 0.142) if humanoid else (0.115, 0.235)
    central = normalized[
        (np.abs(normalized[:, 0]) < 0.135) & (normalized[:, 2] > 0.42) & (normalized[:, 2] < 0.71)
    ]
    depth = float(np.median(central[:, 1])) if len(central) else 0
    chest_points = normalized[
        (np.abs(normalized[:, 2] - shoulder_height) < 0.037) & (normalized[:, 1] < depth + 0.045)
    ]
    shoulder = float(np.clip(np.percentile(np.abs(chest_points[:, 0]), 72), *shoulder_limit)) if len(chest_points) else 0.14
    hip = min(0.118, shoulder * 0.56)
    joints = {
        "ground": (0, 0, 0),
        "pelvis": (0, depth, 0.55 if humanoid else 0.47),
        "waist": (0, depth, 0.62 if humanoid else 0.55),
        "ribs": (0, depth, 0.70 if humanoid else 0.63),
        "collar": (0, depth, 0.788 if humanoid else 0.72),
        "neck": (0, depth, 0.832 if humanoid else 0.77),
        "crown": (0, depth - 0.005, 0.98),
    }
    for side, sign in (("L", 1), ("R", -1)):
        lateral = normalized[:, 0] * sign
        arm = normalized[
            (lateral > shoulder * 1.12)
            & (normalized[:, 2] > (0.44 if humanoid else 0.33))
            & (normalized[:, 2] < 0.67)
            & (normalized[:, 1] < depth + 0.022)
        ]
        if len(arm) > 90:
            sideways = arm[:, 0] * sign
            lateral_cut = np.percentile(sideways, 87)
            hand = np.median(arm[sideways >= lateral_cut], axis=0)
        else:
            hand = np.array((sign * min(0.35, shoulder + 0.15), depth - 0.025, 0.514 if humanoid else 0.47))
        arm_start = np.array((sign * shoulder, depth, shoulder_height))
        hand[2] = np.clip(hand[2], 0.465 if humanoid else 0.37, 0.60)
        hand[0] = sign * np.clip(hand[0] * sign, shoulder + 0.048, 0.32 if humanoid else 0.44)
        forearm_start = 0.51 * arm_start + 0.49 * hand
        wrist = 0.18 * forearm_start + 0.82 * hand
        for label, point in {
            "shoulder": arm_start,
            "elbow": forearm_start,
            "wrist": wrist,
            "hand": hand,
        }.items():
            joints[f"{label}.{side}"] = tuple(float(value) for value in point)

        foot = normalized[(lateral > 0.022) & (lateral < 0.25) & (normalized[:, 2] < 0.11)]
        ankle_x = float(np.median(foot[:, 0])) if len(foot) > 30 else sign * hip
        ankle_y = float(np.percentile(foot[:, 1], 63)) if len(foot) > 30 else depth
        toe_y = float(np.percentile(foot[:, 1], 15)) if len(foot) > 30 else ankle_y - 0.06
        ankle_x = sign * np.clip(sign * ankle_x, 0.035, 0.23)
        joints.update({
            f"hip.{side}": (sign * hip, depth, 0.56 if humanoid else 0.48),
            f"knee.{side}": ((sign * hip + ankle_x) * 0.5, (depth + ankle_y) * 0.5 - 0.02, 0.326 if humanoid else 0.257),
            f"ankle.{side}": (ankle_x, ankle_y, 0.058 if humanoid else 0.088),
            f"ball.{side}": (ankle_x, min(ankle_y - 0.025, toe_y), 0.026),
            f"toe.{side}": (ankle_x, min(ankle_y - 0.045, toe_y - 0.018), 0.016),
        })
    if overrides:
        entries = json.loads(overrides.read_text(encoding="utf-8"))
        require(isinstance(entries, dict) and set(entries) <= set(joints), "Unknown joint in landmark overrides")
        for key, value in entries.items():
            require(
                isinstance(value, list) and len(value) == 3 and all(
                    isinstance(axis, (float, int)) and math.isfinite(axis) for axis in value
                ),
                f"Invalid XYZ coordinates for {key}",
            )
            joints[key] = tuple(value)
    return joints


def bone_segments(joints):
    lookup = {
        "root": ("ground", "pelvis"),
        "pelvis": ("pelvis", "waist"),
        "spine": ("waist", "ribs"),
        "chest": ("ribs", "collar"),
        "neck": ("collar", "neck"),
        "head": ("neck", "crown"),
    }
    for side in ("L", "R"):
        lookup.update({
            f"clavicle.{side}": ("collar", f"shoulder.{side}"),
            f"upper_arm.{side}": (f"shoulder.{side}", f"elbow.{side}"),
            f"forearm.{side}": (f"elbow.{side}", f"wrist.{side}"),
            f"hand.{side}": (f"wrist.{side}", f"hand.{side}"),
            f"thigh.{side}": (f"hip.{side}", f"knee.{side}"),
            f"shin.{side}": (f"knee.{side}", f"ankle.{side}"),
            f"foot.{side}": (f"ankle.{side}", f"ball.{side}"),
            f"toe.{side}": (f"ball.{side}", f"toe.{side}"),
        })
    return {name: np.array((joints[a], joints[b]), dtype=np.float32) for name, (a, b) in lookup.items()}


def distances_to_bones(coords, names, segments, joints, rear_hair, twin_tails):
    distances = []
    lateral_guards = {}
    for side, sign in (("L", 1), ("R", -1)):
        arm_joints = sorted((joints[f"{joint}.{side}"] for joint in ("shoulder", "elbow", "wrist", "hand")),
                            key=lambda joint: joint[2])
        arm_height = [joint[2] for joint in arm_joints]
        arm_width = [sign * joint[0] for joint in arm_joints]
        arm_center = np.interp(coords[:, 2], arm_height, arm_width)
        # Below the ribs, the inner side of the arm corridor is where skirts and bows live.
        # Smoothly exclude those inner vertices from upper and lower arm influences.
        inboard = np.clip((arm_center - sign * coords[:, 0] - 0.027) / 0.031, 0, 1)
        garment_band = np.clip((joints["ribs"][2] + 0.004 - coords[:, 2]) / 0.066, 0, 1)
        lateral_guards[side] = (0.34 * inboard * garment_band) ** 2
    hair = np.zeros(len(coords), dtype=np.float32)
    tail_ends = np.zeros(len(coords), dtype=np.float32)
    if rear_hair:
        depth = joints["ribs"][1]
        shoulder = abs(joints["shoulder.L"][0])
        hair = np.clip((coords[:, 1] - depth - 0.028) / 0.055, 0, 1)
        hair *= np.clip((np.abs(coords[:, 0]) - 0.82 * shoulder) / 0.075, 0, 1)
        hair *= np.clip((coords[:, 2] - 0.18) / 0.075, 0, 1)
    if twin_tails:
        hip_width = max(abs(joints[f"hip.{side}"][0]) for side in ("L", "R"))
        hand_z = min(joints[f"hand.{side}"][2] for side in ("L", "R"))
        # Curling tail ends may turn forward in depth. Below the hands, the
        # silhouette away from the legs is a better guide than depth alone.
        tail_ends = np.clip((np.abs(coords[:, 0]) - max(0.090, hip_width + 0.035)) / 0.022, 0, 1)
        tail_ends *= np.clip((hand_z - 0.010 - coords[:, 2]) / 0.048, 0, 1)
        tail_ends *= np.clip((coords[:, 2] - 0.155) / 0.075, 0, 1)
        hair = np.maximum(hair, tail_ends)
    for name in names:
        start, end = segments[name]
        delta = end - start
        t = np.clip(np.einsum("ij,j->i", coords - start, delta) / np.dot(delta, delta), 0, 1)
        diff = coords - (start + t[:, None] * delta)
        distance = np.einsum("ij,ij->i", diff, diff)
        side = name.rpartition(".")[2]
        if side in ("L", "R"):
            sign = 1 if side == "L" else -1
            width = coords[:, 0] * sign
            distance += np.maximum(-width, 0) ** 2 * 3
            if name.startswith(("clavicle.", "upper_arm.", "forearm.", "hand.")):
                near_spine = max(abs(joints[f"shoulder.{side}"][0]) - 0.045, 0.04)
                distance += np.maximum(near_spine - width, 0) ** 2 * 3
                distance += np.maximum(0.27 - coords[:, 2], 0) ** 2 * 12
                distance += lateral_guards[side]
                distance += (hair * 0.16) ** 2
            else:
                distance += np.maximum(coords[:, 2] - 0.58, 0) ** 2 * 8
        elif name in ("head", "neck"):
            distance += np.maximum(0.68 - coords[:, 2], 0) ** 2 * 3
        if name == "head":
            hair_distance = (0.02 + 0.8 * (1 - hair)) ** 2
            distance = np.minimum(distance, hair_distance)
        elif twin_tails:
            distance += (tail_ends * 0.28) ** 2
        if name not in ("thigh.L", "thigh.R", "shin.L", "shin.R", "foot.L", "foot.R", "toe.L", "toe.R"):
            distance[coords[:, 2] < 0.18] += 2.0
        distances.append(distance)
    return np.column_stack(distances)


def rig_character(body, name, height, joints, segments, rear_hair, twin_tails):
    data = bpy.data.armatures.new(f"{name}_Skeleton")
    armature = bpy.data.objects.new(f"{name}_Rig", data)
    bpy.context.collection.objects.link(armature)
    armature.show_in_front = True
    select_objects(armature)
    bpy.ops.object.mode_set(mode="EDIT")
    for bone_name, parent, deform in BONES:
        head, tail = segments[bone_name] * height
        require(np.linalg.norm(tail - head) > 0.003, f"Bone too short: {bone_name}")
        bone = data.edit_bones.new(bone_name)
        bone.head, bone.tail = tuple(head), tuple(tail)
        bone.use_deform = deform
        if parent:
            bone.parent = data.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")

    weights_names = [name for name, _, deform in BONES if deform]
    coordinates = points(body.data) / height
    distances = distances_to_bones(coordinates, weights_names, segments, joints, rear_hair, twin_tails)
    closest = np.argpartition(distances, 3, axis=1)[:, :4]
    scores = np.take_along_axis(distances, closest, axis=1)
    weight = np.exp(-(scores - scores.min(axis=1)[:, None]) / (2 * 0.026 ** 2))
    weight[weight < 0.025] = 0
    weight = np.round(255 * weight / weight.sum(axis=1)[:, None]).astype(np.int16)
    strongest = weight.argmax(axis=1)
    weight[np.arange(len(weight)), strongest] += 255 - weight.sum(axis=1)
    require(np.min(weight) >= 0 and np.all(weight.sum(axis=1) == 255), "Skin normalization failed")
    flat_bones, flat_weights = closest.ravel(), weight.ravel()
    vertex_ids = np.repeat(np.arange(len(weight)), 4)
    for index, label in enumerate(weights_names):
        group = body.vertex_groups.new(name=label)
        mask = (flat_bones == index) & (flat_weights > 0)
        ids, values = vertex_ids[mask], flat_weights[mask]
        for value in np.unique(values):
            group.add(ids[values == value].tolist(), int(value) / 255, "REPLACE")
    body.parent = armature
    modifier = body.modifiers.new(name="Character Skin", type="ARMATURE")
    modifier.object = armature
    return armature


def gesture(armature, idle, scale):
    def rotation(bone, rx, ry, rz):
        rx, ry, rz = rx * scale, ry * scale, rz * scale
        rest = bone.bone.matrix_local.to_quaternion()
        transform = Quaternion((0, 0, 1), math.radians(rz))
        transform = transform @ Quaternion((0, 1, 0), math.radians(ry))
        transform = transform @ Quaternion((1, 0, 0), math.radians(rx))
        return rest.inverted() @ transform @ rest

    if idle:
        # A broad shoulder/arm bend stretches the bridges already present in some generated hair meshes.
        # Keep those surfaces together for a small torso sway with visible head and wrist accents.
        clip = "Idle_Sway_Loop"
        keys = [
            (1, 0, 0), (13, 0.46, 0.49), (19, 1, 1), (31, 0.56, 0.67),
            (37, 0, 0.28), (49, -0.69, 0.31), (55, -1, 0.12), (67, -0.38, -0.08), (73, 0, 0),
        ]
        transform_pose = lambda sway, breathe: {
            "spine": (1.9 * breathe, 1.3 * sway, 2.8 * sway),
            "chest": (1.3 * breathe, 0.85 * sway, 2.5 * sway),
            "head": (-4.2 * breathe, 3.1 * sway, -4.5 * sway),
            "clavicle.L": (1.3 * breathe, 0, 0),
            "clavicle.R": (1.1 * breathe, 0, 0),
            "forearm.L": (1.7 * sway, -1.4 * breathe, 0),
            "hand.L": (1.9 * breathe, 0, 3.2 * sway),
            "hand.R": (-1.5 * breathe, 0, 2.0 * sway),
        }
    else:
        clip = ACTION_NAME
        keys = [
            (1, 0, 0), (12, 0.72, -0.1), (22, 1, -1), (31, 1, 1),
            (40, 1, -1), (49, 0.9, 1), (60, 0.42, 0.1), (73, 0, 0),
        ]
        transform_pose = lambda lift, swing: {
            "spine": (1.5 * lift, 0.5 * swing, 0),
            "chest": (-1.5 * lift, 0, 3.2 * lift),
            "head": (1.2 * lift, -3.5 * lift, -2.5 * swing),
            "clavicle.L": (-3 * lift, -5 * lift, 0),
            "upper_arm.L": (8 * lift, -13 * lift, -4 * lift),
            "forearm.L": (13 * lift, -43 * lift - 7 * swing, 7 * swing),
            "hand.L": (5 * swing, 3 * swing, 11 * swing),
        }
    for frame, motion, secondary in keys:
        for label, angles in transform_pose(motion, secondary).items():
            bone = armature.pose.bones[label]
            bone.rotation_mode = "QUATERNION"
            bone.rotation_quaternion = rotation(bone, *angles)
            bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=label)
    action = armature.animation_data.action
    action.name = clip
    action["loop"] = True
    bpy.context.scene.frame_set(1)


def export_glb(path, objects, animated):
    select_objects(*objects)
    result = bpy.ops.export_scene.gltf(
        filepath=str(path), export_format="GLB", use_selection=True,
        export_materials="EXPORT" if animated else "NONE",
        export_texcoords=animated, export_normals=animated,
        export_animations=animated, export_animation_mode="ACTIONS",
        export_skins=animated, export_def_bones=animated, export_morph=False,
        export_influence_nb=4, export_yup=True,
    )
    require(result == {"FINISHED"} and path.is_file(), f"Export failed for {path.name}")


def topology(bm):
    return {
        "vertices": len(bm.verts),
        "faces": len(bm.faces),
        "boundary_edges": sum(edge.is_boundary for edge in bm.edges),
        "nonmanifold_edges": sum(not edge.is_manifold for edge in bm.edges),
        "nonmanifold_vertices": sum(not vertex.is_manifold for vertex in bm.verts),
        "degenerate_faces": sum(face.calc_area() < MIN_TRIANGLE_AREA_M2 for face in bm.faces),
        "signed_volume_mm3": round(bm.calc_volume(signed=True) * 1e9, 3),
    }


def connected_parts(bm):
    # Traverse by edges to separate closed shells and identify loose vertices.
    bm.verts.ensure_lookup_table()
    unseen = set(bm.verts)
    components = []
    while unseen:
        vertex = unseen.pop()
        stack, component = [vertex], [vertex]
        while stack:
            current = stack.pop()
            for edge in current.link_edges:
                other = edge.other_vert(current)
                if other in unseen:
                    unseen.remove(other)
                    component.append(other)
                    stack.append(other)
        components.append(component)
    return sorted(components, key=len, reverse=True)


def count_components(bm):
    return len(connected_parts(bm))


def repair_print_slivers(bm, limit):
    """Remove near-zero triangles without a global weld across thin details."""
    collapsed = 0
    maximum_edge = 0.0
    # Make room for float32 rounding when the STL exporter writes millimeters.
    repair_area = 8 * MIN_TRIANGLE_AREA_M2
    for _ in range(3):
        defects = [face for face in bm.faces if face.calc_area() < repair_area]
        if not defects:
            break
        revised = 0
        for face in defects:
            if not face.is_valid or face.calc_area() >= repair_area:
                continue
            for edge in sorted(face.edges, key=lambda item: item.calc_length()):
                length = edge.calc_length()
                if not edge.is_manifold or length > limit:
                    continue
                a, b = edge.verts
                # Keep the print foot plane intact and use the triangular-manifold link condition.
                if (a.co.z < 2e-6) != (b.co.z < 2e-6):
                    continue
                a_ring = {neighbor.other_vert(a) for neighbor in a.link_edges if neighbor != edge}
                b_ring = {neighbor.other_vert(b) for neighbor in b.link_edges if neighbor != edge}
                opposites = {vertex for adjacent in edge.link_faces for vertex in adjacent.verts if vertex not in (a, b)}
                if len(opposites) != 2 or a_ring & b_ring != opposites:
                    continue
                bmesh.ops.collapse(bm, edges=[edge], uvs=False)
                collapsed += 1
                revised += 1
                maximum_edge = max(maximum_edge, length)
                break
        if not revised:
            break
    return collapsed, round(maximum_edge * 1000, 5)


def cap_print_base(bm, cut_edges, plane, stand_center):
    """Cap a star-shaped print stand using a shared interior vertex."""
    neighbors = {}
    for edge in cut_edges:
        a, b = edge.verts
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    if all(len(adjacent) == 2 for adjacent in neighbors.values()):
        start = cut_edges[0].verts[0]
        rim = [start]
        previous, current = start, neighbors[start][0]
        while current != start and len(rim) < len(neighbors):
            rim.append(current)
            first, second = neighbors[current]
            previous, current = current, second if first == previous else first
        if current == start and len(rim) == len(neighbors):
            xy = np.array([tuple(vertex.co)[:2] for vertex in rim], dtype=np.float64)
            edges = np.roll(xy, -1, axis=0) - xy
            contour_center = xy.mean(axis=0)
            candidates = [contour_center, np.asarray(stand_center, dtype=np.float64)]
            for offset in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, -1)):
                candidates.append(contour_center + np.asarray(offset) * 0.0002)
            for center in candidates:
                relative = center - xy
                doubled_area = edges[:, 0] * relative[:, 1] - edges[:, 1] * relative[:, 0]
                if not (
                    np.all(doubled_area > 32 * MIN_TRIANGLE_AREA_M2)
                    or np.all(doubled_area < -32 * MIN_TRIANGLE_AREA_M2)
                ):
                    continue
                for vertex in rim:
                    vertex.co.z = plane
                midpoint = bm.verts.new((float(center[0]), float(center[1]), plane))
                for edge in cut_edges:
                    bm.faces.new((*edge.verts, midpoint))
                return "triangle_fan"
    bmesh.ops.holes_fill(bm, edges=cut_edges, sides=0)
    return "polygon_fill"


def build_print(source, print_id, size_mm, voxel_mm):
    body = source.copy()
    body.data = source.data.copy()
    body.name = print_id
    bpy.context.collection.objects.link(body)
    body.parent = None
    body.animation_data_clear()
    body.matrix_world = Matrix.Identity(4)
    for modifier in tuple(body.modifiers):
        body.modifiers.remove(modifier)
    body.vertex_groups.clear()
    body.data.materials.clear()
    base_mm = min(3.7, max(2.55, size_mm * 0.032))
    original_height = np.ptp(points(body.data)[:, 2])
    target_body = (size_mm - base_mm + 1.1) / 1000
    body.data.transform(
        Matrix.Translation((0, 0, (base_mm - 1.1) / 1000))
        @ Matrix.Scale(target_body / original_height, 4),
    )
    coordinates = points(body.data)
    contact = coordinates[coordinates[:, 2] <= (base_mm + 5.5) / 1000, :2]
    require(len(contact) > 12, "Could not measure feet for the print base")
    extent = np.max(np.abs(contact), axis=0) + 0.004
    extent = np.maximum(extent * 1.22, [0.014, 0.012])
    center = (np.min(contact, axis=0) + np.max(contact, axis=0)) * 0.5
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=1, depth=base_mm / 1000)
    base = bpy.context.object
    base.name = "Print_Base"
    for v in base.data.vertices:
        v.co.x = v.co.x * extent[0] + center[0]
        v.co.y = v.co.y * extent[1] + center[1]
        v.co.z += base_mm / 2000
    select_objects(body, base)
    bpy.ops.object.join()
    body.data.remesh_voxel_size = voxel_mm / 1000
    body.data.use_remesh_preserve_volume = True
    require(bpy.ops.object.voxel_remesh() == {"FINISHED"}, "Print voxel union failed")

    bm = bmesh.new()
    try:
        bm.from_mesh(body.data)
        parts = connected_parts(bm)
        require(parts, "Print voxel union yielded an empty mesh")
        removed = sum(len(part) for part in parts[1:])
        removed_fraction = removed / len(bm.verts)
        require(removed_fraction <= 0.0125, f"Substantial disconnected print geometry ({removed_fraction:.2%})")
        for part in parts[1:]:
            bmesh.ops.delete(bm, geom=part, context="VERTS")
        # Split the uniform wall of the stand, midway between voxel vertex planes.
        # Intersections next to a vertex form tiny triangles after the base is capped.
        lower = 0.31 * base_mm / 1000
        upper = 0.61 * base_mm / 1000
        near_cut = sorted({lower, upper, *(
            v.co.z for v in bm.verts if lower < v.co.z < upper
        )})
        a, b = max(zip(near_cut, near_cut[1:]), key=lambda gap: gap[1] - gap[0])
        plane = (a + b) * 0.5
        bmesh.ops.bisect_plane(
            bm, geom=list(bm.verts) + list(bm.edges) + list(bm.faces),
            plane_co=(0, 0, plane), plane_no=(0, 0, 1),
            dist=5e-7, clear_inner=True,
        )
        cut = [edge for edge in bm.edges if edge.is_boundary and all(abs(v.co.z - plane) < 2e-6 for v in edge.verts)]
        require(cut, "Flat print base cut produced no boundary to seal")
        cap_method = cap_print_base(bm, cut, plane, center)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        top = max(v.co.z for v in bm.verts)
        factor = size_mm / 1000 / (top - plane)
        for v in bm.verts:
            v.co.x *= factor
            v.co.y *= factor
            v.co.z = max(0.0, v.co.z - plane) * factor

        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        repairs, maximum_edge = repair_print_slivers(bm, voxel_mm * 1.50 / 1000)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        metrics = topology(bm)
        metrics["cap_method"] = cap_method
        metrics["collapsed_sliver_edges"] = repairs
        metrics["largest_collapsed_sliver_edge_mm"] = maximum_edge
        metrics["components"] = count_components(bm)
        metrics["removed_components"] = len(parts) - 1
        metrics["removed_vertex_fraction"] = round(removed_fraction, 6)
        metrics["planar_base_area_mm2"] = round(sum(
            face.calc_area() for face in bm.faces if all(abs(v.co.z) < 2e-6 for v in face.verts)
        ) * 1e6, 2)
        require_print_metrics(bm, metrics, "before export")
        bm.to_mesh(body.data)
    finally:
        bm.free()
    body.data.update()
    for polygon in body.data.polygons:
        polygon.use_smooth = True
    return body, metrics


def require_print_metrics(bm, metrics, stage):
    faults = {
        key: metrics[key]
        for key in ("boundary_edges", "nonmanifold_edges", "nonmanifold_vertices", "degenerate_faces")
        if metrics[key]
    }
    if faults:
        bad_edges = [
            (round(edge.calc_length() * 1000, 5), round(edge.verts[0].co.z * 1000, 5))
            for edge in bm.edges if not edge.is_manifold
        ][:8]
        slivers = [
            (round(face.calc_center_median().z * 1000, 4), [round(e.calc_length() * 1000, 4) for e in face.edges])
            for face in bm.faces if face.calc_area() < MIN_TRIANGLE_AREA_M2
        ][:5]
        raise ValueError(
            f"Print topology {stage}: {faults}. "
            f"Bad edge length and height (mm): {bad_edges}. "
            f"Sliver height and edge lengths (mm): {slivers}"
        )
    require(metrics["components"] == 1, f"Print mesh must have a single shell: {metrics['components']}")
    require(metrics["signed_volume_mm3"] > 0, "Print mesh must enclose a positive volume")
    require(metrics["planar_base_area_mm2"] >= 60, "Print base has insufficient planar contact")


def animation_edge_deformation(mesh, frames, height):
    positions = frames[0]
    indices = np.empty(2 * len(mesh.edges), dtype=np.int32)
    mesh.edges.foreach_get("vertices", indices)
    first, second = indices.reshape(-1, 2).T
    lengths = np.linalg.norm(positions[first] - positions[second], axis=1)
    valid = lengths >= height * 0.001
    first, second, lengths = first[valid], second[valid], lengths[valid]
    if not len(lengths):
        return {}
    peak = np.ones(len(lengths), dtype=np.float64)
    for frame in frames[1:-1]:
        peak = np.maximum(peak, np.linalg.norm(frame[first] - frame[second], axis=1) / lengths)
    centers = (positions[first] + positions[second]) * 0.5 / height
    tail_region = (
        (np.abs(centers[:, 0]) > 0.115) & (centers[:, 2] > 0.28) & (centers[:, 2] < 0.47)
    )
    return {
        scope: {
            "sampled_edges": len(values),
            "p99_peak_length_ratio": round(float(np.percentile(values, 99)), 4),
            "max_peak_length_ratio": round(float(values.max()), 4),
            "edges_over_1_5_ratio": int(np.count_nonzero(values > 1.5)),
        }
        for scope, values in (("whole_mesh", peak), ("lower_lateral_region", peak[tail_region]))
        if len(values)
    }


def validate_animation(path, source_pbr, source_images, height, motion="idle", rig_type="humanoid"):
    document = glb_document(path)
    require(document.get("skins") and document.get("animations"), "Animation GLB lacks a skin or a clip")
    require(len(document["skins"][0]["joints"]) >= 17, "Too few exported skin joints")
    require(
        all(
            {"JOINTS_0", "WEIGHTS_0"} <= set(primitive["attributes"])
            for mesh in document["meshes"] for primitive in mesh["primitives"]
        ),
        "An animated primitive is missing skin attributes",
    )
    pbr = pbr_counts(document)
    for key in (
        "base_color_maps", "metallic_roughness_maps", "normal_maps",
        "occlusion_maps", "emissive_maps", "vertex_color_primitives",
    ):
        require(pbr[key] >= source_pbr[key], f"Animation export lost {key}")
    require(pbr["images"] == pbr["embedded_images"], "Animation GLB contains external image dependencies")
    validate_material_uvs(document)
    exported_images = embedded_image_resources(path, document)
    clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=True)
    image_dimensions = [
        {"name": image.name, "width": image.size[0], "height": image.size[1]}
        for image in bpy.data.images if image.type == "IMAGE" and image.size[0] > 0 and image.size[1] > 0
    ]
    require(not exported_images or image_dimensions, "Exported textures could not be read by Blender")
    scene = bpy.context.scene
    rig = next(obj for obj in scene.objects if obj.type == "ARMATURE")
    mesh = next(
        obj for obj in scene.objects
        if obj.type == "MESH" and any(modifier.type == "ARMATURE" and modifier.object == rig for modifier in obj.modifiers)
    )
    tracks = getattr(rig.animation_data, "nla_tracks", None)
    active = rig.animation_data.action or (tracks[0].strips[0].action if tracks and tracks[0].strips else None)
    require(active is not None, "The reimported rig has no animation")
    start, end = active.frame_range
    require(abs((end - start) / FPS - (FRAME_END - 1) / FPS) < 0.08, "Animation duration changed on round trip")
    gentle = rig_type == "humanoid" and motion in ("idle", "greeting")
    samples = (
        [start + (end - start) * fraction for fraction in (0, 0.25, 0.42, 0.75, 1)]
        if gentle else np.linspace(start, end, 17)
    )
    paw_names = ()
    if rig_type == "quadruped":
        from quadruped import FOOT_BONES
        paw_names = FOOT_BONES
    records = []
    paw_locations = []
    for frame in samples:
        scene.frame_set(math.floor(frame), subframe=frame % 1)
        evaluated = mesh.evaluated_get(bpy.context.evaluated_depsgraph_get())
        records.append(world_points(evaluated))
        if paw_names:
            paw_locations.append(np.array([
                tuple(rig.matrix_world @ rig.pose.bones[label].head) for label in paw_names
            ]))
    vertex_motion = [np.linalg.norm(frame - records[0], axis=1) for frame in records[1:]]
    kick = np.max(vertex_motion, axis=0)
    drift = np.linalg.norm(records[-1] - records[0], axis=1)
    feet = records[0][:, 2] < 0.1 * height
    foot_motion = float(kick[feet].max()) if feet.any() else 0
    ground = [float(frame[:, 2].min()) for frame in records]
    spans = [float(np.ptp(frame[:, 2])) for frame in records]
    max_paw_motion = None
    if paw_locations:
        max_paw_motion = float(np.linalg.norm(np.array(paw_locations) - paw_locations[0], axis=2).max())
    minimum_motion = 0.024 if rig_type == "quadruped" else 0.028
    require(kick.max() >= height * minimum_motion, "The exported animation does not visibly deform the mesh")
    if motion != "lie-down":
        require(drift.max() <= height * 0.001, "The first and last animated frames do not match")
    if gentle:
        require(kick.max() <= height * 0.36, "The test gesture has unexpectedly large geometry distortion")
        require(foot_motion <= height * 0.006, "The looping gesture moves the feet unexpectedly")
    else:
        require(min(ground) >= height * (-0.035 if rig_type == "quadruped" else -0.012),
                "The animation pushes the mesh visibly through the ground")
        if motion in ("run", "chase"):
            tracked_motion = max_paw_motion if max_paw_motion is not None else foot_motion
            require(tracked_motion >= height * 0.05, "The gait does not visibly move the feet")
            require(max(ground) <= height * 0.12, "The gait lacks a near-ground phase")
        elif motion == "jump":
            require(max(ground) >= height * 0.10, "The jump does not clear the ground")
        elif motion == "crouch":
            require(spans[0] - min(spans) >= height * 0.08, "The crouch does not lower the torso")
        elif motion == "lie-down":
            require(spans[0] - spans[-1] >= height * 0.14, "The final lying pose stays too high")
            require(abs(ground[-1]) <= height * 0.045, "The final lying pose does not rest near the ground")
        elif max_paw_motion is not None:
            require(max_paw_motion <= height * 0.025, "The quadruped idle moves the planted paws")
    return {
        "clip": document["animations"][0].get("name", active.name),
        "duration_s": round((end - start) / FPS, 3),
        "joints": len(document["skins"][0]["joints"]),
        "triangles": sum(
            int(document["accessors"][primitive["indices"]]["count"] / 3)
            for mesh_doc in document["meshes"] for primitive in mesh_doc["primitives"]
        ),
        "peak_vertex_motion_mm": round(float(kick.max()) * 1000, 3),
        "loop_max_drift_mm": round(float(drift.max()) * 1000, 4),
        "motion": motion,
        "rig_type": rig_type,
        "looping": motion != "lie-down" if rig_type == "humanoid" else motion in {"idle", "chase", "run"},
        "sampled_frames": len(records),
        "max_foot_slip_mm": round(foot_motion * 1000, 3) if gentle else None,
        "max_foot_vertex_motion_mm": round(foot_motion * 1000, 3),
        "max_paw_motion_mm": round(max_paw_motion * 1000, 3) if max_paw_motion is not None else None,
        "minimum_ground_clearance_mm": round(min(ground) * 1000, 3),
        "maximum_ground_clearance_mm": round(max(ground) * 1000, 3),
        "minimum_posture_height_mm": round(min(spans) * 1000, 3),
        "end_posture_height_mm": round(spans[-1] * 1000, 3),
        "edge_deformation": animation_edge_deformation(mesh.data, records, height),
        "pbr": pbr,
        "embedded_image_resources": exported_images,
        "reimported_image_dimensions": image_dimensions,
        "source_image_hashes_retained": (
            {image["sha256"] for image in source_images} <= {image["sha256"] for image in exported_images}
            if source_images else None
        ),
    }


def validate_print(path, size_mm, import_stl=False):
    clear_scene()
    if import_stl:
        bpy.ops.wm.stl_import(filepath=str(path), global_scale=0.001, forward_axis="Y", up_axis="Z")
    else:
        document = glb_document(path)
        require(not document.get("skins") and not document.get("animations"), "Print GLB contains rig data")
        bpy.ops.import_scene.gltf(filepath=str(path), merge_vertices=True)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    require(len(meshes) == 1, f"Expected one reimported print object, got {len(meshes)}")
    mesh = meshes[0]
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh.data)
        bm.transform(mesh.matrix_world)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
        metrics = topology(bm)
        metrics["components"] = count_components(bm)
        minimum = min(v.co.z for v in bm.verts)
        maximum = max(v.co.z for v in bm.verts)
        metrics["height_mm"] = round((maximum - minimum) * 1000, 4)
        metrics["ground_mm"] = round(minimum * 1000, 4)
        metrics["planar_base_area_mm2"] = round(sum(
            face.calc_area() for face in bm.faces if all(abs(v.co.z - minimum) < 3e-6 for v in face.verts)
        ) * 1e6, 2)
        require_print_metrics(bm, metrics, f"reimported {path.suffix}")
        require(abs(metrics["height_mm"] - size_mm) <= 0.15, "Print round-trip changed model scale")
        require(abs(metrics["ground_mm"]) <= 0.025, "Print round-trip lost the ground plane")
    finally:
        bm.free()
    return metrics


def render_review(body, printed, folder, height, source_pbr, motion, include_animation):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 12
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x, scene.render.resolution_y = 450, 480
    scene.render.resolution_percentage = 100
    scene.view_settings.view_transform = "AgX"
    world = bpy.data.worlds.new("Review Studio")
    world.use_nodes = True
    world.node_tree.nodes.get("Background").inputs["Color"].default_value = (0.10, 0.16, 0.20, 1)
    world.node_tree.nodes.get("Background").inputs["Strength"].default_value = 0.45
    scene.world = world
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, -0.00015))
    floor = bpy.context.object
    floor.name = "Review Floor"
    floor_material = bpy.data.materials.new("Slate Studio Floor")
    floor_material.use_nodes = True
    floor_shader = next(node for node in floor_material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    floor_shader.inputs["Base Color"].default_value = (0.045, 0.068, 0.09, 1)
    floor_shader.inputs["Roughness"].default_value = 0.72
    floor.data.materials.append(floor_material)
    clay = bpy.data.materials.new("Review Ceramic")
    clay.use_nodes = True
    clay_shader = next(node for node in clay.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    clay_shader.inputs["Base Color"].default_value = (0.46, 0.50, 0.49, 1)
    clay_shader.inputs["Roughness"].default_value = 0.52
    if include_animation and not (source_pbr["base_color_maps"] or source_pbr["vertex_color_primitives"]):
        body.data.materials.clear()
        body.data.materials.append(clay)
    if printed is not None:
        printed.data.materials.append(clay)

    bpy.ops.object.camera_add()
    camera = bpy.context.object
    camera.data.type = "ORTHO"
    scene.camera = camera
    lights = []
    for label, offset, color, energy in (
        ("Main", (-1.6, -2.1, 2.5), (1.0, 0.89, 0.79), 430),
        ("Fill", (1.8, -0.9, 1.8), (0.69, 0.85, 1), 250),
        ("Edge", (0.35, 1.9, 2.35), (0.87, 0.92, 1), 410),
    ):
        lamp_data = bpy.data.lights.new(label, "AREA")
        lamp_data.color = color
        lamp = bpy.data.objects.new(label, lamp_data)
        bpy.context.collection.objects.link(lamp)
        lights.append((lamp, Vector(offset), energy))
    views = []
    if include_animation:
        frames_and_angles = {
            "idle": ((1, 0), (19, 20), (55, -32)),
            "jump": ((1, 0), (36, 22), (45, -32)),
            "lie-down": ((1, 0), (49, 74), (73, -96)),
        }.get(motion, ((1, 0), (31, 20), (40, -32)))
        views.extend(
            (label, frame, angle, body, height)
            for label, (frame, angle) in zip(ANIMATION_REVIEWS, frames_and_angles, strict=True)
        )
    if printed is not None:
        print_height = float(np.ptp(points(printed.data)[:, 2]))
        views.append((PRINT_REVIEW, 1, 27, printed, print_height))
    paths = []
    for label, frame, angle, obj, scale in views:
        body.hide_render = obj != body
        if printed is not None:
            printed.hide_render = obj != printed
        scene.frame_set(frame)
        floor.scale = (scale * 40, scale * 40, scale * 40)
        for lamp, offset, energy in lights:
            lamp.location = offset * scale
            lamp.data.energy = energy * scale * scale
            lamp.data.size = scale * 1.5
            lamp.rotation_euler = (Vector((0, 0, scale * 0.6)) - lamp.location).to_track_quat("-Z", "Y").to_euler()
        azimuth = math.radians(angle)
        elevated = 0.94 if obj == printed else 0.73
        focus = Vector((0, 0, scale * 0.51))
        coordinates = None
        dynamic_view = obj == body and motion in {"run", "chase", "jump", "crouch", "lie-down"} and frame != 1
        if dynamic_view:
            evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
            coordinates = world_points(evaluated)
            low, high = coordinates.min(axis=0), coordinates.max(axis=0)
            low[2] = min(0.0, low[2])
            focus = Vector((low + high) * 0.5)
            if motion == "lie-down":
                elevated = 1.65
        camera.location = focus + Vector((
            3.2 * scale * math.sin(azimuth), -3.2 * scale * math.cos(azimuth), scale * (elevated - 0.51),
        ))
        camera.rotation_euler = (focus - camera.location).to_track_quat("-Z", "Y").to_euler()
        ortho = max(scale * 1.25, float(np.ptp(points(obj.data)[:, 0])) * 1.56)
        if coordinates is not None:
            projected = (coordinates - np.asarray(focus)) @ np.array(camera.rotation_euler.to_matrix())
            frame_width = 2.35 * float(np.max(np.abs(projected[:, 0])))
            frame_height = 2.35 * float(np.max(np.abs(projected[:, 1])))
            ortho = max(scale * 0.78, frame_width, frame_height)
        camera.data.ortho_scale = ortho
        camera.data.clip_start = scale * 0.004
        camera.data.clip_end = scale * 30
        path = folder / f"{label}.png"
        scene.render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        paths.append(path)
    return paths


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish_outputs(staged, destination, filenames, replace):
    """Publish the manifest last and roll back ordinary publication errors."""
    lock = destination / f".{filenames[-1]}.lock"
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Another process is publishing {filenames[-1]}") from error
    backup = staged / "previous"
    displaced = []
    published = []
    try:
        backup.mkdir()
        for filename in reversed(filenames):
            output = destination / filename
            if output.exists():
                require(replace, f"Concurrent output appeared: {output.name}")
                os.replace(output, backup / filename)
                displaced.append(filename)
        for filename in filenames:
            os.replace(staged / filename, destination / filename)
            published.append(filename)
    except BaseException:
        for filename in reversed(published):
            os.replace(destination / filename, staged / filename)
        for filename in reversed(displaced):
            os.replace(backup / filename, destination / filename)
        raise
    finally:
        lock.rmdir()


def run(options):
    started = time.perf_counter()
    want_animation = options.purpose in ("animation", "both")
    want_print = options.purpose in ("print", "both")
    source_glb = options.input.resolve(strict=True)
    destination = options.output_dir.resolve()
    source_data = glb_document(source_glb)
    source_pbr = pbr_counts(source_data)
    source_images = (
        embedded_image_resources(source_glb, source_data) if want_animation or options.require_pbr else []
    )
    if options.require_pbr:
        require(
            source_pbr["base_color_maps"] > 0 and source_pbr["metallic_roughness_maps"] > 0
            and source_pbr["images"] == source_pbr["embedded_images"],
            "The source GLB does not contain embedded base color and metallic-roughness maps",
        )
    name = options.name
    animation_name = f"{name}-animated.glb"
    print_name = f"{name}-print.glb"
    stl_name = f"{name}-print.stl"
    filenames = []
    if want_animation:
        filenames.append(animation_name)
    if want_print:
        filenames += [print_name, stl_name]
    if options.review:
        labels = ANIMATION_REVIEWS if want_animation else ()
        if want_print:
            labels += (PRINT_REVIEW,)
        filenames += [f"{name}-{label}.png" for label in labels]
    manifest = f"{name}-validation.json"
    filenames.append(manifest)
    require(source_glb not in {destination / filename for filename in filenames}, "Output would overwrite the source GLB")
    if not options.replace:
        require(not any((destination / filename).exists() for filename in filenames), "Outputs exist; choose a new directory or pass --replace")
    destination.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=destination) as scratch:
        temporary = Path(scratch)
        animated_path, print_path, stl_path = temporary / animation_name, temporary / print_name, temporary / stl_name
        body = import_source(source_glb, name)
        facing = options.facing
        if options.rig_type == "quadruped" and facing == "auto":
            from quadruped import infer_facing
            facing = infer_facing(body)
        facing = canonical_shape(body, facing, options.target_height_m)
        input_vertices = len(body.data.vertices)
        input_faces = len(body.data.polygons)
        joints, rear_hair, animation_elapsed, motion = None, None, None, None
        if want_animation:
            bound_at = time.perf_counter()
            motion = options.motion
            if options.rig_type == "quadruped":
                from quadruped import animate_quadruped, rig_quadruped
                rig, joints = rig_quadruped(body, name, options.target_height_m)
                motion = "idle" if motion == "auto" else motion
                animate_quadruped(rig, motion, options.motion_scale)
            else:
                coords = points(body.data) / options.target_height_m
                joints = landmarks(coords, options.rig_landmarks, options.rig_profile)
                segments = bone_segments(joints)
                rear_hair = options.rear_hair or options.twin_tails
                rig = rig_character(body, name, options.target_height_m, joints, segments, rear_hair, options.twin_tails)
                if motion == "auto":
                    motion = "idle" if rear_hair or options.rig_profile == "compact" else "greeting"
                if motion in {"idle", "greeting"}:
                    gesture(rig, motion == "idle", options.motion_scale)
                else:
                    from humanoid_motion import animate_humanoid
                    animate_humanoid(rig, body, motion, options.motion_scale, options.target_height_m)
            export_glb(animated_path, (body, rig), animated=True)
            animation_elapsed = round(time.perf_counter() - bound_at, 3)

        printable, print_metrics, print_elapsed = None, None, None
        if want_print:
            print_at = time.perf_counter()
            printable, print_metrics = build_print(
                body, f"{name}_Print", options.print_height_mm, options.print_voxel_mm,
            )
            export_glb(print_path, (printable,), animated=False)
            select_objects(printable)
            bpy.ops.wm.stl_export(
                filepath=str(stl_path), export_selected_objects=True, global_scale=1000,
                forward_axis="Y", up_axis="Z", ascii_format=False,
            )
            print_elapsed = round(time.perf_counter() - print_at, 3)
        render_elapsed = None
        if options.review:
            render_at = time.perf_counter()
            previews = render_review(
                body, printable, temporary, options.target_height_m, source_pbr, motion, want_animation,
            )
            for preview in previews:
                preview.rename(temporary / f"{name}-{preview.name}")
            render_elapsed = round(time.perf_counter() - render_at, 3)

        animation, printed_glb, printed_stl = None, None, None
        limits = []
        if want_animation:
            animation = validate_animation(
                animated_path, source_pbr, source_images, options.target_height_m, motion, options.rig_type,
            )
            limits += [
                f"Automatic {options.rig_type} bone placement and weights for the delivered animation.",
                "Hair, cloth, fingers, facial expressions and arbitrary poses were not physically simulated.",
            ]
        if want_print:
            printed_glb = validate_print(print_path, options.print_height_mm)
            printed_stl = validate_print(stl_path, options.print_height_mm, import_stl=True)
            limits.append(
                "Print topology and dimensions verified in Blender. Physical printing and slicer supports were not tested."
            )
        evidence = {
            "mechanical_validation": "PASS",
            "visual_review": "NOT_RUN",
            "purpose": options.purpose,
            "source_glb": source_glb.name,
            "source_sha256": sha256(source_glb),
            "source_vertices": input_vertices,
            "source_faces": input_faces,
            "source_pbr": source_pbr,
            "embedded_source_images": source_images,
            "processor_sha256": sha256(Path(__file__)),
            "blender": bpy.app.version_string,
            "input_facing_after_import": facing,
            "animation_height_m": options.target_height_m if want_animation else None,
            "rig_type": options.rig_type if want_animation else None,
            "rig_profile": options.rig_profile if want_animation and options.rig_type == "humanoid" else None,
            "rear_hair_weighting": rear_hair,
            "twin_tails": options.twin_tails if want_animation else None,
            "motion_scale": options.motion_scale if want_animation else None,
            "authoring_up": "+Z",
            "export_glb_up": "+Y",
            "animation": animation,
            "joints_in_height_units": joints,
            "print_height_mm": options.print_height_mm if want_print else None,
            "print_voxel_mm": options.print_voxel_mm if want_print else None,
            "print_source_mesh": print_metrics,
            "print_glb_roundtrip": printed_glb,
            "print_stl_roundtrip": printed_stl,
            "durations_s": {
                "animation": animation_elapsed,
                "print": print_elapsed,
                "review": render_elapsed,
                "total": round(time.perf_counter() - started, 3),
            },
            "files": {
                path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)}
                for path in sorted(temporary.iterdir()) if path.is_file()
            },
            "limits": limits,
        }
        (temporary / manifest).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
        publish_outputs(temporary, destination, filenames, options.replace)
        print(f"PASS {destination / manifest}")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    run(parse_arguments())
