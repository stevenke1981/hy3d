"""Render front, side and head inspection views of a Studio export with Blender."""

import argparse
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
from process_character import clear_scene, world_points


def load_export(path):
    clear_scene()
    if bpy.ops.import_scene.gltf(filepath=str(path)) != {"FINISHED"}:
        raise ValueError("Blender could not open the exported GLB")
    objects = list(bpy.context.scene.objects)
    head = None
    for armature in (obj for obj in objects if obj.type == "ARMATURE"):
        armature.data.pose_position = "REST"
        bone = next((b for b in armature.data.bones if b.name.lower() == "head"), None)
        if bone is not None:
            head = np.array(armature.matrix_world @ bone.head_local)
    bpy.context.view_layer.update()
    # glTF imports armature bone widgets as hidden meshes outside the actual model bounds.
    meshes = [
        obj for obj in objects
        if obj.type == "MESH" and obj.visible_get() and not obj.hide_render and len(obj.data.polygons)
    ]
    if not meshes:
        raise ValueError("No polygonal geometry to render")
    untextured = [obj for obj in meshes if not any(obj.data.materials)]
    if untextured:
        clay = bpy.data.materials.new("Inspection Clay")
        clay.use_nodes = True
        shader = clay.node_tree.nodes.get("Principled BSDF")
        shader.inputs["Base Color"].default_value = (0.34, 0.39, 0.45, 1.0)
        shader.inputs["Roughness"].default_value = 0.68
        for obj in untextured:
            obj.data.materials.append(clay)
    depsgraph = bpy.context.evaluated_depsgraph_get()
    return np.concatenate([world_points(obj.evaluated_get(depsgraph)) for obj in meshes]), head


def head_framing(coords, anchor, rig_type, low, high):
    span = high - low
    height = span[2]
    focus = (low + high) * 0.5
    if rig_type == "quadruped":
        # Canonical exports face -Y. Exclude feet when estimating an unrigged head.
        region = coords[(coords[:, 1] < low[1] + span[1] * 0.25)
                        & (coords[:, 2] >= low[2] + height * 0.40)]
        if len(region):
            first, last = np.percentile(region, [2, 98], axis=0)
            focus = (first + last) * 0.5
            if anchor is not None:
                focus[0] = anchor[0]
                focus[2] = (anchor[2] + focus[2]) * 0.5
            return focus, max(height * 0.52, 1.42 * max(last[0] - first[0], last[2] - first[2]))
        focus[2] = low[2] + height * 0.73
        focus[1] = low[1] + span[1] * 0.10
        return focus, height * 0.62

    neck = low[2] + height * 0.76
    if anchor is not None:
        focus[0] = anchor[0]
        neck = np.clip(anchor[2], low[2] + height * 0.67, low[2] + height * 0.87)
    focus[2] = (neck + high[2]) * 0.5
    return focus, max(height * 0.30, (high[2] - neck) * 1.35)


def setup_scene(scale, center):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 8
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.view_settings.view_transform = "AgX"
    scene.render.resolution_x = scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    world = bpy.data.worlds.new("Export Check Studio")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (0.12, 0.17, 0.22, 1.0)
    background.inputs["Strength"].default_value = 0.40
    scene.world = world

    for name, offset, energy, size in (
        ("Key", (-1.45, -1.7, 1.8), 320, 1.35),
        ("Fill", (1.8, -1.25, 0.75), 100, 1.85),
        ("Rim", (1.3, 1.65, 1.1), 240, 1.6),
    ):
        light = bpy.data.lights.new(name, "AREA")
        light.energy = energy * scale**2
        light.size = size * scale
        obj = bpy.data.objects.new(name, light)
        scene.collection.objects.link(obj)
        obj.location = center + Vector(offset) * scale
        obj.rotation_euler = (center - obj.location).to_track_quat("-Z", "Y").to_euler()

    camera_data = bpy.data.cameras.new("Export Check Camera")
    camera_data.type = "ORTHO"
    camera_data.clip_start = scale * 0.005
    camera_data.clip_end = scale * 30
    camera = bpy.data.objects.new("Export Check Camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    return scene, camera


def render(path, output, rig_type):
    coords, anchor = load_export(path)
    low, high = coords.min(axis=0), coords.max(axis=0)
    span = high - low
    scale = float(max(span))
    if not np.isfinite(coords).all() or scale <= 0 or span[2] <= 0:
        raise ValueError("The exported mesh has invalid bounds")
    center = Vector((low + high) * 0.5)
    scene, camera = setup_scene(scale, center)
    face, face_size = head_framing(coords, anchor, rig_type, low, high)

    for kind, focus, direction, size in (
        ("front", center, (0, -1, 0), max(span[0], span[2]) * 1.17),
        ("side", center, (1, 0, 0), max(span[1], span[2]) * 1.17),
        ("face", Vector(face), (0, -1, 0), face_size),
    ):
        camera.location = focus + Vector(direction) * scale * 3
        camera.rotation_euler = (focus - camera.location).to_track_quat("-Z", "Y").to_euler()
        camera.data.ortho_scale = float(size)
        scene.render.filepath = str(output / f"{kind}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--rig-type", choices=("humanoid", "quadruped"), required=True)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    render(args.input, args.output, args.rig_type)
