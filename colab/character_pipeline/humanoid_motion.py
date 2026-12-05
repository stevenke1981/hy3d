"""Authored in-place biped motion clips for the HY3D character rig."""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Quaternion, Vector


HUMANOID_CLIPS = {
    "chase": "Chase_Loop",
    "run": "Run_Loop",
    "jump": "Jump_Loop",
    "crouch": "Crouch_Loop",
    "lie-down": "Lie_Down",
}
FRAME_END = 73


def smoothstep(edge_start, edge_end, value):
    fraction = min(1.0, max(0.0, (value - edge_start) / (edge_end - edge_start)))
    return fraction * fraction * (3 - 2 * fraction)


def pulse(value, start, rise, fall, end):
    return smoothstep(start, rise, value) * (1 - smoothstep(fall, end, value))


def pose_quaternion(bone, angles):
    rx, ry, rz = (math.radians(angle) for angle in angles)
    orientation = (
        Quaternion((0, 0, 1), rz)
        @ Quaternion((0, 1, 0), ry)
        @ Quaternion((1, 0, 0), rx)
    )
    rest = bone.bone.matrix_local.to_quaternion()
    return rest.inverted() @ orientation @ rest


def walking_pose(t, chase):
    phase = 2 * math.pi * (5 if chase else 4) * t
    stride = 41 if chase else 35
    lean = 20 if chase else 10
    twist = math.sin(phase)
    transforms = {
        "spine": (lean, 0, 2.5 * twist),
        "chest": (2.5, 0, -6.0 * twist),
        "head": (-0.52 * lean, 0, 2.0 * twist),
    }
    for side, offset, sign in (("L", 0.0, 1), ("R", math.pi, -1)):
        local_phase = phase + offset
        swing = math.sin(local_phase)
        lift = max(0.0, -math.cos(local_phase))
        transforms.update({
            f"thigh.{side}": (-stride * swing, 0, 0),
            f"shin.{side}": (8 + 57 * lift, 0, 0),
            f"foot.{side}": (-9 - 19 * lift + 9 * swing, 0, 0),
            f"toe.{side}": (-13 * lift, 0, 0),
            f"upper_arm.{side}": (23 * swing - (13 if chase else 2), 9 * sign, 0),
            f"forearm.{side}": (-53 + (12 if chase else 8) * swing, 0, 0),
            f"hand.{side}": (8 * swing, 0, 0),
        })
    return transforms, 0.016 * abs(twist) ** 5


def crouch_pose(amount, arm_lift=0.0):
    transforms = {
        "spine": (20 * amount, 0, 0),
        "chest": (9 * amount, 0, 0),
        "head": (-17 * amount, 0, 0),
    }
    for side, sign in (("L", 1), ("R", -1)):
        transforms.update({
            f"thigh.{side}": (-60 * amount, 0, 0),
            f"shin.{side}": (101 * amount, 0, 0),
            f"foot.{side}": (-41 * amount, 0, 0),
            f"upper_arm.{side}": (-17 * amount - 12 * arm_lift, -26 * sign * arm_lift, 0),
            f"forearm.{side}": (-32 * amount - 29 * arm_lift, 0, 0),
        })
    return transforms


def jump_pose(t):
    launch = pulse(t, 0.0, 0.20, 0.21, 0.30)
    landing = pulse(t, 0.66, 0.76, 0.83, 1.0)
    tuck = pulse(t, 0.30, 0.43, 0.52, 0.67)
    amount = max(0.82 * launch, 0.70 * landing, 0.28 * tuck)
    lift_arms = pulse(t, 0.17, 0.34, 0.48, 0.78)
    flight = (t - 0.29) / (0.67 - 0.29)
    ground_clearance = 0.25 * max(0.0, 4 * flight * (1 - flight))
    return crouch_pose(amount, lift_arms), ground_clearance


def lying_pose(t):
    amount = smoothstep(0.0, 0.65, t)
    transforms = {
        "root": (-90 * amount, 0, 0),
        "head": (7 * amount, 0, 0),
    }
    for side, sign in (("L", 1), ("R", -1)):
        transforms.update({
            f"upper_arm.{side}": (0, 15 * sign * amount, 0),
            f"forearm.{side}": (-8 * amount, 0, 0),
            f"thigh.{side}": (-5 * amount, 0, 0),
            f"shin.{side}": (9 * amount, 0, 0),
        })
    return transforms, 0.0


def motion_pose(motion, t):
    if motion in {"run", "chase"}:
        return walking_pose(t, motion == "chase")
    if motion == "jump":
        return jump_pose(t)
    if motion == "crouch":
        return crouch_pose(pulse(t, 0.0, 0.30, 0.68, 1.0)), 0.0
    if motion == "lie-down":
        return lying_pose(t)
    raise ValueError(f"Unknown humanoid motion: {motion}")


def lowest_rendered_point(body):
    evaluated = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
    vertices = evaluated.data.vertices
    coords = np.empty(len(vertices) * 3, dtype=np.float32)
    vertices.foreach_get("co", coords)
    coords = coords.reshape(-1, 3)
    transform = np.array(evaluated.matrix_world, dtype=np.float32)[2]
    return float((coords @ transform[:3]).min() + transform[3])


def animate_humanoid(armature, body, motion, scale, height):
    scene = bpy.context.scene
    root = armature.pose.bones["root"]
    rest_root = root.bone.matrix_local.to_quaternion().inverted()
    for frame in range(1, FRAME_END + 1):
        t = (frame - 1) / (FRAME_END - 1)
        transforms, ground_clearance = motion_pose(motion, t)
        scene.frame_set(frame)
        root.location = Vector((0, 0, 0))
        for name, angles in transforms.items():
            bone = armature.pose.bones[name]
            bone.rotation_mode = "QUATERNION"
            amplitude = 1.0 if motion == "lie-down" and name == "root" else scale
            bone.rotation_quaternion = pose_quaternion(bone, [angle * amplitude for angle in angles])
        bpy.context.view_layer.update()
        correction = ground_clearance * height * scale - lowest_rendered_point(body)
        root.location = rest_root @ Vector((0, 0, correction))
        root.keyframe_insert(data_path="location", frame=frame, group="root")
        for name in transforms:
            bone = armature.pose.bones[name]
            bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=name)
    action = armature.animation_data.action
    action.name = HUMANOID_CLIPS[motion]
    action["loop"] = motion != "lie-down"
    scene.frame_set(1)
    return action
