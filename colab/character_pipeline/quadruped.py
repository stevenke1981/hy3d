"""Fit a standing cat or dog and author baked, exportable quadruped actions."""

from __future__ import annotations

import math
from collections.abc import Mapping

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

QUADRUPED_MOTIONS = ("idle", "chase", "run", "jump", "crouch", "lie-down")
FOOT_BONES = ("Paw_Front_L", "Paw_Front_R", "Paw_Hind_L", "Paw_Hind_R")
FPS = 24
FRAME_END = 73
_LEGS = ("Front_L", "Front_R", "Hind_L", "Hind_R")
_CLIP_NAMES = {
    "idle": "Quadruped_Idle",
    "chase": "Quadruped_Chase",
    "run": "Quadruped_Run",
    "jump": "Quadruped_Jump",
    "crouch": "Quadruped_Crouch",
    "lie-down": "Quadruped_Lie_Down",
}
BoneSegment = tuple[Vector, Vector, str | None]


def _positions(body: bpy.types.Object) -> np.ndarray:
    data = np.empty((len(body.data.vertices), 3), dtype=np.float32)
    body.data.vertices.foreach_get("co", data.reshape(-1))
    if not len(data) or not np.isfinite(data).all() or np.ptp(data[:, 2]) < 1e-5:
        raise ValueError("The quadruped needs a finite, upright mesh with measurable height.")
    return data


def infer_facing(body: bpy.types.Object) -> str:
    """Choose the long horizontal axis, then prefer the broader head end."""
    coords = _positions(body)
    ground = float(coords[:, 2].min())
    height = float(np.ptp(coords[:, 2]))
    upper = coords[coords[:, 2] >= ground + 0.4 * height]
    if len(upper) < 12:
        upper = coords
    bounds = np.quantile(upper[:, :2], (0.05, 0.95), axis=0)
    spans = bounds[1] - bounds[0]
    axis = int(np.argmax(spans))
    across = 1 - axis
    ends = np.quantile(upper[:, axis], (0.22, 0.78))
    width = max(float(spans[across]), height * 0.05)

    def head_score(end: np.ndarray) -> float:
        lateral = np.quantile(end[:, across], (0.1, 0.9))
        breadth = (lateral[1] - lateral[0]) / width
        raised = (np.median(end[:, 2]) - ground) / height
        return float(breadth + 0.22 * raised)

    low = head_score(upper[upper[:, axis] <= ends[0]])
    high = head_score(upper[upper[:, axis] >= ends[1]])
    return ("+" if high > low + 0.035 else "-") + "xy"[axis]


def _fit_segments(
    points: np.ndarray, height: float
) -> tuple[dict[str, BoneSegment], float, float]:
    floor = float(points[:, 2].min())
    planar = np.quantile(points[:, :2], (0.025, 0.975), axis=0)
    center_x = float(planar[:, 0].mean())
    center_y = float(planar[:, 1].mean())
    lateral = float(planar[1, 0] - planar[0, 0])
    length = float(planar[1, 1] - planar[0, 1])
    feet_region = points[points[:, 2] <= floor + 0.24 * height]
    if len(feet_region) >= 8:
        lower_ends = np.quantile(feet_region[:, 1], (0.12, 0.88))
        if lower_ends[1] - lower_ends[0] > 0.28 * length:
            center_y = float(lower_ends.mean())

    foot_locations: dict[str, Vector] = {}
    for leg in _LEGS:
        front = leg.startswith("Front")
        side = 1 if leg.endswith("_L") else -1
        branch = feet_region[
            ((feet_region[:, 1] < center_y) == front)
            & ((feet_region[:, 0] - center_x) * side > 0.015 * height)
        ]
        if len(branch) >= 4:
            low = branch[branch[:, 2] <= np.quantile(branch[:, 2], 0.4)]
            x, y = np.median(low[:, :2], axis=0)
        else:
            x = center_x + side * max(0.23 * lateral, 0.10 * height)
            y = center_y + (-1 if front else 1) * 0.24 * length
        foot_locations[leg] = Vector((x, y, floor + 0.06 * height))

    front_y = sum(foot_locations[leg].y for leg in _LEGS[:2]) / 2
    hind_y = sum(foot_locations[leg].y for leg in _LEGS[2:]) / 2
    shoulders = points[
        (points[:, 2] > floor + 0.46 * height)
        & (points[:, 2] < floor + 0.85 * height)
        & (points[:, 1] >= front_y)
        & (points[:, 1] <= hind_y)
    ]
    body_level = (
        float(np.quantile(shoulders[:, 2], 0.6)) if len(shoulders) else floor + 0.65 * height
    )
    torso_mid = Vector((center_x, (front_y + hind_y) / 2, body_level))
    chest = Vector((center_x, front_y, body_level + 0.015 * height))
    pelvis = Vector((center_x, hind_y, body_level))
    head_region = points[
        (points[:, 1] < front_y - 0.04 * height) & (points[:, 2] > body_level - 0.05 * height)
    ]
    head_height = (
        float(np.median(head_region[:, 2])) if len(head_region) else body_level + 0.14 * height
    )
    head_end = min(float(planar[0, 1]), front_y - 0.16 * height)
    head_base = Vector((center_x, (front_y + head_end) / 2, head_height))
    tail_region = points[
        (points[:, 1] > hind_y + 0.14 * height) & (points[:, 2] > body_level - 0.12 * height)
    ]
    tail_end = (
        Vector((center_x, float(np.quantile(tail_region[:, 1], 0.85)), float(np.median(tail_region[:, 2]))))
        if len(tail_region) else pelvis + Vector((0, 0.13 * height, 0.04 * height))
    )
    root = Vector((center_x, center_y, floor))
    bones: dict[str, BoneSegment] = {
        "Root": (root, root + Vector((0, 0, 0.13 * height)), None),
        "Spine": (pelvis, torso_mid, "Root"),
        "Chest": (torso_mid, chest, "Spine"),
        "Neck": (chest, head_base, "Chest"),
        "Head": (head_base, Vector((center_x, head_end, head_height)), "Neck"),
        "Tail": (pelvis, tail_end, "Spine"),
    }
    for leg, ankle in foot_locations.items():
        front = leg.startswith("Front")
        parent = "Chest" if front else "Spine"
        shoulder = Vector((
            center_x + (ankle.x - center_x) * 0.85,
            ankle.y + (0.025 if front else -0.035) * height,
            body_level - (0.03 if front else 0.025) * height,
        ))
        knee = shoulder.lerp(ankle, 0.49)
        knee.y += (0.10 if front else -0.105) * height
        toe = ankle + Vector((0.0, -0.075 * height, -0.047 * height))
        bones[f"Upper_{leg}"] = (shoulder, knee, parent)
        bones[f"Lower_{leg}"] = (knee, ankle, f"Upper_{leg}")
        bones[f"Paw_{leg}"] = (ankle, toe, f"Lower_{leg}")
    return bones, center_x, center_y


def _bind_weights(
    body: bpy.types.Object, armature: bpy.types.Object, points: np.ndarray,
    bones: Mapping[str, BoneSegment], height: float, center_x: float, center_y: float,
) -> None:
    names = [label for label in bones if label != "Root"]
    floor = bones["Root"][0].z
    scores = np.empty((len(points), len(names)), dtype=np.float32)
    low = points[:, 2] < floor + 0.38 * height
    sole_support = np.clip((floor + 0.115 * height - points[:, 2]) / (0.045 * height), 0, 1)
    for index, label in enumerate(names):
        head, tail, _ = bones[label]
        start = np.asarray(head, dtype=np.float32)
        delta = np.asarray(tail - head, dtype=np.float32)
        offset = points - start
        fraction = np.clip((offset @ delta) / (delta @ delta), 0, 1)
        distance = np.sum((offset - fraction[:, None] * delta) ** 2, axis=1)
        if label.startswith(("Upper_", "Lower_", "Paw_")):
            front = "_Front_" in label
            left = label.endswith("_L")
            wrong_quadrant = ((points[:, 1] < center_y) != front) | ((points[:, 0] > center_x) != left)
            distance[low & wrong_quadrant] += (0.75 * height) ** 2
            shoulder = bones[f"Upper_{label.split('_', 1)[1]}"][0]
            side = 1 if left else -1
            spread = max(abs(shoulder.x - center_x), 0.06 * height)
            lateral = (points[:, 0] - center_x) * side
            medial = np.clip((0.90 * spread - lateral) / (0.70 * spread), 0, 1)
            above_shoulder = np.clip((points[:, 2] - shoulder.z) / (0.075 * height), 0, 1)
            behind_joint = np.clip((np.abs(points[:, 1] - shoulder.y) - 0.13 * height) / (0.12 * height), 0, 1)
            trunk = np.clip((points[:, 2] - shoulder.z + 0.13 * height) / (0.15 * height), 0, 1)
            # Preserve the chest and belly as the limbs bend away from the torso.
            distance += ((0.31 * medial + 0.25 * above_shoulder + 0.21 * trunk * behind_joint) * height) ** 2
        if not label.startswith("Paw_"):
            distance += (0.5 * height * sole_support) ** 2
        scores[:, index] = distance
    nearest = np.argpartition(scores, 3, axis=1)[:, :4]
    selected = np.take_along_axis(scores, nearest, axis=1)
    weights = np.exp(-(selected - selected.min(axis=1, keepdims=True)) / (2 * (0.046 * height) ** 2))
    weights[weights < 0.018] = 0
    quantized = np.round(255 * weights / weights.sum(axis=1, keepdims=True)).astype(np.int16)
    quantized[np.arange(len(points)), quantized.argmax(axis=1)] += 255 - quantized.sum(axis=1)
    flat_labels, flat_weights = nearest.ravel(), quantized.ravel()
    vertex_ids = np.repeat(np.arange(len(points)), 4)
    for index, label in enumerate(names):
        group = body.vertex_groups.new(name=label)
        mask = (flat_labels == index) & (flat_weights > 0)
        ids, values = vertex_ids[mask], flat_weights[mask]
        for value in np.unique(values):
            group.add(ids[values == value].tolist(), int(value) / 255, "REPLACE")
    body.parent = armature
    modifier = body.modifiers.new(name="Quadruped Skin", type="ARMATURE")
    modifier.object = armature


def rig_quadruped(
    body: bpy.types.Object, name: str, height: float
) -> tuple[bpy.types.Object, dict[str, list[float]]]:
    """Bind a canonical Z-up, -Y-forward mesh and return the bind-pose landmarks."""
    if not math.isfinite(height) or height <= 0:
        raise ValueError("The canonical quadruped height must be positive.")
    points = _positions(body)
    bones, center_x, center_y = _fit_segments(points, height)
    data = bpy.data.armatures.new(f"{name}_QuadrupedSkeleton")
    armature = bpy.data.objects.new(f"{name}_Rig", data)
    bpy.context.collection.objects.link(armature)
    armature.show_in_front = True
    armature["quadruped_height"] = height
    bpy.ops.object.select_all(action="DESELECT")
    armature.select_set(True)
    bpy.context.view_layer.objects.active = armature
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        for label, (head, tail, parent) in bones.items():
            bone = data.edit_bones.new(label)
            bone.head, bone.tail = head, tail
            bone.use_deform = label != "Root"
            if parent:
                bone.parent = data.edit_bones[parent]
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    _bind_weights(body, armature, points, bones, height, center_x, center_y)
    return armature, {label: list(head) for label, (head, _, _) in bones.items()}


def _smooth(value: float) -> float:
    t = min(1.0, max(0.0, value))
    return t * t * (3 - 2 * t)


def _pose_matrix(position: Vector, orientation: Quaternion) -> Matrix:
    return Matrix.Translation(position) @ orientation.to_matrix().to_4x4()


def _rotated(matrix: Matrix, rx: float, ry: float, rz: float) -> Matrix:
    rotation = Quaternion((0, 0, 1), math.radians(rz))
    rotation @= Quaternion((0, 1, 0), math.radians(ry))
    rotation @= Quaternion((1, 0, 0), math.radians(rx))
    return _pose_matrix(matrix.translation, rotation @ matrix.to_quaternion())


def _step(phase: float, stance: float, stride: float, lift: float) -> tuple[float, float]:
    if phase <= stance:
        return stride * (2 * phase / stance - 1), 0.0
    swing = (phase - stance) / (1 - stance)
    return stride * (1 - 2 * _smooth(swing)), lift * math.sin(math.pi * swing)


def _animated_targets(
    motion: str, t: float
) -> tuple[float, float, float, float, float, list[tuple[float, float]]]:
    wave = math.sin(math.tau * t)
    grounded = [(0.0, 0.0)] * 4
    if motion == "idle":
        return 0.0, 0.012 * (1 - math.cos(math.tau * t)), 1.2 * wave, 2 * wave, 14 * wave, grounded
    if motion in ("chase", "run"):
        run = motion == "run"
        cycle = t * (6 if run else 4)
        offsets = (0.0, 0.12, 0.55, 0.67) if run else (0.0, 0.5, 0.5, 0.0)
        steps = [
            _step((cycle + offset) % 1, 0.46 if run else 0.63, 0.15 if run else 0.105, 0.105 if run else 0.07)
            for offset in offsets
        ]
        bob = -0.045 + (0.028 if run else 0.016) * math.sin(math.tau * cycle)
        return 0.0, bob, (4.4 if run else 2.3) * math.sin(math.tau * cycle), -5 + 3 * wave, 9 * wave, steps
    if motion == "jump":
        prepare = _smooth((t - 0.08) / 0.14) * (1 - _smooth((t - 0.23) / 0.09))
        flight = max(0.0, min(1.0, (t - 0.31) / 0.39))
        arc = 4 * flight * (1 - flight)
        landing = _smooth((t - 0.69) / 0.055) * (1 - _smooth((t - 0.75) / 0.20))
        feet = [(0.07 * arc, 0.41 * arc)] * 2 + [(-0.07 * arc, 0.37 * arc)] * 2
        return 0.34 * arc, -0.14 * prepare - 0.09 * landing, -6 * arc, 5 * arc, -14 * arc, feet
    if motion == "crouch":
        blend = _smooth((t - 0.08) / 0.28) * (1 - _smooth((t - 0.67) / 0.28))
        return 0.0, -0.22 * blend, 6 * blend, -4 * blend, -12 * blend, grounded

    blend = _smooth((t - 0.06) / 0.59)
    feet = [(-0.10 * blend, 0.0)] * 2 + [(-0.042 * blend, 0.0)] * 2
    return 0.0, -0.345 * blend, 4 * blend, 8 * blend, -19 * blend, feet


def _leg_pose(
    rest: Mapping[str, bpy.types.Bone], posed: dict[str, Matrix],
    leg: str, target: Vector, height: float,
) -> None:
    upper_label, lower_label, paw_label = (f"{part}_{leg}" for part in ("Upper", "Lower", "Paw"))
    upper, lower, paw = (rest[label] for label in (upper_label, lower_label, paw_label))
    parent = upper.parent.name
    shoulder_rest = posed[parent] @ rest[parent].matrix_local.inverted() @ upper.matrix_local
    hip = shoulder_rest.translation
    direction = target - hip
    if direction.length < 1e-6:
        direction = Vector((0, 0, -1e-5))
    distance = min(upper.length + lower.length - 1e-5,
                   max(abs(upper.length - lower.length) + 1e-5, direction.length))
    direction.normalize()
    ankle = hip + direction * distance
    span = (upper.length**2 - lower.length**2 + distance**2) / (2 * distance)
    bend = shoulder_rest.to_quaternion() @ Vector((0.0, upper.length, 0.0))
    bend -= direction * bend.dot(direction)
    if bend.length < 1e-5:
        bend = Vector((0, 1 if leg.startswith("Front") else -1, 0))
        bend -= direction * bend.dot(direction)
    bend.normalize()
    knee_center = hip + direction * span
    knee_radius = math.sqrt(max(0, upper.length**2 - span**2))
    clearance = rest["Root"].head_local.z + 0.095 * height
    up = Vector((0, 0, 1)) - direction * direction.z
    if knee_center.z + knee_radius * bend.z < clearance and up.length * knee_radius > 1e-5:
        lift_axis = up.normalized()
        lift_fraction = min(1.0, (clearance - knee_center.z) / (up.length * knee_radius))
        lateral = bend - lift_axis * bend.dot(lift_axis)
        if lateral.length < 1e-5:
            lateral = direction.cross(lift_axis)
            if leg.endswith("_R"):
                lateral.negate()
        lateral.normalize()
        bend = lift_axis * lift_fraction + lateral * math.sqrt(max(0.0, 1 - lift_fraction**2))
    knee = knee_center + bend * knee_radius
    a = (upper.tail_local - upper.head_local).rotation_difference(knee - hip)
    b = (lower.tail_local - lower.head_local).rotation_difference(ankle - knee)
    posed[upper_label] = _pose_matrix(hip, a @ upper.matrix_local.to_quaternion())
    posed[lower_label] = _pose_matrix(knee, b @ lower.matrix_local.to_quaternion())
    posed[paw_label] = _pose_matrix(ankle, paw.matrix_local.to_quaternion())


def animate_quadruped(
    armature: bpy.types.Object, motion: str, scale: float = 1.0
) -> bpy.types.Action:
    """Key a three-second clip with four explicit foot trajectories."""
    if motion not in QUADRUPED_MOTIONS:
        raise ValueError(f"Choose a quadruped motion from {', '.join(QUADRUPED_MOTIONS)}.")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("The motion scale must be positive.")
    height = float(armature["quadruped_height"])
    amplitude = min(scale, 1.25)
    state = armature.animation_data_create()
    action = bpy.data.actions.new(_CLIP_NAMES[motion])
    state.action = action
    action["loop"] = motion in ("idle", "chase", "run")
    armature["motion"] = motion
    rest = {bone.name: bone for bone in armature.data.bones}
    scene = bpy.context.scene
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = FRAME_END
    for bone in armature.pose.bones:
        bone.rotation_mode = "QUATERNION"

    for frame in range(1, FRAME_END + 1):
        t = (frame - 1) / (FRAME_END - 1)
        jump, drop, pitch, nod, wag, targets = _animated_targets(motion, t)
        raised = jump * height * amplitude
        shifted = drop * height * amplitude
        posed = {
            "Root": Matrix.Translation(Vector((0, 0, raised))) @ rest["Root"].matrix_local
        }
        for label, rotation in (
            ("Spine", (pitch, 0, 0)), ("Chest", (0, 0, 0)), ("Neck", (0.5 * nod, 0, 0)),
            ("Head", (0.5 * nod, 0, 0)), ("Tail", (0, 0, wag)),
        ):
            bone = rest[label]
            parent = bone.parent.name
            basis = posed[parent] @ rest[parent].matrix_local.inverted() @ bone.matrix_local
            if label == "Spine":
                basis.translation += Vector((0, 0, shifted))
            posed[label] = _rotated(basis, *(angle * amplitude for angle in rotation))

        for leg, (stride, lift) in zip(_LEGS, targets):
            target = rest[f"Paw_{leg}"].head_local + Vector((0, stride, lift)) * height * amplitude
            _leg_pose(rest, posed, leg, target, height)

        for label, matrix in posed.items():
            bone = rest[label]
            pose_bone = armature.pose.bones[label]
            baseline = bone.matrix_local
            if bone.parent:
                parent = bone.parent
                baseline = posed[parent.name] @ parent.matrix_local.inverted() @ baseline
            pose_bone.matrix_basis = baseline.inverted() @ matrix
            pose_bone.keyframe_insert(data_path="location", frame=frame, group=label)
            pose_bone.keyframe_insert(data_path="rotation_quaternion", frame=frame, group=label)

    scene.frame_set(1)
    return action
