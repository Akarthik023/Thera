"""Canonical joints and movement features shared by the server pipeline and the live engine.

This module is the single definition of every feature name used in exercise templates. The mobile app's
TypeScript engine must implement the same formulas (see docs/ENGINE_SPEC.md).

Coordinates are 2D image coordinates with y pointing down. "left"/"right" are the person's anatomical
sides (the MediaPipe and COCO convention), not the side of the image.
All angles are approximate 2D values from a single camera: not clinical range-of-motion measurements.
"""

import math
from collections.abc import Mapping

CANONICAL_JOINTS: tuple[str, ...] = (
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
JOINT_INDEX = {name: i for i, name in enumerate(CANONICAL_JOINTS)}

# Index of each canonical joint in the source model's keypoint layout.
COCO17_INDEX = {
    "nose": 0, "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10, "left_hip": 11, "right_hip": 12, "left_knee": 13,
    "right_knee": 14, "left_ankle": 15, "right_ankle": 16,
}
MEDIAPIPE33_INDEX = {
    "nose": 0, "left_shoulder": 11, "right_shoulder": 12, "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16, "left_hip": 23, "right_hip": 24, "left_knee": 25,
    "right_knee": 26, "left_ankle": 27, "right_ankle": 28,
}

SKELETON_EDGES: tuple[tuple[str, str], ...] = (
    ("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"), ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"), ("left_hip", "right_hip"), ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"), ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
)

# feature name -> (kind, joints, description)
#   angle:            interior angle in degrees at the middle joint (180 = straight line)
#   vertical_tilt:    angle of the mid-hip -> mid-shoulder line from vertical (0 = upright trunk)
#   horizontal_tilt:  angle of the line between two joints from horizontal (0 = level)
FEATURE_DEFS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "left_elbow_angle": ("angle", ("left_shoulder", "left_elbow", "left_wrist"), "Left elbow angle, 180 = straight"),
    "right_elbow_angle": ("angle", ("right_shoulder", "right_elbow", "right_wrist"), "Right elbow angle, 180 = straight"),
    "left_shoulder_angle": (
        "angle", ("left_hip", "left_shoulder", "left_elbow"),
        "Left arm-to-trunk angle (abduction in frontal view, flexion in side view), 0 = arm down",
    ),
    "right_shoulder_angle": (
        "angle", ("right_hip", "right_shoulder", "right_elbow"),
        "Right arm-to-trunk angle (abduction in frontal view, flexion in side view), 0 = arm down",
    ),
    "left_hip_angle": ("angle", ("left_shoulder", "left_hip", "left_knee"), "Left trunk-to-thigh angle, 180 = straight"),
    "right_hip_angle": ("angle", ("right_shoulder", "right_hip", "right_knee"), "Right trunk-to-thigh angle, 180 = straight"),
    "left_knee_angle": ("angle", ("left_hip", "left_knee", "left_ankle"), "Left knee angle, 180 = straight"),
    "right_knee_angle": ("angle", ("right_hip", "right_knee", "right_ankle"), "Right knee angle, 180 = straight"),
    "trunk_lean": (
        "vertical_tilt", ("left_shoulder", "right_shoulder", "left_hip", "right_hip"),
        "Trunk tilt from vertical, 0 = upright (compensation indicator)",
    ),
    "shoulder_level": (
        "horizontal_tilt", ("left_shoulder", "right_shoulder"),
        "Shoulder line tilt from horizontal, 0 = level (hitching / compensation indicator)",
    ),
}

FEATURE_NAMES = tuple(FEATURE_DEFS)
# Features that describe compensation rather than the primary movement.
COMPENSATION_FEATURES = {"trunk_lean", "shoulder_level"}

Point = tuple[float, float]


def feature_joints(name: str) -> tuple[str, ...]:
    return FEATURE_DEFS[name][1]


def angle_at(a: Point, b: Point, c: Point) -> float | None:
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def vertical_tilt(ls: Point, rs: Point, lh: Point, rh: Point) -> float | None:
    sx, sy = (ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2
    hx, hy = (lh[0] + rh[0]) / 2, (lh[1] + rh[1]) / 2
    dx, dy = sx - hx, sy - hy
    if math.hypot(dx, dy) < 1e-6:
        return None
    return math.degrees(math.atan2(abs(dx), -dy))


def horizontal_tilt(a: Point, b: Point) -> float | None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    if math.hypot(dx, dy) < 1e-6:
        return None
    return math.degrees(math.atan2(abs(dy), abs(dx)))


def compute_feature(
    name: str, joints: Mapping[str, tuple[float, float, float]], min_score: float
) -> tuple[float | None, float]:
    """Return (value, confidence). value is None when any required joint is missing or below min_score.

    joints maps canonical joint name -> (x, y, score).
    """
    kind, names, _ = FEATURE_DEFS[name]
    pts: list[Point] = []
    conf = 1.0
    for j in names:
        p = joints.get(j)
        if p is None:
            return None, 0.0
        conf = min(conf, float(p[2]))
        pts.append((float(p[0]), float(p[1])))
    if conf < min_score:
        return None, conf
    if kind == "angle":
        return angle_at(*pts), conf
    if kind == "vertical_tilt":
        return vertical_tilt(*pts), conf
    if kind == "horizontal_tilt":
        return horizontal_tilt(*pts), conf
    raise ValueError(f"unknown feature kind {kind}")
