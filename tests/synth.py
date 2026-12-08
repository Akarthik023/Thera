"""Synthetic people for tests: a child doing arm raises and an adult standing next to them."""

import math
from dataclasses import dataclass

import numpy as np

from tbcv.geometry import CANONICAL_JOINTS
from tbcv.pose import PersonPose


@dataclass
class ArmRaise:
    rest: float = 15.0
    peak: float = 90.0
    lead_in: float = 2.0
    up: float = 1.2
    hold: float = 1.5
    down: float = 1.2
    pause: float = 0.6
    reps: int = 5

    @property
    def period(self) -> float:
        return self.up + self.hold + self.down + self.pause

    @property
    def duration(self) -> float:
        return self.lead_in + self.reps * self.period + 2.0

    def angle(self, t: float) -> float:
        t -= self.lead_in
        if t < 0 or t >= self.reps * self.period:
            return self.rest
        p = t % self.period
        if p < self.up:
            return self.rest + (self.peak - self.rest) * p / self.up
        p -= self.up
        if p < self.hold:
            return self.peak
        p -= self.hold
        if p < self.down:
            return self.peak - (self.peak - self.rest) * p / self.down
        return self.rest


def body(cx: float, top: float, scale: float, left_arm_deg: float, right_arm_deg: float = 10.0,
         trunk_lean_deg: float = 0.0) -> dict[str, tuple[float, float]]:
    """Frontal view, person facing the camera: the person's left side is on the image's right."""
    torso, shoulder_w, hip_w, arm, leg = 1.0 * scale, 0.8 * scale, 0.5 * scale, 0.75 * scale, 1.0 * scale
    lean = math.radians(trunk_lean_deg)
    hip_c = (cx, top + 0.35 * scale + torso)
    sh_c = (hip_c[0] + torso * math.sin(lean), hip_c[1] - torso * math.cos(lean))
    p: dict[str, tuple[float, float]] = {
        "nose": (sh_c[0], sh_c[1] - 0.3 * scale),
        "left_shoulder": (sh_c[0] + shoulder_w / 2, sh_c[1]),
        "right_shoulder": (sh_c[0] - shoulder_w / 2, sh_c[1]),
        "left_hip": (hip_c[0] + hip_w / 2, hip_c[1]),
        "right_hip": (hip_c[0] - hip_w / 2, hip_c[1]),
    }
    for side, deg, sign in (("left", left_arm_deg, 1), ("right", right_arm_deg, -1)):
        sh = p[f"{side}_shoulder"]
        hip = p[f"{side}_hip"]
        down = np.array(hip) - np.array(sh)
        down /= np.linalg.norm(down)
        a = math.radians(deg) * sign
        # rotate the shoulder->hip direction away from the body by the arm angle
        d = np.array([down[0] * math.cos(a) - down[1] * math.sin(a), down[0] * math.sin(a) + down[1] * math.cos(a)])
        if sign == 1 and d[0] < 0 or sign == -1 and d[0] > 0:
            a = -a
            d = np.array([down[0] * math.cos(a) - down[1] * math.sin(a),
                          down[0] * math.sin(a) + down[1] * math.cos(a)])
        elbow = np.array(sh) + d * arm / 2
        wrist = np.array(sh) + d * arm
        p[f"{side}_elbow"] = (float(elbow[0]), float(elbow[1]))
        p[f"{side}_wrist"] = (float(wrist[0]), float(wrist[1]))
        hip_pt = p[f"{side}_hip"]
        p[f"{side}_knee"] = (hip_pt[0], hip_pt[1] + leg / 2)
        p[f"{side}_ankle"] = (hip_pt[0], hip_pt[1] + leg)
    return p


def to_joints(points: dict[str, tuple[float, float]], score: float = 0.9) -> dict[str, tuple[float, float, float]]:
    return {k: (x, y, score) for k, (x, y) in points.items()}


def to_person(points: dict[str, tuple[float, float]], score: float = 0.9) -> PersonPose:
    kps = np.array([points[j] for j in CANONICAL_JOINTS], dtype=np.float32)
    sc = np.full(len(CANONICAL_JOINTS), score, dtype=np.float32)
    x1, y1 = kps.min(axis=0)
    x2, y2 = kps.max(axis=0)
    pad = 0.1 * max(x2 - x1, y2 - y1)
    return PersonPose(bbox=np.array([x1 - pad, y1 - pad, x2 + pad, y2 + pad], dtype=np.float32), score=score,
                      kps=kps, kp_scores=sc)


class FakePoseBackend:
    """Stands in for RTMO: returns the child (arm raises) and an adult standing still, by frame order."""

    name = "fake-synthetic"

    def __init__(self, motion: ArmRaise, fps: float):
        self.motion, self.fps, self.i = motion, fps, 0

    def __call__(self, frame) -> list[PersonPose]:
        t = self.i / self.fps
        self.i += 1
        child = body(cx=200, top=60, scale=110, left_arm_deg=self.motion.angle(t))
        adult = body(cx=500, top=20, scale=160, left_arm_deg=10)
        return [to_person(child), to_person(adult)]


def write_video(path, seconds: float, fps: int = 30, size=(640, 480)) -> None:
    import cv2

    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    rng = np.random.default_rng(0)
    for i in range(int(seconds * fps)):
        frame = np.full((size[1], size[0], 3), 90, dtype=np.uint8)
        frame[:, :, 1] = 90 + (i % 30)
        frame += rng.integers(0, 6, frame.shape, dtype=np.uint8)
        w.write(frame)
    w.release()


def template(primary: dict, rep_target: int = 3, comp_max: float | None = None, **extra) -> dict:
    rules = [primary]
    cues = [
        {"key": "praise", "trigger": "praise", "text": {"en": "Well done!"}},
        {"key": "not_reached", "trigger": "correction_not_reached", "rule_id": primary["id"],
         "text": {"en": "A little further."}},
        {"key": "hold_longer", "trigger": "correction_hold_longer", "rule_id": primary["id"],
         "text": {"en": "Hold a little longer."}},
        {"key": "below", "trigger": "correction_below_target", "rule_id": primary["id"], "text": {"en": "Further."}},
        {"key": "above", "trigger": "correction_above_target", "rule_id": primary["id"], "text": {"en": "Less."}},
        {"key": "setup", "trigger": "setup_visibility", "text": {"en": "Show the whole body."}},
        {"key": "complete", "trigger": "exercise_complete", "text": {"en": "All done!"}},
        {"key": "set_done", "trigger": "set_done", "text": {"en": "Rest now."}},
    ]
    if comp_max is not None:
        rules.append({"id": "trunk", "type": "compensation_limit", "feature": "trunk_lean", "max_value": comp_max})
        cues.append({"key": "upright", "trigger": "correction_compensation", "rule_id": "trunk",
                     "text": {"en": "Keep upright."}})
    t = {
        "name": {"en": "Left arm raise"},
        "instructions": {"en": "Raise the left arm."},
        "required_joints": ["left_shoulder", "right_shoulder", "left_elbow", "left_wrist", "left_hip", "right_hip"],
        "rules": rules,
        "rep_target": rep_target,
        "cues": cues,
        "safety": {"stop_instruction": {"en": "Stop now."}, "pause_instruction": {"en": "Rest a moment."}},
    }
    t.update(extra)
    return t


ARM_RULE = {"id": "main", "type": "rep_rom", "feature": "left_shoulder_angle", "target": 90.0, "tolerance": 15.0,
            "rest_value": 15.0, "rest_tolerance": 15.0, "hold_seconds": 1.0}
