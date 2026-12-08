"""Pose estimation backends. Every backend returns people in the canonical 13-joint layout.

* rtmo     - RTMO one-stage multi-person model (rtmlib, ONNX). Default for therapist videos.
* rtmpose  - YOLOX person detector + RTMPose top-down (rtmlib, ONNX).
* realtime - RTMO finds people now and then, RTMPose follows them on crops every frame (tbcv/realtime.py).
             Default for live sessions: about 4x faster than rtmo on every frame and at least as accurate.
* mediapipe- MediaPipe Pose Landmarker (Tasks API). The same family as the on-device model; used for the
             model-consistency check on the selected person's crop.
rtmlib downloads its ONNX weights on first use. MediaPipe needs a local .task model file.
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from tbcv.geometry import CANONICAL_JOINTS, COCO17_INDEX, MEDIAPIPE33_INDEX

J = len(CANONICAL_JOINTS)


@dataclass
class PersonPose:
    bbox: np.ndarray  # (4,) x1, y1, x2, y2 in pixels
    score: float  # mean keypoint score
    kps: np.ndarray  # (J, 2) pixels
    kp_scores: np.ndarray  # (J,)


class PoseBackend(Protocol):
    name: str

    def __call__(self, frame_bgr: np.ndarray) -> list[PersonPose]: ...


def _to_canonical(kps: np.ndarray, scores: np.ndarray, layout: dict[str, int], min_score: float) -> list[PersonPose]:
    out: list[PersonPose] = []
    if kps is None or len(kps) == 0:
        return out
    kps = np.asarray(kps, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if kps.ndim == 2:
        kps, scores = kps[None], scores[None]
    idx = [layout[j] for j in CANONICAL_JOINTS]
    for p in range(kps.shape[0]):
        ck = kps[p, idx, :2]
        cs = scores[p, idx]
        vis = cs >= min_score
        if vis.sum() < 4:
            continue
        pts = ck[vis]
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        pad_x, pad_y = 0.1 * (x2 - x1 + 1), 0.1 * (y2 - y1 + 1)
        bbox = np.array([x1 - pad_x, y1 - pad_y, x2 + pad_x, y2 + pad_y], dtype=np.float32)
        out.append(PersonPose(bbox=bbox, score=float(cs.mean()), kps=ck, kp_scores=cs))
    return out


class RtmlibPose:
    def __init__(self, kind: str = "rtmo", mode: str = "balanced", device: str = "cpu", min_score: float = 0.3):
        from rtmlib import Body

        from tbcv.realtime import pick_device

        device = pick_device(device)
        self.kind = kind
        self.name = f"rtmlib-{kind}-{mode}" + ("-cuda" if device.startswith("cuda") else "")
        self.min_score = min_score
        self.model = Body(pose="rtmo" if kind == "rtmo" else None, mode=mode, to_openpose=False,
                          backend="onnxruntime", device=device)

    def __call__(self, frame_bgr: np.ndarray) -> list[PersonPose]:
        kps, scores = self.model(frame_bgr)
        return _to_canonical(kps, scores, COCO17_INDEX, self.min_score)


class MediaPipePose:
    def __init__(self, model_path: str, num_poses: int = 2, min_score: float = 0.3):
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        if not model_path:
            raise ValueError("TB_MEDIAPIPE_MODEL_PATH must point to pose_landmarker_full.task (or _lite / _heavy)")
        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=num_poses,
        )
        self.model = vision.PoseLandmarker.create_from_options(opts)
        self.name = f"mediapipe-{model_path.rsplit('/', 1)[-1].rsplit(chr(92), 1)[-1]}"
        self.min_score = min_score

    def __call__(self, frame_bgr: np.ndarray) -> list[PersonPose]:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self.model.detect(image)
        if not res.pose_landmarks:
            return []
        kps = np.array([[[lm.x * w, lm.y * h] for lm in pose] for pose in res.pose_landmarks], dtype=np.float32)
        sc = np.array([[lm.visibility if lm.visibility is not None else 0.0 for lm in pose]
                       for pose in res.pose_landmarks], dtype=np.float32)
        return _to_canonical(kps, sc, MEDIAPIPE33_INDEX, self.min_score)

    def on_crop(self, frame_bgr: np.ndarray, bbox: np.ndarray, margin: float = 0.25) -> PersonPose | None:
        """Run on one person's crop (single-person model) and map keypoints back to frame pixels."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = bbox
        mx, my = margin * (x2 - x1), margin * (y2 - y1)
        cx1, cy1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
        cx2, cy2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
        if cx2 - cx1 < 32 or cy2 - cy1 < 32:
            return None
        people = self(frame_bgr[cy1:cy2, cx1:cx2])
        if not people:
            return None
        p = max(people, key=lambda q: q.score)
        offset = np.array([cx1, cy1], dtype=np.float32)
        return PersonPose(bbox=p.bbox + np.r_[offset, offset], score=p.score, kps=p.kps + offset,
                          kp_scores=p.kp_scores)


def make_backend(name: str, *, mode: str, device: str, min_score: float, mediapipe_model_path: str | None,
                 smooth: bool = False) -> PoseBackend:
    if name == "realtime":
        from tbcv.realtime import RealtimePose, pick_device

        device = pick_device(device)
        # RTMPose-m on a GPU (about 46 frames/s); RTMPose-s on a CPU, where -m drops below 12 frames/s.
        # See docs/pose_benchmark.md. TB_POSE_MODE=performance keeps -m on a CPU, lightweight forces -s.
        small = mode == "lightweight" or (device == "cpu" and mode != "performance")
        return RealtimePose("rtmpose-s" if small else "rtmpose-m", "rtmo-s", device,
                            min_score=min_score, smooth=smooth)
    if name in ("rtmo", "rtmpose"):
        return RtmlibPose(kind=name, mode=mode, device=device, min_score=min_score)
    if name == "mediapipe":
        return MediaPipePose(mediapipe_model_path or "", num_poses=2, min_score=min_score)
    raise ValueError(f"unknown pose backend '{name}'")
