"""Real-time pose: find people occasionally, follow them every frame.

Running a multi-person model (RTMO) on every frame is the slow part of the pipeline. A live session only has
to follow one to three people who are already known, so this engine works like the trackers in phone pose
SDKs:

* **Find** people with RTMO (one-stage, no separate person detector) when nobody is tracked, and otherwise
  every ``det_every`` frames in a background thread, so the frame loop does not wait for it.
* **Follow** every tracked person with RTMPose on a crop around where they were in the last frame (with
  constant-velocity prediction). All crops of a frame go through the model as one batch.
* A person is dropped after a few frames without a confident torso, and two tracks that slide onto the same
  person are merged.
* Optional One Euro filtering of the keypoints (per person, per joint) for the live view: it removes jitter
  when the person is still and adds almost no lag when they move fast.

Output is the same ``list[PersonPose]`` as every other backend, so it drops into the parent session and the
therapist pipeline unchanged. Runs on CUDA when ONNX Runtime has it, otherwise on CPU.
"""

from __future__ import annotations

import math
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from tbcv.geometry import CANONICAL_JOINTS, COCO17_INDEX, JOINT_INDEX
from tbcv.pose import PersonPose, _to_canonical

_CHECKPOINTS = "https://download.openmmlab.com/mmpose/v1/projects"
MODELS = {
    "rtmo-s": (f"{_CHECKPOINTS}/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip", (640, 640)),
    "rtmo-m": (f"{_CHECKPOINTS}/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip", (640, 640)),
    "rtmpose-s": (f"{_CHECKPOINTS}/rtmposev1/onnx_sdk/"
                  "rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip", (192, 256)),
    "rtmpose-m": (f"{_CHECKPOINTS}/rtmposev1/onnx_sdk/"
                  "rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip", (192, 256)),
}
_COCO_IDX = [COCO17_INDEX[j] for j in CANONICAL_JOINTS]
_TORSO = [JOINT_INDEX[j] for j in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]


def pick_device(device: str = "auto") -> str:
    """'cuda' if ONNX Runtime can use the GPU here, else 'cpu'."""
    if device != "auto":
        if device.startswith("cuda"):
            _load_cuda_libs()
        return device
    try:
        import onnxruntime as ort
    except ImportError:
        return "cpu"
    ort.set_default_logger_severity(3)  # its CUDA graph notes are not errors
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return "cpu"
    return "cuda" if _load_cuda_libs() else "cpu"


_cuda_ok: bool | None = None


def _load_cuda_libs() -> bool:
    """ONNX Runtime's CUDA provider needs the CUDA/cuDNN DLLs loaded. PyTorch ships matching ones; importing it
    loads them into the process. Without PyTorch, onnxruntime.preload_dlls() looks for the nvidia-* wheels."""
    global _cuda_ok
    if _cuda_ok is not None:
        return _cuda_ok
    try:
        import torch  # noqa: F401

        _cuda_ok = bool(torch.cuda.is_available())
    except ImportError:
        try:
            import onnxruntime as ort

            ort.preload_dlls()
            _cuda_ok = True
        except Exception:  # noqa: BLE001
            _cuda_ok = False
    return _cuda_ok


def _model_path(name: str) -> str:
    from rtmlib.tools.file import download_checkpoint

    return download_checkpoint(MODELS[name][0])


class OneEuro:
    """One Euro filter (Casiez et al. 2012) on an array of values, in normalised units (person heights)."""

    def __init__(self, min_cutoff: float = 5.0, beta: float = 20.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x: np.ndarray | None = None
        self.dx: np.ndarray | None = None
        self.t: float | None = None

    @staticmethod
    def _alpha(cutoff: np.ndarray | float, dt: float) -> np.ndarray | float:
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: np.ndarray, t: float) -> np.ndarray:
        if self.x is None or self.t is None or t <= self.t:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = t - self.t
        dx = (x - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * np.abs(self.dx)
        a = self._alpha(cutoff, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


@dataclass
class _Person:
    pid: int
    kps: np.ndarray  # (J, 2) canonical, pixels
    scores: np.ndarray  # (J,)
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    misses: int = 0
    age: int = 0
    filt: OneEuro | None = None
    unit: float = 0.0


def _box_from_kps(kps: np.ndarray, scores: np.ndarray, min_score: float) -> np.ndarray | None:
    vis = scores >= min_score
    if vis.sum() < 3:
        return None
    pts = kps[vis]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    h = max(y2 - y1, x2 - x1, 1.0)
    # keypoints stop at the nose and ankles: leave room for the top of the head and the feet
    return np.array([x1 - 0.05 * h, y1 - 0.18 * h, x2 + 0.05 * h, y2 + 0.06 * h], dtype=np.float32)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class RealtimePose:
    """Detect-then-track pose backend. See the module docstring."""

    takes_time = True  # __call__(frame, t_s): the smoothing filter uses real time stamps

    def __init__(self, pose: str = "rtmpose-m", det: str = "rtmo-s", device: str = "auto", *,
                 det_every: int = 15, max_people: int = 3, min_score: float = 0.3, smooth: bool = False,
                 async_det: bool = True, fps_hint: float = 30.0):
        from rtmlib import RTMO, RTMPose

        self.device = pick_device(device)
        self.pose_model = RTMPose(_model_path(pose), MODELS[pose][1], backend="onnxruntime", device=self.device)
        self.det_model = RTMO(_model_path(det), MODELS[det][1], backend="onnxruntime", device=self.device)
        self.name = f"realtime-{pose}+{det}-{self.device}" + ("-smooth" if smooth else "")
        self.det_every, self.max_people, self.min_score = det_every, max_people, min_score
        self.smooth, self.fps_hint = smooth, fps_hint
        self.people: list[_Person] = []
        self._next_id = 1
        self._frame = 0
        self._since_det = 0
        self._pool = ThreadPoolExecutor(max_workers=1) if async_det else None
        self._pending: Future | None = None
        self.stats = {"frames": 0, "detections": 0, "sync_detections": 0}

    # ---------------------------------------------------------------------------------------------- detection
    def _detect(self, frame: np.ndarray) -> list[PersonPose]:
        kps, scores = self.det_model(frame)
        return _to_canonical(kps, scores, COCO17_INDEX, self.min_score)

    def _add_detections(self, dets: list[PersonPose]) -> None:
        boxes = [b for b in (_box_from_kps(p.kps, p.scores, self.min_score) for p in self.people)
                 if b is not None]
        for d in sorted(dets, key=lambda p: -(p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1])):
            if len(self.people) >= self.max_people or d.kp_scores[_TORSO].mean() < self.min_score:
                continue
            db = _box_from_kps(d.kps, d.kp_scores, self.min_score)
            if db is None or any(_iou(db, b) > 0.3 for b in boxes):
                continue  # already followed (top-down keypoints are better than the detector's)
            self.people.append(_Person(self._next_id, d.kps.copy(), d.kp_scores.copy()))
            self._next_id += 1
            boxes.append(db)

    def _schedule_detection(self, frame: np.ndarray) -> None:
        if not self.people:  # nobody to follow: find people now
            self._pending = None
            self._add_detections(self._detect(frame))
            self._since_det = 0
            self.stats["detections"] += 1
            self.stats["sync_detections"] += 1
            return
        if self._pending is not None and self._pending.done():
            self._add_detections(self._pending.result())
            self._pending = None
            self.stats["detections"] += 1
        if self._since_det >= self.det_every and self._pending is None:
            self._since_det = 0
            if self._pool is None:
                self._add_detections(self._detect(frame))
                self.stats["detections"] += 1
            else:
                self._pending = self._pool.submit(self._detect, frame.copy())

    # ---------------------------------------------------------------------------------------------- tracking
    def _follow(self, frame: np.ndarray) -> None:
        from rtmlib.tools.pose_estimation.post_processings import get_simcc_maximum
        from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, top_down_affine

        if not self.people:
            return
        m = self.pose_model
        batch, metas = [], []
        for p in self.people:
            box = _box_from_kps(p.kps, p.scores, self.min_score)
            if box is None:
                box = np.array([p.kps[:, 0].min(), p.kps[:, 1].min(), p.kps[:, 0].max(), p.kps[:, 1].max()])
            box = box + np.r_[p.velocity, p.velocity]  # constant-velocity prediction
            center, scale = bbox_xyxy2cs(box, padding=1.25)
            img, scale = top_down_affine(m.model_input_size, scale, center, frame)
            img = (img - np.asarray(m.mean)) / np.asarray(m.std)
            batch.append(img.transpose(2, 0, 1))
            metas.append((center, scale))
        inp = np.ascontiguousarray(np.stack(batch), dtype=np.float32)
        simcc_x, simcc_y = m.session.run(None, {m.session.get_inputs()[0].name: inp})
        locs, vals = get_simcc_maximum(simcc_x, simcc_y)
        w, h = m.model_input_size
        keep = []
        for i, p in enumerate(self.people):
            center, scale = metas[i]
            k = locs[i] / 2.0  # simcc split ratio
            k = k / np.array([w, h]) * scale + center - scale / 2
            ck, cs = k[_COCO_IDX].astype(np.float32), vals[i][_COCO_IDX].astype(np.float32)
            if cs[_TORSO].mean() < self.min_score or (cs >= self.min_score).sum() < 5:
                p.misses += 1
                if p.misses <= 2:
                    keep.append(p)  # keep looking at the predicted spot for a couple of frames
                continue
            old_c = p.kps[_TORSO].mean(axis=0)
            new_c = ck[_TORSO].mean(axis=0)
            p.velocity = (0.5 * p.velocity + 0.5 * (new_c - old_c)).astype(np.float32) if p.age else p.velocity
            p.kps, p.scores, p.misses, p.age = ck, cs, 0, p.age + 1
            keep.append(p)
        # two tracks that slid onto the same person: keep the older one
        keep.sort(key=lambda q: q.pid)
        out: list[_Person] = []
        for p in keep:
            bp = _box_from_kps(p.kps, p.scores, self.min_score)
            if bp is not None and any(
                    (bq := _box_from_kps(q.kps, q.scores, self.min_score)) is not None and _iou(bp, bq) > 0.55
                    for q in out):
                continue
            out.append(p)
        self.people = out

    # ---------------------------------------------------------------------------------------------- output
    def __call__(self, frame_bgr: np.ndarray, t_s: float | None = None) -> list[PersonPose]:
        self._frame += 1
        self._since_det += 1
        self.stats["frames"] += 1
        self._schedule_detection(frame_bgr)
        self._follow(frame_bgr)  # also refines people the detector just found
        if not self.people:
            self._since_det = self.det_every  # look again next frame
        t = t_s if t_s is not None else self._frame / self.fps_hint
        res = []
        for p in self.people:
            if p.misses:
                continue
            kps = p.kps
            if self.smooth:
                box = _box_from_kps(p.kps, p.scores, self.min_score)
                if box is not None:  # person height in pixels, slowly updated: the filter works in heights
                    hgt = float(max(box[3] - box[1], 1.0))
                    p.unit = hgt if p.unit <= 0 else 0.95 * p.unit + 0.05 * hgt
                unit = p.unit if p.unit > 0 else 1.0
                if p.filt is None:
                    p.filt = OneEuro()
                kps = (p.filt(p.kps / unit, t) * unit).astype(np.float32)
            people = _to_canonical(kps, p.scores, {j: i for i, j in enumerate(CANONICAL_JOINTS)}, self.min_score)
            if people:
                res.append(people[0])
        return res

    def reset(self) -> None:
        self.people, self._pending, self._since_det = [], None, 0

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
