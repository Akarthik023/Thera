"""Multi-person tracking with ByteTrack-style association.

Simplified ByteTrack: detections are split into high- and low-confidence sets; tracks are matched to high
detections first, then the remaining tracks to low detections (which keeps tracks alive through partial
occlusion, e.g. a parent's arm in front of the child). Motion prediction is constant-velocity on the box
instead of a Kalman filter. Good enough for the POC's mostly static therapist videos; swap in the reference
ByteTrack implementation if identity switches show up in evaluation.

Matching uses each person's body *core* box (head, shoulders, hips, legs), not the full box: arms swing
during exercises (arm raises, jumping jacks) and stretch the full box so much between frames that IoU
matching would hand out a new ID.

Tracking keeps IDs stable; it does NOT decide who the child is. The therapist confirms that.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from tbcv.geometry import JOINT_INDEX
from tbcv.pose import PersonPose

_CORE = [JOINT_INDEX[j] for j in ("nose", "left_shoulder", "right_shoulder", "left_hip", "right_hip",
                                  "left_knee", "right_knee", "left_ankle", "right_ankle")]


def core_box(p: PersonPose, min_score: float = 0.3) -> np.ndarray:
    """Box around the joints that do not swing with the arms; falls back to the full box."""
    idx = [i for i in _CORE if p.kp_scores[i] >= min_score and np.isfinite(p.kps[i]).all()]
    if len(idx) < 3:
        return p.bbox.astype(np.float32)
    pts = p.kps[idx]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    pad = 0.15 * max(x2 - x1, y2 - y1, 1.0)
    return np.array([x1 - pad, y1 - pad, x2 + pad, y2 + pad], dtype=np.float32)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)


@dataclass
class _Track:
    track_id: int
    bbox: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    hits: int = 1
    misses: int = 0

    def predicted(self) -> np.ndarray:
        return self.bbox + self.velocity

    def update(self, bbox: np.ndarray) -> None:
        self.velocity = 0.6 * self.velocity + 0.4 * (bbox - self.bbox)
        self.bbox = bbox
        self.hits += 1
        self.misses = 0


class ByteTrackLite:
    def __init__(self, high: float = 0.5, low: float = 0.2, match_iou: float = 0.3, max_misses: int = 20):
        self.high, self.low, self.match_iou, self.max_misses = high, low, match_iou, max_misses
        self.tracks: list[_Track] = []
        self._next_id = 1

    def _match(self, tracks: list[_Track], dets: list[PersonPose]) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        ious = iou_matrix(np.stack([t.predicted() for t in tracks]), np.stack([core_box(d) for d in dets]))
        rows, cols = linear_sum_assignment(-ious)
        pairs, used_t, used_d = [], set(), set()
        for r, c in zip(rows, cols, strict=True):
            if ious[r, c] >= self.match_iou:
                pairs.append((r, c))
                used_t.add(r)
                used_d.add(c)
        return pairs, [i for i in range(len(tracks)) if i not in used_t], [j for j in range(len(dets)) if j not in used_d]

    def update(self, dets: list[PersonPose]) -> list[tuple[int, PersonPose]]:
        high = [d for d in dets if d.score >= self.high]
        low = [d for d in dets if self.low <= d.score < self.high]
        out: list[tuple[int, PersonPose]] = []

        pairs, rest_t, rest_high = self._match(self.tracks, high)
        for ti, di in pairs:
            self.tracks[ti].update(core_box(high[di]))
            out.append((self.tracks[ti].track_id, high[di]))
        remaining = [self.tracks[i] for i in rest_t]
        pairs2, rest_t2, _ = self._match(remaining, low)
        for ti, di in pairs2:
            remaining[ti].update(core_box(low[di]))
            out.append((remaining[ti].track_id, low[di]))
        for i in rest_t2:
            remaining[i].misses += 1
        for di in rest_high:
            t = _Track(track_id=self._next_id, bbox=core_box(high[di]))
            self._next_id += 1
            self.tracks.append(t)
            out.append((t.track_id, high[di]))
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return out
