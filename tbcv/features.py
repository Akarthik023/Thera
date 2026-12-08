"""Turn one tracked person's keypoints into clean per-frame movement features.

Steps: align to the sampled timeline -> fill short gaps -> temporal smoothing (Savitzky-Golay) ->
features from tbcv.geometry.FEATURE_DEFS (same formulas as the live engine) -> masks for low confidence
and for frames where another person overlaps the selected one (parent assisting / occlusion).
"""

from dataclasses import dataclass

import numpy as np
from scipy.signal import savgol_filter

from tbcv.geometry import CANONICAL_JOINTS, FEATURE_DEFS, JOINT_INDEX

J = len(CANONICAL_JOINTS)


@dataclass
class TrackSeries:
    t: np.ndarray  # (T,) seconds, the full sampled timeline
    kps: np.ndarray  # (T, J, 2), NaN where the person was not detected
    scores: np.ndarray  # (T, J), 0 where not detected
    bbox: np.ndarray  # (T, 4), NaN where not detected
    present: np.ndarray  # (T,) bool


def series_from_artifact(artifact: dict, track_id: int) -> TrackSeries:
    t = np.asarray(artifact["frames_t"], dtype=np.float64)
    T = len(t)
    kps = np.full((T, J, 2), np.nan, dtype=np.float64)
    sc = np.zeros((T, J), dtype=np.float64)
    bbox = np.full((T, 4), np.nan, dtype=np.float64)
    tr = artifact["tracks"][str(track_id)]
    idx = np.asarray(tr["t_idx"], dtype=int)
    if len(idx):
        kps[idx] = np.asarray(tr["kps"], dtype=np.float64)
        sc[idx] = np.asarray(tr["kp_scores"], dtype=np.float64)
        bbox[idx] = np.asarray(tr["bbox"], dtype=np.float64)
    present = np.zeros(T, dtype=bool)
    present[idx] = True
    return TrackSeries(t=t, kps=kps, scores=sc, bbox=bbox, present=present)


def fill_gaps(s: TrackSeries, min_score: float, max_gap_s: float = 0.35) -> TrackSeries:
    """Linearly interpolate each joint across short low-confidence gaps; longer gaps stay invalid."""
    kps, sc = s.kps.copy(), s.scores.copy()
    dt = float(np.median(np.diff(s.t))) if len(s.t) > 1 else 1 / 15
    max_gap = max(1, int(round(max_gap_s / dt)))
    for j in range(J):
        good = sc[:, j] >= min_score
        if good.sum() < 2:
            continue
        gi = np.flatnonzero(good)
        for a, b in zip(gi[:-1], gi[1:], strict=True):
            gap = b - a - 1
            if 0 < gap <= max_gap:
                w = np.linspace(0, 1, gap + 2)[1:-1][:, None]
                kps[a + 1:b, j] = (1 - w) * kps[a, j] + w * kps[b, j]
                sc[a + 1:b, j] = min_score  # marked as interpolated: valid but at the threshold
    return TrackSeries(t=s.t, kps=kps, scores=sc, bbox=s.bbox, present=s.present)


def smooth(s: TrackSeries, min_score: float, window_s: float = 0.4) -> TrackSeries:
    """Savitzky-Golay smoothing per joint over runs of valid frames (reduces jitter, keeps peaks)."""
    kps = s.kps.copy()
    dt = float(np.median(np.diff(s.t))) if len(s.t) > 1 else 1 / 15
    win = max(5, int(round(window_s / dt)) | 1)
    for j in range(J):
        good = s.scores[:, j] >= min_score
        for start, end in _runs(good):
            if end - start >= win:
                for c in range(2):
                    kps[start:end, j, c] = savgol_filter(kps[start:end, j, c], win, 2)
    return TrackSeries(t=s.t, kps=kps, scores=s.scores, bbox=s.bbox, present=s.present)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return runs


def compute_features(s: TrackSeries, min_score: float) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return (values, confidence) per feature. Values are NaN where any required joint is below min_score."""
    values: dict[str, np.ndarray] = {}
    confs: dict[str, np.ndarray] = {}
    for name, (kind, joints, _) in FEATURE_DEFS.items():
        ji = [JOINT_INDEX[j] for j in joints]
        p = s.kps[:, ji, :]
        conf = s.scores[:, ji].min(axis=1)
        if kind == "angle":
            v1, v2 = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1]
            n = np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1)
            cos = np.einsum("ij,ij->i", v1, v2) / np.where(n < 1e-6, np.nan, n)
            val = np.degrees(np.arccos(np.clip(cos, -1, 1)))
        elif kind == "vertical_tilt":
            mid_s = (p[:, 0] + p[:, 1]) / 2
            mid_h = (p[:, 2] + p[:, 3]) / 2
            d = mid_s - mid_h
            val = np.degrees(np.arctan2(np.abs(d[:, 0]), -d[:, 1]))
        elif kind == "horizontal_tilt":
            d = p[:, 1] - p[:, 0]
            val = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
        else:  # pragma: no cover
            raise ValueError(kind)
        val = np.where(conf >= min_score, val, np.nan)
        values[name] = val
        confs[name] = conf
    return values, confs


def overlap_fraction(child_bbox: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """Per frame: largest fraction of the selected person's box covered by any other person's box."""
    T = len(child_bbox)
    frac = np.zeros(T)
    area = (child_bbox[:, 2] - child_bbox[:, 0]) * (child_bbox[:, 3] - child_bbox[:, 1])
    for ob in others:
        x1 = np.maximum(child_bbox[:, 0], ob[:, 0])
        y1 = np.maximum(child_bbox[:, 1], ob[:, 1])
        x2 = np.minimum(child_bbox[:, 2], ob[:, 2])
        y2 = np.minimum(child_bbox[:, 3], ob[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        f = np.nan_to_num(inter / np.where(area > 0, area, np.nan), nan=0.0)
        frac = np.maximum(frac, f)
    return frac


def normalized_pose(kps: np.ndarray) -> np.ndarray | None:
    """Hip-centred, torso-length-scaled keypoints for one frame (J, 2); None if the torso is not measurable."""
    ls, rs = kps[JOINT_INDEX["left_shoulder"]], kps[JOINT_INDEX["right_shoulder"]]
    lh, rh = kps[JOINT_INDEX["left_hip"]], kps[JOINT_INDEX["right_hip"]]
    hip = (lh + rh) / 2
    torso = np.linalg.norm((ls + rs) / 2 - hip)
    if not np.isfinite(torso) or torso < 1e-3:
        return None
    return (kps - hip) / torso


def estimate_camera_view(s: TrackSeries, min_score: float) -> str:
    """Guess frontal vs side view from shoulder width relative to torso length. The therapist confirms it."""
    ls, rs = JOINT_INDEX["left_shoulder"], JOINT_INDEX["right_shoulder"]
    lh, rh = JOINT_INDEX["left_hip"], JOINT_INDEX["right_hip"]
    ok = (s.scores[:, [ls, rs, lh, rh]] >= min_score).all(axis=1)
    if ok.sum() < 5:
        return "frontal"
    k = s.kps[ok]
    width = np.linalg.norm(k[:, ls] - k[:, rs], axis=1)
    torso = np.linalg.norm((k[:, ls] + k[:, rs]) / 2 - (k[:, lh] + k[:, rh]) / 2, axis=1)
    ratio = float(np.median(width / np.maximum(torso, 1e-6)))
    if ratio >= 0.45:
        return "frontal"
    left_vis = float(s.scores[ok][:, [ls, lh]].mean())
    right_vis = float(s.scores[ok][:, [rs, rh]].mean())
    return "left_side" if left_vis >= right_vis else "right_side"
