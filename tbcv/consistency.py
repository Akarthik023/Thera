"""Server model vs on-device model agreement on the same person (architecture review, point 4).

Runs MediaPipe (the on-device model family) on crops of the therapist-selected person and compares each
feature with the server model's values on the same frames. Large differences mean a rule calibrated on the
server measurement may not behave the same on the phone.
"""

from pathlib import Path
from typing import Any

import numpy as np

from tbcv.geometry import CANONICAL_JOINTS, FEATURE_DEFS, compute_feature
from tbcv.features import TrackSeries
from tbcv.video import read_frame_at


def compare_on_track(video: Path, series: TrackSeries, server_values: dict[str, np.ndarray], mp_backend: Any,
                     min_score: float, max_samples: int = 120) -> dict[str, Any]:
    idx = np.flatnonzero(series.present)
    if len(idx) == 0:
        return {"error": "selected person has no frames"}
    idx = idx[np.linspace(0, len(idx) - 1, min(max_samples, len(idx))).astype(int)]
    diffs: dict[str, list[float]] = {f: [] for f in FEATURE_DEFS}
    missed = 0
    for i in idx:
        frame = read_frame_at(video, float(series.t[i]))
        if frame is None:
            continue
        p = mp_backend.on_crop(frame, series.bbox[i])
        if p is None:
            missed += 1
            continue
        joints = {j: (float(p.kps[k, 0]), float(p.kps[k, 1]), float(p.kp_scores[k]))
                  for k, j in enumerate(CANONICAL_JOINTS)}
        for f in FEATURE_DEFS:
            mv, _ = compute_feature(f, joints, min_score)
            sv = server_values[f][i]
            if mv is not None and np.isfinite(sv):
                diffs[f].append(abs(mv - float(sv)))
    report = {}
    for f, d in diffs.items():
        if len(d) >= 5:
            arr = np.array(d)
            report[f] = {"n": len(d), "mae_deg": round(float(arr.mean()), 1),
                         "p90_abs_diff_deg": round(float(np.percentile(arr, 90)), 1)}
    return {
        "model_b": getattr(mp_backend, "name", "mediapipe"),
        "frames_sampled": int(len(idx)),
        "frames_without_detection": missed,
        "features": report,
        "note": "Differences above the rule tolerance suggest recalibrating that rule for on-device use.",
    }
