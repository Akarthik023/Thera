"""Find exercise segments, repetitions and holds in one person's feature time series.

Every number proposed here is measured from the video. The therapist reviews and edits all of it.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import find_peaks, savgol_filter

from tbcv.geometry import COMPENSATION_FEATURES

MOTION_FEATURES = [f for f in (
    "left_shoulder_angle", "right_shoulder_angle", "left_elbow_angle", "right_elbow_angle",
    "left_hip_angle", "right_hip_angle", "left_knee_angle", "right_knee_angle",
)]


@dataclass
class Segment:
    start: int
    end: int  # exclusive
    t_start: float
    t_end: float


@dataclass
class SegmentAnalysis:
    segment: Segment
    dominant_feature: str | None
    feature_ranges: dict[str, float]
    pattern: str  # rep_rom | hold | unclear
    direction: int = 1
    baseline: float | None = None
    peak_idx: list[int] = field(default_factory=list)
    trough_idx: list[int] = field(default_factory=list)
    peak_values: list[float] = field(default_factory=list)
    trough_values: list[float] = field(default_factory=list)
    holds: list[tuple[int, int, float]] = field(default_factory=list)  # (start, end, mean value)
    hold_at_peak_s: list[float] = field(default_factory=list)
    valid_fraction: float = 0.0
    assisted_fraction: float = 0.0
    mirror_feature: str | None = None
    notes: list[str] = field(default_factory=list)


def _interp_nan(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64).copy()
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return x
    idx = np.arange(len(x))
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def _smooth(x: np.ndarray, fs: float, window_s: float = 0.5) -> np.ndarray:
    win = max(5, int(round(window_s * fs)) | 1)
    if len(x) < win:
        return x
    # Savitzky-Golay overshoots near the ends of the range (an elbow at 180 deg came out as 184 deg, which made
    # the whole template invalid). Every feature is an angle in [0, 180].
    return np.clip(savgol_filter(x, win, 2), 0.0, 180.0)


def motion_energy(values: dict[str, np.ndarray], t: np.ndarray) -> np.ndarray:
    """Mean absolute angular speed (deg/s) across the main joint features."""
    speeds = []
    for f in MOTION_FEATURES:
        x = values.get(f)
        if x is None or np.isfinite(x).sum() < 5:
            continue
        xs = _interp_nan(x)
        speeds.append(np.abs(np.gradient(xs, t)))
    if not speeds:
        return np.zeros(len(t))
    e = np.nanmean(np.stack(speeds), axis=0)
    fs = 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else 15.0
    return _smooth(e, fs, 0.6)


def find_segments(values: dict[str, np.ndarray], t: np.ndarray, valid: np.ndarray,
                  rest_speed: float = 12.0, min_rest_s: float = 2.5, min_active_s: float = 2.0,
                  neutral_tol: float = 15.0) -> list[Segment]:
    """Split the video at long pauses in a neutral posture (the posture at the start of the video).

    Pauses in a non-neutral posture are holds and do not split an exercise.
    """
    T = len(t)
    if T < 5:
        return []
    fs = 1.0 / float(np.median(np.diff(t)))
    energy = motion_energy(values, t)
    first = np.flatnonzero(valid)[: max(5, int(fs))]
    neutral = {}
    for f in MOTION_FEATURES:
        x = values.get(f)
        if x is not None and len(first) and np.isfinite(x[first]).any():
            neutral[f] = float(np.nanmedian(x[first]))

    def is_neutral(i: int) -> bool:
        diffs = [abs(values[f][i] - v) for f, v in neutral.items() if np.isfinite(values[f][i])]
        return bool(diffs) and max(diffs) <= neutral_tol

    rest = np.array([(energy[i] < rest_speed and (is_neutral(i) or not valid[i])) for i in range(T)])
    min_rest = int(min_rest_s * fs)
    boundaries = [(s, e) for s, e in _runs(rest) if e - s >= min_rest]
    cuts = [0]
    for s, e in boundaries:
        cuts += [s, e]
    cuts.append(T)
    segs = []
    pad = int(0.5 * fs)
    for a, b in zip(cuts[0::2], cuts[1::2], strict=True):
        if (b - a) / fs >= min_active_s:
            a2, b2 = max(0, a - pad), min(T, b + pad)
            segs.append(Segment(a2, b2, float(t[a2]), float(t[b2 - 1])))
    if not segs and valid.sum() / fs >= min_active_s:
        segs = [Segment(0, T, float(t[0]), float(t[-1]))]
    return segs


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


LOWER_BODY = frozenset({"left_hip_angle", "right_hip_angle", "left_knee_angle", "right_knee_angle"})
SHOULDERS = frozenset({"left_shoulder_angle", "right_shoulder_angle"})
ELBOWS = frozenset({"left_elbow_angle", "right_elbow_angle"})
# Order matters: "arm curl" is an elbow exercise, "leg raise" a lower-body one.
_HINT_WORDS: tuple[tuple[tuple[str, ...], frozenset[str]], ...] = (
    (("curl", "elbow", "press", "push", "bicep", "tricep", "extension"), ELBOWS),
    (("squat", "lunge", "sit to stand", "sit-to-stand", "knee", "leg", "hip", "bridge", "step", "kick", "march",
      "calf", "heel"), LOWER_BODY),
    (("raise", "arm", "shoulder", "abduction", "flexion", "jumping jack", "reach", "wave", "overhead"), SHOULDERS),
)
# Where each joint sits when the body is relaxed and upright: arms down, elbows and legs straight.
NEUTRAL = {"elbow": 170.0, "shoulder": 15.0, "hip": 170.0, "knee": 175.0}


def features_for_hint(hint: str | None) -> frozenset[str] | None:
    """Joints an exercise name points to ("squat" -> hips and knees), or None when the name says nothing."""
    import re

    h = (hint or "").lower()
    for words, feats in _HINT_WORDS:  # whole words or their start ("raises", "curls"); not "warm" for "arm"
        if any(re.search(r"\b" + re.escape(w), h) for w in words):
            return feats
    return None


def thigh_fold(kps: np.ndarray, scores: np.ndarray, sl: slice, min_score: float) -> float:
    """How much the thighs fold in the segment: change of the knee's height below the hip, in torso lengths
    (largest of the two legs). Squats, lunges and sit-to-stand fold them by 0.5 or more; jumping jacks, arm
    exercises and standing balance by 0.4 or less. (The hips' own up-down movement does not separate them:
    a jump moves the hips as much as a squat.)"""
    from tbcv.geometry import JOINT_INDEX as JI

    ls, rs, lh, rh = (JI[j] for j in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    k, s = kps[sl], scores[sl]
    best = 0.0
    for side in ("left", "right"):
        h, kn = JI[f"{side}_hip"], JI[f"{side}_knee"]
        ok = (s[:, [h, kn, ls, rs, lh, rh]] >= min_score).all(axis=1)
        if ok.sum() < 10:
            continue
        torso = float(np.median(np.linalg.norm((k[ok, ls] + k[ok, rs]) / 2 - (k[ok, lh] + k[ok, rh]) / 2, axis=1)))
        if torso < 1:
            continue
        thigh = (k[ok, kn, 1] - k[ok, h, 1]) / torso
        best = max(best, float(np.percentile(thigh, 95) - np.percentile(thigh, 5)))
    return best


def _neutral(feature: str) -> float | None:
    for part, v in NEUTRAL.items():
        if f"_{part}_" in feature:
            return v
    return None


def analyze_segment(values: dict[str, np.ndarray], t: np.ndarray, seg: Segment, assisted: np.ndarray,
                    min_valid_fraction: float = 0.6, hold_speed: float = 15.0, min_hold_s: float = 1.0,
                    prefer: frozenset[str] | None = None, rest_upright: bool = False
                    ) -> SegmentAnalysis:
    sl = slice(seg.start, seg.end)
    ts = t[sl]
    fs = 1.0 / float(np.median(np.diff(ts))) if len(ts) > 1 else 15.0
    asst = assisted[sl]
    ranges: dict[str, float] = {}
    for f, x in values.items():
        if f in COMPENSATION_FEATURES:
            continue
        xs = np.where(asst, np.nan, x[sl])
        if np.isfinite(xs).mean() >= min_valid_fraction:
            ranges[f] = float(np.nanpercentile(xs, 95) - np.nanpercentile(xs, 5))
    a = SegmentAnalysis(segment=seg, dominant_feature=None, feature_ranges=ranges, pattern="unclear",
                        assisted_fraction=float(asst.mean()) if len(asst) else 0.0)
    if not ranges:
        a.notes.append("no joint was visible enough in this segment to measure")
        return a
    # The exercise's joint, not just the joint that moved most: in a squat filmed from the front the arms
    # swing for balance more than the knee angle changes. `prefer` comes from the exercise name or from the
    # hips moving up and down (see therapist.draft).
    pref = {f: r for f, r in ranges.items() if prefer and f in prefer and r >= 15.0}
    dom = max(pref or ranges, key=(pref or ranges).get)
    if pref and dom != max(ranges, key=ranges.get):
        a.notes.append(f"measured {dom} (exercise type) although {max(ranges, key=ranges.get)} moved more")
    a.dominant_feature = dom
    raw = values[dom][sl]
    a.valid_fraction = float(np.isfinite(raw).mean())
    x = _smooth(_interp_nan(np.where(asst, np.nan, raw)), fs)
    n_end = max(3, int(0.7 * fs))
    baseline = float(np.median(x[:n_end]))
    tail = float(np.median(x[-n_end:]))
    neutral = _neutral(dom)
    if neutral is not None and abs(baseline - tail) > 20.0 and abs(tail - neutral) < abs(baseline - neutral):
        # The clip starts in the exercise position (e.g. arms already up) and ends at rest: rest is the end.
        a.notes.append(f"clip starts away from rest; rest taken from the end ({tail:.0f} deg)")
        baseline = tail
    if rest_upright and neutral is not None:
        # Standing leg exercise (squat, lunge): rest is standing even if the clip starts and ends mid-squat.
        upright = float(np.percentile(x, 95 if neutral > 90 else 5))
        if abs(upright - baseline) > 20.0:
            a.notes.append(f"rest taken as standing ({upright:.0f} deg): the clip does not start upright")
            baseline = upright
    a.baseline = baseline
    rng = ranges[dom]

    mirror = dom.replace("left_", "right_") if dom.startswith("left_") else dom.replace("right_", "left_")
    if mirror != dom and mirror in ranges and ranges[mirror] >= 0.7 * rng:
        a.mirror_feature = mirror

    # holds: low angular speed for >= min_hold_s away from baseline
    speed = np.abs(np.gradient(x, ts))
    still = speed < hold_speed
    for s, e in _runs(still):
        dur = (e - s) / fs
        if dur >= min_hold_s:
            m = float(np.mean(x[s:e]))
            if abs(m - baseline) >= 15.0:
                a.holds.append((seg.start + s, seg.start + e, m))

    best = None
    for direction in (1, -1):
        y = (x - baseline) * direction
        prominence = max(10.0, 0.35 * rng)
        peaks, _ = find_peaks(y, prominence=prominence, distance=max(1, int(0.6 * fs)))
        peaks = [p for p in peaks if y[p] >= 15.0]
        if best is None or len(peaks) > len(best[1]) or (
            len(peaks) == len(best[1]) and peaks and y[peaks].mean() > best[2]
        ):
            best = (direction, peaks, float(y[peaks].mean()) if len(peaks) else 0.0)
    direction, peaks, _ = best
    a.direction = direction
    if len(peaks) >= 2:
        a.pattern = "rep_rom"
        a.peak_idx = [seg.start + int(p) for p in peaks]
        a.peak_values = [float(x[p]) for p in peaks]
        y = (x - baseline) * direction
        troughs = []
        bounds = [0, *peaks, len(x) - 1]
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            if hi - lo > 1:
                troughs.append(lo + int(np.argmin(y[lo:hi + 1])))
        a.trough_idx = [seg.start + int(i) for i in troughs]
        a.trough_values = [float(x[i]) for i in troughs]
        for p in a.peak_idx:
            for hs, he, _ in a.holds:
                if hs <= p < he:
                    a.hold_at_peak_s.append((he - hs) / fs)
                    break
    elif a.holds:
        a.pattern = "hold"
    else:
        a.notes.append("no clear repetitions or holds were detected; set the rule manually")
    if a.assisted_fraction > 0.2:
        a.notes.append(f"another person overlapped the selected person in {a.assisted_fraction:.0%} of this "
                       "segment; those frames were excluded from measurements")
    return a
