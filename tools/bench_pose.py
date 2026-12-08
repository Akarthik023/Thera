"""Benchmark pose models for real-time use on this machine.

    python tools/bench_pose.py                      (all candidates, GPU if available, writes docs/pose_benchmark.md)
    python tools/bench_pose.py --frames 90 --quick  (fewer frames, skip CPU timing)

Accuracy is measured on what the product uses: the joint angles (elbows, shoulders, hips, knees, trunk lean)
of the main person. There is no hand-labelled ground truth for these clips, so the reference is the per-joint
median of three different strong models run on every frame without tracking shortcuts:
RTMO-m (one-stage), RTMPose-m top-down on RTMO-m's box, and MediaPipe Pose heavy on the person's crop.
Candidates that share a model with the reference get a small head start; the table says which.

Speed is wall time per frame for the whole step (detection schedule, crops, model, post-processing).
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tbcv.geometry import FEATURE_DEFS, JOINT_INDEX, compute_feature, CANONICAL_JOINTS  # noqa: E402
from tbcv.pose import COCO17_INDEX, MediaPipePose, PersonPose, _to_canonical  # noqa: E402
from tbcv.realtime import RealtimePose, _model_path, pick_device  # noqa: E402
from tbcv.tracker import core_box  # noqa: E402

CLIPS = [  # (path, start second, label)
    ("samples/therapist_demo.mp4", 8.0, "therapist demo (1 person, indoor)"),
    ("samples/jumping_jacks.mp4", 2.0, "jumping jacks (2 people, fast)"),
    ("uploads/20261207_163524_12697-241674141_medium.mp4", 20.0, "outdoor, backlit"),
]
ANGLES = [f for f, d in FEATURE_DEFS.items() if d[0] == "angle"] + ["trunk_lean"]
MIN_SCORE = 0.35
_TORSO = [JOINT_INDEX[j] for j in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")]


def load_frames(path: str, start_s: float, n: int) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(ROOT / path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(start_s * fps))
    out = []
    while len(out) < n:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        out.append(cv2.resize(f, (round(w * 720 / h), 720), interpolation=cv2.INTER_AREA) if h != 720 else f)
    return out, fps


class PerFrame:
    """A multi-person model run on every frame (what the pipeline does today)."""

    def __init__(self, name: str, device: str):
        from rtmlib import RTMO

        self.m = RTMO(_model_path(name), (640, 640), backend="onnxruntime", device=device)
        self.name = f"{name} every frame ({device})"

    def __call__(self, frame, t_s=None):
        k, s = self.m(frame)
        return _to_canonical(k, s, COCO17_INDEX, 0.3)


class MPVideo:
    """MediaPipe Pose Landmarker in VIDEO mode (its own detect-then-track, like on the phone)."""

    def __init__(self, variant: str):
        import mediapipe as mp
        from mediapipe.tasks.python import vision

        from tbcv.geometry import MEDIAPIPE33_INDEX

        self._mp, self._idx = mp, MEDIAPIPE33_INDEX
        opts = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT / f"models/pose_landmarker_{variant}.task")),
            running_mode=vision.RunningMode.VIDEO, num_poses=2)
        self.model = vision.PoseLandmarker.create_from_options(opts)
        self.name = f"MediaPipe {variant} (CPU)"
        self._t = 0

    def __call__(self, frame, t_s=None):
        h, w = frame.shape[:2]
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame[:, :, ::-1]))
        self._t = max(self._t + 1, int((t_s or 0) * 1000))
        res = self.model.detect_for_video(img, self._t)
        if not res.pose_landmarks:
            return []
        kps = np.array([[[lm.x * w, lm.y * h] for lm in p] for p in res.pose_landmarks], dtype=np.float32)
        sc = np.array([[lm.visibility or 0.0 for lm in p] for p in res.pose_landmarks], dtype=np.float32)
        return _to_canonical(kps, sc, self._idx, 0.3)

    def close(self):
        self.model.close()


# ------------------------------------------------------------------------------------------------ reference
def reference(frames: list[np.ndarray], device: str) -> list[np.ndarray | None]:
    """Per frame: (J, 3) consensus keypoints (x, y, n_models_agreeing) of the main person, or None."""
    from rtmlib import RTMO, RTMPose

    rtmo = RTMO(_model_path("rtmo-m"), (640, 640), backend="onnxruntime", device=device)
    rtmpose = RTMPose(_model_path("rtmpose-m"), (192, 256), backend="onnxruntime", device=device)
    mp = MediaPipePose(str(ROOT / "models/pose_landmarker_heavy.task"), num_poses=1, min_score=0.3)
    out, last_c = [], None
    for f in frames:
        people = _to_canonical(*rtmo(f), COCO17_INDEX, 0.3)
        if not people:
            out.append(None)
            continue
        if last_c is None:  # main person = the biggest one, then the one nearest the last position
            main = max(people, key=lambda p: (p.bbox[2] - p.bbox[0]) * (p.bbox[3] - p.bbox[1]))
        else:
            main = min(people, key=lambda p: np.linalg.norm(p.kps[_TORSO].mean(0) - last_c))
        last_c = main.kps[_TORSO].mean(0)
        cand = [(main.kps, main.kp_scores)]
        k, s = rtmpose(f, [main.bbox])
        tp = _to_canonical(k, s, COCO17_INDEX, 0.0)
        if tp:
            cand.append((tp[0].kps, tp[0].kp_scores))
        mpp = mp.on_crop(f, main.bbox)
        if mpp is not None:
            cand.append((mpp.kps, mpp.kp_scores))
        J = len(CANONICAL_JOINTS)
        cons = np.full((J, 3), np.nan, dtype=np.float32)
        for j in range(J):
            pts = np.array([c[0][j] for c in cand if c[1][j] >= MIN_SCORE])
            if len(pts) >= 2:
                cons[j, :2] = np.median(pts, axis=0)
                cons[j, 2] = len(pts)
        out.append(cons)
    return out


# ------------------------------------------------------------------------------------------------ scoring
def angles(kps: np.ndarray, ok: np.ndarray) -> dict[str, float | None]:
    joints = {n: (float(kps[i, 0]), float(kps[i, 1]), 1.0 if ok[i] else 0.0) for i, n in enumerate(CANONICAL_JOINTS)}
    return {a: compute_feature(a, joints, 0.5)[0] for a in ANGLES}


def match(people: list[PersonPose], ref: np.ndarray) -> PersonPose | None:
    if not people:
        return None
    ok = ~np.isnan(ref[:, 0])
    if ok.sum() < 3:
        return None
    rc = ref[_TORSO, :2]
    rc = rc[~np.isnan(rc[:, 0])].mean(0) if (~np.isnan(rc[:, 0])).any() else np.nanmean(ref[:, :2], 0)
    best = min(people, key=lambda p: np.linalg.norm(p.kps[_TORSO].mean(0) - rc))
    h = np.nanmax(ref[:, 1]) - np.nanmin(ref[:, 1])
    return best if np.linalg.norm(best.kps[_TORSO].mean(0) - rc) < 0.35 * max(h, 1) else None


def evaluate(backend, frames, fps, refs) -> dict:
    times, ang_err, kp_err, found, total, track = [], [], [], 0, 0, []
    for i, f in enumerate(frames):
        t0 = time.perf_counter()
        people = backend(f, i / fps)
        times.append((time.perf_counter() - t0) * 1000)
        ref = refs[i]
        if ref is None:
            track.append(None)
            continue
        total += 1
        p = match(people, ref)
        track.append(p)
        if p is None:
            continue
        found += 1
        rok = ~np.isnan(ref[:, 0])
        h = np.nanmax(ref[:, 1]) - np.nanmin(ref[:, 1])
        both = rok & (p.kp_scores >= MIN_SCORE)
        if both.any():
            kp_err.extend((np.linalg.norm(p.kps[both] - ref[both, :2], axis=1) / max(h, 1) * 100).tolist())
        ra, pa = angles(ref[:, :2], rok), angles(p.kps, p.kp_scores >= MIN_SCORE)
        for a in ANGLES:
            if ra[a] is not None and pa[a] is not None:
                ang_err.append(abs(ra[a] - pa[a]))
    # jitter: frame-to-frame acceleration of visible joints, in % of person height (lower = steadier)
    jit = []
    for a, b, c in zip(track, track[1:], track[2:]):
        if a is None or b is None or c is None:
            continue
        h = max(b.bbox[3] - b.bbox[1], 1)
        ok = (a.kp_scores >= MIN_SCORE) & (b.kp_scores >= MIN_SCORE) & (c.kp_scores >= MIN_SCORE)
        if ok.any():
            jit.append(float(np.median(np.linalg.norm(a.kps[ok] - 2 * b.kps[ok] + c.kps[ok], axis=1)) / h * 100))
    warm = times[5:] or times
    return {"ms_mean": statistics.fmean(warm), "ms_p95": float(np.percentile(warm, 95)),
            "found": found / total if total else 0.0, "angle_mae": statistics.fmean(ang_err) if ang_err else None,
            "angle_p90": float(np.percentile(ang_err, 90)) if ang_err else None,
            "kp_err": statistics.fmean(kp_err) if kp_err else None,
            "jitter": statistics.fmean(jit) if jit else None, "n_frames": len(frames)}


def candidates(device: str):
    rt = lambda pose, **kw: (lambda: RealtimePose(pose, "rtmo-s", device, **kw))  # noqa: E731
    yield "rtmo-m every frame (current)", "RTMO-m in reference", lambda: PerFrame("rtmo-m", device)
    yield "rtmo-s every frame", "", lambda: PerFrame("rtmo-s", device)
    yield "track: RTMPose-s + RTMO-s", "", rt("rtmpose-s")
    yield "track: RTMPose-m + RTMO-s", "RTMPose-m in reference", rt("rtmpose-m")
    yield "track: RTMPose-m + RTMO-s, smoothed", "RTMPose-m in reference", rt("rtmpose-m", smooth=True)
    for v in ("lite", "full", "heavy"):
        yield f"MediaPipe {v}", "MediaPipe heavy in reference" if v == "heavy" else "", (lambda v=v: MPVideo(v))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=150, help="frames per clip")
    ap.add_argument("--quick", action="store_true", help="skip the CPU timing pass")
    args = ap.parse_args()
    import onnxruntime as ort

    ort.set_default_logger_severity(3)
    gpu = pick_device("auto")
    clips = []
    for path, start, label in CLIPS:
        if not (ROOT / path).exists():
            print(f"skip {path} (missing)")
            continue
        frames, fps = load_frames(path, start, args.frames)
        print(f"reference for {label}: {len(frames)} frames ...", flush=True)
        clips.append((label, frames, fps, reference(frames, gpu)))

    results = []
    for name, note, make in candidates(gpu):
        per_clip = {}
        for label, frames, fps, refs in clips:
            b = make()
            per_clip[label] = evaluate(b, frames, fps, refs)
            getattr(b, "close", lambda: None)()
        row = {"name": name, "note": note, "clips": per_clip, "device": gpu if "MediaPipe" not in name else "cpu"}
        for k in ("ms_mean", "ms_p95", "found", "angle_mae", "angle_p90", "kp_err", "jitter"):
            vals = [c[k] for c in per_clip.values() if c[k] is not None]
            row[k] = statistics.fmean(vals) if vals else None
        results.append(row)
        print(f"{name:42s} {row['ms_mean']:7.1f} ms  found {row['found']:.0%}  angle err {row['angle_mae'] or 0:.1f} deg"
              f"  jitter {row['jitter'] or 0:.2f}", flush=True)

    cpu_ms = {}
    if not args.quick and gpu != "cpu":
        label, frames, fps, refs = clips[0]
        sub = frames[:60]
        for name, make in [("rtmo-m every frame (current)", lambda: PerFrame("rtmo-m", "cpu")),
                           ("rtmo-s every frame", lambda: PerFrame("rtmo-s", "cpu")),
                           ("track: RTMPose-s + RTMO-s", lambda: RealtimePose("rtmpose-s", "rtmo-s", "cpu")),
                           ("track: RTMPose-m + RTMO-s", lambda: RealtimePose("rtmpose-m", "rtmo-s", "cpu"))]:
            b = make()
            ts = []
            for i, f in enumerate(sub):
                t0 = time.perf_counter()
                b(f, i / fps)
                ts.append((time.perf_counter() - t0) * 1000)
            getattr(b, "close", lambda: None)()
            cpu_ms[name] = statistics.fmean(ts[5:])
            print(f"CPU {name:38s} {cpu_ms[name]:7.1f} ms", flush=True)

    write_report(results, cpu_ms, clips, gpu)


def write_report(results, cpu_ms, clips, gpu) -> None:
    import platform

    out = ROOT / "docs"
    out.mkdir(exist_ok=True)
    (out / "pose_benchmark.json").write_text(json.dumps({"results": results, "cpu_ms": cpu_ms}, indent=2),
                                            encoding="utf-8")
    f = lambda v, fmt: "-" if v is None else format(v, fmt)  # noqa: E731
    lines = [
        "# Pose model benchmark", "",
        f"Machine: {platform.processor()}; pose models on **{gpu}**; MediaPipe on CPU. "
        f"Clips: {', '.join(c[0] for c in clips)}; {clips[0][1].__len__()} frames each at 720p.", "",
        "Reference = per-joint median of RTMO-m, RTMPose-m (top-down) and MediaPipe heavy, every frame. "
        "Angle error = mean absolute difference of the 8 joint angles and trunk lean, in degrees. "
        "Jitter = frame-to-frame acceleration of the joints, % of body height (lower is steadier).", "",
        "| Model | ms / frame | FPS | p95 ms | CPU ms / frame | Person found | Angle error (deg) | 90th pct | "
        "Keypoint error (% height) | Jitter | Note |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        lines.append(f"| {r['name']} | {f(r['ms_mean'], '.1f')} | {f(1000 / r['ms_mean'], '.0f')} | "
                     f"{f(r['ms_p95'], '.1f')} | {f(cpu_ms.get(r['name']), '.0f')} | {f(r['found'] * 100, '.0f')}% | "
                     f"{f(r['angle_mae'], '.1f')} | {f(r['angle_p90'], '.1f')} | {f(r['kp_err'], '.2f')} | "
                     f"{f(r['jitter'], '.2f')} | {r['note']} |")
    lines += ["", "## Per clip", ""]
    for r in results:
        lines.append(f"**{r['name']}**: " + "; ".join(
            f"{k}: {f(v['ms_mean'], '.0f')} ms, found {v['found']:.0%}, angle error {f(v['angle_mae'], '.1f')} deg"
            for k, v in r["clips"].items()))
        lines.append("")
    (out / "pose_benchmark.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out / 'pose_benchmark.md'}")


if __name__ == "__main__":
    main()
