"""Therapist-side CV pipeline: demonstration video -> exercise template draft.

Stage 1 `detect`: normalise the video, run multi-person pose (RTMO by default), track people, and write a
thumbnail per person. The pipeline stops here: the therapist chooses who to measure.

Stage 2 `draft`: for the chosen person, fill gaps and smooth the keypoints, compute joint angles and
compensation features, mask frames where another person overlaps them (parent helping / occlusion), find the
exercise segments, reps and holds, and draft one template per segment with a reference clip, key-posture
images, a per-frame feature CSV and an annotated review video.

Therapist's own video (only the therapist in frame): one step.

    python -m tbcv.therapist analyze demo.mp4 --out runs/demo

After reviewing exercise_<k>/review.mp4 and template.json: approve, then prescribe to a child.

    python -m tbcv.therapist approve runs/demo/exercise_0 --exercise arm_raise --by "Dr. Priya" --reason "Reviewed"
    python -m tbcv.therapist prescribe --child aarav --exercise arm_raise --overrides aarav.json --per-week 5
    python -m tbcv.therapist report --child aarav

Video with several people (e.g. therapist and child): choose the person between the two stages.

    python -m tbcv.therapist detect demo.mp4 --out runs/demo
    python -m tbcv.therapist draft runs/demo --person 2 --performer child
"""

import argparse
import csv
import gzip
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tbcv import ai_draft, render, speech, video
from tbcv.config import CVConfig, make_pose
from tbcv.consistency import compare_on_track
from tbcv.drafting import draft_template, finalize
from tbcv.features import (
    TrackSeries,
    compute_features,
    estimate_camera_view,
    fill_gaps,
    overlap_fraction,
    series_from_artifact,
    smooth,
)
from tbcv.geometry import CANONICAL_JOINTS
from tbcv.segmentation import (LOWER_BODY, Segment, SegmentAnalysis, analyze_segment, features_for_hint,
                               find_segments, thigh_fold)
from tbcv.template import ExerciseTemplate, approval_issues
from tbcv.tracker import ByteTrackLite

log = logging.getLogger("tbcv.therapist")

ARTIFACT = "pose_tracks.json.gz"
PEOPLE = "people.json"


class PipelineError(Exception):
    pass


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------------------------------- stage 1
def detect(video_path: Path, out_dir: Path, cfg: CVConfig | None = None, backend=None) -> dict[str, Any]:
    """Pose + tracking over the whole video. Writes people.json, people/*.jpg, people_sheet.jpg and the
    pose artifact. Returns the people summary."""
    cfg = cfg or CVConfig()
    out_dir.mkdir(parents=True, exist_ok=True)
    norm = out_dir / "normalized.mp4"
    if not (video.normalize(video_path, norm, cfg.working_height, cfg.working_fps)
            or video.normalize_opencv(video_path, norm, cfg.working_height, cfg.working_fps)):
        raise PipelineError(f"could not decode or re-encode {video_path}")
    info = video.video_info(norm)

    backend = backend or make_pose(cfg)
    tracker = ByteTrackLite()
    frames_t: list[float] = []
    tracks: dict[str, dict[str, list]] = {}
    best: dict[str, tuple[float, bytes]] = {}
    for i, (t, frame) in enumerate(video.iter_frames(norm, cfg.pose_fps)):
        frames_t.append(round(t, 3))
        for tid, p in tracker.update(backend(frame)):
            key = str(tid)
            tr = tracks.setdefault(key, {"t_idx": [], "bbox": [], "score": [], "kps": [], "kp_scores": []})
            tr["t_idx"].append(i)
            tr["bbox"].append([round(float(v), 1) for v in p.bbox])
            tr["score"].append(round(p.score, 3))
            tr["kps"].append([[round(float(x), 1), round(float(y), 1)] for x, y in p.kps])
            tr["kp_scores"].append([round(float(v), 3) for v in p.kp_scores])
            if key not in best or p.score > best[key][0]:
                best[key] = (p.score, render.thumbnail(frame, p.bbox))
        if i and i % 150 == 0:
            log.info("pose: %d frames (%.0f s)", i, t)

    T = len(frames_t)
    if T == 0:
        raise PipelineError("no frames could be read from the video")
    people_dir = out_dir / "people"
    shutil.rmtree(people_dir, ignore_errors=True)
    people_dir.mkdir()
    people = []
    for key, tr in tracks.items():
        n = len(tr["t_idx"])
        if n < max(5, 0.1 * T):  # brief detections: passers-by, false positives
            continue
        heights = [b[3] - b[1] for b in tr["bbox"]]
        thumb = people_dir / f"person_{key}.jpg"
        thumb.write_bytes(best[key][1])
        people.append({
            "person_id": int(key), "n_frames": n, "coverage": round(n / T, 3),
            "t_first": frames_t[tr["t_idx"][0]], "t_last": frames_t[tr["t_idx"][-1]],
            "mean_score": round(float(np.mean(tr["score"])), 3),
            "median_height_px": round(float(np.median(heights)), 1), "thumbnail": str(thumb.relative_to(out_dir)),
        })
    if not people:
        raise PipelineError("no person was tracked for long enough in this video")
    people.sort(key=lambda d: d["coverage"], reverse=True)
    for rank, d in enumerate(sorted(people, key=lambda d: d["median_height_px"]), start=1):
        d["size_rank_smallest_first"] = rank
    kept = {str(d["person_id"]) for d in people}
    artifact = {
        "schema": "pose_tracks/1", "joints": list(CANONICAL_JOINTS), "pose_model": backend.name,
        "video": {**info, "sample_fps": cfg.pose_fps, "source": str(video_path)},
        "frames_t": frames_t, "tracks": {k: v for k, v in tracks.items() if k in kept},
    }
    (out_dir / ARTIFACT).write_bytes(gzip.compress(json.dumps(artifact).encode()))
    summary = {
        "video": artifact["video"], "pose_model": backend.name, "people": people,
        "note": "Choose which person to measure. Size and coverage are hints only; the pipeline never decides "
                "who the child is.",
    }
    _write_json(out_dir / PEOPLE, summary)
    _contact_sheet([out_dir / d["thumbnail"] for d in people], [d["person_id"] for d in people],
                   out_dir / "people_sheet.jpg")
    return summary


def _contact_sheet(paths: list[Path], ids: list[int], dst: Path, size: int = 256) -> None:
    tiles = []
    for p, pid in zip(paths, ids, strict=True):
        img = cv2.imread(str(p))
        if img is None:
            continue
        tile = np.zeros((size + 32, size, 3), np.uint8)
        h, w = img.shape[:2]
        tile[:h, :w] = img[:size, :size]
        cv2.putText(tile, f"person {pid}", (8, size + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(tile)
    if tiles:
        cv2.imwrite(str(dst), np.hstack(tiles))


# ------------------------------------------------------------------------------------------- stage 2
def draft(out_dir: Path, person_id: int, cfg: CVConfig | None = None, *, performer: str = "unknown",
          camera_view: str | None = None, segments: list[tuple[float, float]] | None = None,
          exercise_hint: str | None = None, compare_models: bool = False, mediapipe=None,
          review_video: bool = True) -> dict[str, Any]:
    """Measure the chosen person and draft templates. Writes exercise_<k>/ folders and analysis.json."""
    cfg = cfg or CVConfig()
    art_path = out_dir / ARTIFACT
    if not art_path.exists():
        raise PipelineError(f"{art_path} not found: run `detect` first")
    artifact = json.loads(gzip.decompress(art_path.read_bytes()))
    if str(person_id) not in artifact["tracks"]:
        raise PipelineError(f"person {person_id} is not in {PEOPLE}; choose one of {sorted(artifact['tracks'])}")
    min_score = cfg.keypoint_min_score
    fs = float(artifact["video"]["sample_fps"])
    norm = out_dir / "normalized.mp4"

    raw = series_from_artifact(artifact, person_id)
    series = smooth(fill_gaps(raw, min_score), min_score)
    values, confs = compute_features(series, min_score)
    others = [series_from_artifact(artifact, int(k)).bbox for k in artifact["tracks"] if int(k) != person_id]
    overlap = overlap_fraction(series.bbox, others)
    assisted = overlap > cfg.assist_overlap
    camera_view = camera_view or estimate_camera_view(series, min_score)
    valid = np.isfinite(np.stack([v for k, v in values.items() if k != "shoulder_level"])).any(axis=0)

    if segments:
        segs = []
        for a, b in segments:
            idx = np.flatnonzero((series.t >= a) & (series.t <= b))
            if len(idx) >= 5:
                segs.append(Segment(int(idx[0]), int(idx[-1]) + 1, float(series.t[idx[0]]), float(series.t[idx[-1]])))
    else:
        segs = find_segments(values, series.t, valid)
    if not segs:
        raise PipelineError("no exercise movement was found for the selected person")

    _write_features_csv(out_dir / f"features_person_{person_id}.csv", series.t, values, overlap, assisted)
    for old in out_dir.glob("exercise_*"):
        shutil.rmtree(old, ignore_errors=True)

    exercises = []
    stt = speech.provider()  # off unless TB_STT_PROVIDER is set
    heard = speech.transcribe_video(Path(artifact["video"]["source"]), out_dir, stt) if stt else None
    by_name = features_for_hint(exercise_hint)
    for k, seg in enumerate(segs):
        prefer = by_name
        fold = thigh_fold(series.kps, series.scores, slice(seg.start, seg.end), min_score)
        if prefer is None and fold >= THIGH_FOLD_LOWER_BODY:
            prefer = LOWER_BODY
            log.info("thighs fold %.2f torso lengths: a leg exercise, measuring a hip or knee angle", fold)
        hint = (exercise_hint or "").lower()
        seated_start = any(w in hint for w in ("sit to stand", "sit-to-stand", "chair", "seated", "sitting"))
        upright = prefer == LOWER_BODY and not seated_start and (fold >= THIGH_FOLD_LOWER_BODY or any(
            w in hint for w in ("squat", "lunge")))
        a = analyze_segment(values, series.t, seg, assisted, prefer=prefer, rest_upright=upright)
        hint = f"{exercise_hint} ({k + 1})" if exercise_hint and len(segs) > 1 else exercise_hint
        tpl = draft_template(a, values, confs, assisted, job_id=out_dir.name, track_id=person_id, seg_index=k,
                             pose_model=artifact["pose_model"], performer=performer, camera_view=camera_view,
                             exercise_hint=hint)
        tpl = finalize(tpl, fs)
        ai = ai_draft.provider()  # off unless TB_AI_PROVIDER is set
        if ai is not None:
            tpl = ai_draft.improve_wording(tpl, ai, heard["text"] if heard else None)
        if heard and heard["dummy"]:
            tpl["review_flags"].append({"field": "transcript", "severity": "attention",
                                        "reason": "DUMMY transcript (the narration was not really heard)."})
        ex_dir = out_dir / f"exercise_{k}"
        ex_dir.mkdir()
        # media fields hold file names relative to the exercise folder in this CV-only POC
        tpl["key_posture_media_ids"] = _key_postures(ex_dir, a, series, norm, min_score)
        if video.cut_clip(norm, ex_dir / "reference.mp4", seg.t_start, seg.t_end):
            tpl["reference_media_id"] = "reference.mp4"
        _write_json(ex_dir / "template.json", tpl)
        issues = approval_issues(ExerciseTemplate.model_validate(tpl))
        if review_video:
            if render.review_video(norm, ex_dir / "review.mp4", series, values, a, assisted, min_score):
                video.to_h264(ex_dir / "review.mp4")
        exercises.append({
            "folder": ex_dir.name, "name": tpl["name"].get("en"), "pattern": a.pattern,
            "dominant_feature": a.dominant_feature, "t_start": round(seg.t_start, 2), "t_end": round(seg.t_end, 2),
            "reps_found": len(a.peak_values), "peak_values": [round(v, 1) for v in a.peak_values],
            "holds_s": [round((he - hs) / fs, 2) for hs, he, _ in a.holds],
            "assisted_fraction": round(a.assisted_fraction, 3), "valid_fraction": round(a.valid_fraction, 3),
            "review_flags": tpl["review_flags"], "approval_issues": issues, "notes": a.notes,
        })

    result: dict[str, Any] = {
        "person_id": person_id, "performer": performer, "camera_view": camera_view,
        "pose_model": artifact["pose_model"], "sample_fps": fs,
        "assisted_or_occluded_fraction": round(float(assisted.mean()), 3), "exercises": exercises,
    }
    if compare_models:
        mp = mediapipe
        if mp is None and cfg.mediapipe_model:
            mp = make_pose(cfg, "mediapipe")
        result["model_consistency"] = (compare_on_track(norm, raw, values, mp, min_score) if mp is not None
                                       else {"error": "set TB_MEDIAPIPE_MODEL_PATH to a pose_landmarker .task file"})
    _write_json(out_dir / "analysis.json", result)
    return result


def _write_features_csv(path: Path, t: np.ndarray, values: dict[str, np.ndarray], overlap: np.ndarray,
                        assisted: np.ndarray) -> None:
    names = list(values)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", *names, "overlap_fraction", "assisted_or_occluded"])
        for i in range(len(t)):
            row = [f"{t[i]:.3f}"] + ["" if not np.isfinite(values[n][i]) else f"{values[n][i]:.1f}" for n in names]
            w.writerow(row + [f"{overlap[i]:.2f}", int(assisted[i])])


def _key_postures(ex_dir: Path, a: SegmentAnalysis, series: TrackSeries, norm: Path, min_score: float) -> list[str]:
    picks: list[tuple[str, int]] = []
    if a.trough_idx:
        picks.append(("start", a.trough_idx[0]))
    if a.peak_idx:
        med = float(np.median(a.peak_values))
        picks.append(("target", a.peak_idx[int(np.argmin([abs(v - med) for v in a.peak_values]))]))
    if a.pattern == "hold" and a.holds:
        hs, he, _ = max(a.holds, key=lambda h: h[1] - h[0])
        picks.append(("hold", (hs + he) // 2))
    out = []
    for label, idx in picks:
        if not np.isfinite(series.bbox[idx]).all():
            continue
        frame = video.read_frame_at(norm, float(series.t[idx]))
        if frame is None:
            continue
        name = f"posture_{label}.jpg"
        (ex_dir / name).write_bytes(render.key_posture(frame, series.kps[idx], series.scores[idx], series.bbox[idx],
                                                        min_score, label))
        out.append(name)
    return out


# ------------------------------------------------------------------------------------------- one step
THIGH_FOLD_LOWER_BODY = 0.45  # thighs folding this much (torso lengths) = a leg exercise; see thigh_fold
MAX_SIMULTANEOUS = 0.10  # fraction of frames where two people may be visible together in a one-person video


def resolve_single_person(out_dir: Path) -> int:
    """For a video that should show only the therapist: return the one person to measure.

    If tracking split that person into several IDs (they left the frame briefly, or were not detected for a
    moment), the pieces never appear at the same time, so they are merged into one. If two people are on screen
    together for more than a few frames, this is not a one-person video and nobody is chosen automatically."""
    art_path = out_dir / ARTIFACT
    artifact = json.loads(gzip.decompress(art_path.read_bytes()))
    tracks = artifact["tracks"]
    T = len(artifact["frames_t"])
    if len(tracks) == 1:
        return int(next(iter(tracks)))
    count = np.zeros(T, dtype=int)
    for tr in tracks.values():
        count[np.asarray(tr["t_idx"], dtype=int)] += 1
    together = float((count >= 2).mean())
    if together > MAX_SIMULTANEOUS:
        ids = ", ".join(sorted(tracks, key=int))
        raise PipelineError(
            f"{len(tracks)} people (ids {ids}) are on screen together for {together:.0%} of the video, so this is "
            f"not a one-person video. Look at {out_dir / 'people_sheet.jpg'} and run: "
            f"python -m tbcv.therapist draft {out_dir} --person <id>")

    # merge: per frame keep the best-scoring piece, under the ID of the longest piece
    main_id = max(tracks, key=lambda k: len(tracks[k]["t_idx"]))
    per_frame: dict[int, tuple[float, str, int]] = {}
    for k, tr in tracks.items():
        for j, i in enumerate(tr["t_idx"]):
            if i not in per_frame or tr["score"][j] > per_frame[i][0]:
                per_frame[i] = (tr["score"][j], k, j)
    merged: dict[str, list] = {"t_idx": [], "bbox": [], "score": [], "kps": [], "kp_scores": []}
    for i in sorted(per_frame):
        _, k, j = per_frame[i]
        merged["t_idx"].append(i)
        for f in ("bbox", "score", "kps", "kp_scores"):
            merged[f].append(tracks[k][f][j])
    artifact["tracks"] = {main_id: merged}
    artifact["merged_track_ids"] = sorted(tracks, key=int)
    art_path.write_bytes(gzip.compress(json.dumps(artifact).encode()))

    people = json.loads((out_dir / PEOPLE).read_text(encoding="utf-8"))
    keep = next(p for p in people["people"] if str(p["person_id"]) == main_id)
    keep["coverage"] = round(len(merged["t_idx"]) / T, 3)
    keep["n_frames"] = len(merged["t_idx"])
    keep["merged_from"] = [int(k) for k in sorted(tracks, key=int)]
    people["people"] = [keep]
    _write_json(out_dir / PEOPLE, people)
    log.info("merged %d pieces of the same person into person %s", len(tracks), main_id)
    return int(main_id)


def analyze(video_path: Path, out_dir: Path, cfg: CVConfig | None = None, backend=None, *,
            performer: str = "adult_demonstrator", **draft_kwargs: Any) -> dict[str, Any]:
    """One step for a therapist's own video that shows only them: detect, check it is one person, draft."""
    cfg = cfg or CVConfig()
    detect(video_path, out_dir, cfg, backend=backend)
    person_id = resolve_single_person(out_dir)
    return draft(out_dir, person_id, cfg, performer=performer, **draft_kwargs)


# ------------------------------------------------------------------------------------------- CLI
def _print_draft(res: dict[str, Any], run_dir: Path) -> None:
    print(f"\ncamera view: {res['camera_view']}; frames with another person overlapping: "
          f"{res['assisted_or_occluded_fraction']:.0%}")
    for e in res["exercises"]:
        print(f"  {e['folder']}: {e['name']} [{e['pattern']}, {e['dominant_feature']}] "
              f"{e['t_start']}-{e['t_end']}s, reps {e['reps_found']} peaks {e['peak_values']}")
        for issue in e["approval_issues"]:
            print(f"      must fix before use: {issue}")
        for f in e["review_flags"]:
            print(f"      review: {f['field']}: {f['reason']}")
    if "model_consistency" in res:
        print(f"  model consistency: {json.dumps(res['model_consistency'])[:400]}")
    print(f"\nWatch {run_dir / 'exercise_0' / 'review.mp4'} to check the measurement. "
          f"Details in {run_dir / 'analysis.json'}; templates in exercise_*/template.json")


def _add_draft_options(p: argparse.ArgumentParser, performer_default: str) -> None:
    p.add_argument("--performer", default=performer_default, choices=["child", "adult_demonstrator", "unknown"])
    p.add_argument("--view", dest="camera_view", choices=["frontal", "left_side", "right_side", "back"])
    p.add_argument("--segment", action="append", default=[], metavar="START-END",
                   help="manual segment in seconds, e.g. 3.5-21 (repeatable); default: automatic")
    p.add_argument("--hint", help="exercise name hint, e.g. 'arm raise'")
    p.add_argument("--compare-models", action="store_true", help="also run MediaPipe on the person's crops")
    p.add_argument("--no-review-video", action="store_true")


def _add_pose_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--backend", choices=["rtmo", "rtmpose", "realtime", "mediapipe"])
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], help="default auto: GPU when available")
    p.add_argument("--fps", type=float, help="pose sampling rate (default 15)")


def _draft_kwargs(args) -> dict[str, Any]:
    segs = [tuple(float(x) for x in s.split("-", 1)) for s in args.segment]
    return {"camera_view": args.camera_view, "segments": segs or None, "exercise_hint": args.hint,
            "compare_models": args.compare_models, "review_video": not args.no_review_video}
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tbcv.therapist", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="{analyze,detect,draft,approve,prescribe,report}")
    a = sub.add_parser("analyze", help="one step for a video that shows only the therapist")
    a.add_argument("video", type=Path)
    a.add_argument("--out", type=Path, required=True)
    _add_pose_options(a)
    _add_draft_options(a, "adult_demonstrator")
    d = sub.add_parser("detect", help="stage 1 (several people): pose + tracking, one thumbnail per person")
    d.add_argument("video", type=Path)
    d.add_argument("--out", type=Path, required=True)
    _add_pose_options(d)
    s = sub.add_parser("draft", help="stage 2 (several people): measure the chosen person and draft templates")
    s.add_argument("run_dir", type=Path)
    s.add_argument("--person", type=int, required=True, help="person_id from people.json")
    _add_draft_options(s, "unknown")
    ok = sub.add_parser("approve", help="publish a reviewed draft as an approved, versioned exercise")
    ok.add_argument("draft_dir", type=Path, help="an exercise_<k> folder, e.g. runs/demo/exercise_0")
    ok.add_argument("--exercise", required=True, help="exercise id, e.g. arm_raise")
    ok.add_argument("--by", required=True, help="approving therapist")
    ok.add_argument("--reason", required=True, help="change reason, e.g. 'Reviewed demo, target set'")
    ok.add_argument("--clinic", type=Path, default=Path("clinic"))
    rx = sub.add_parser("prescribe", help="assign an approved exercise to a child, with the child's own targets")
    rx.add_argument("--child", required=True)
    rx.add_argument("--exercise", required=True)
    rx.add_argument("--version", type=int, help="approved version (default: latest)")
    rx.add_argument("--overrides", type=Path, help="child-specific JSON: targets, tolerances, reps, sets, assistance")
    rx.add_argument("--per-week", type=int, default=3)
    rx.add_argument("--notes", default="")
    rx.add_argument("--by", default="therapist")
    rx.add_argument("--clinic", type=Path, default=Path("clinic"))
    rp = sub.add_parser("report", help="the child's home sessions: adherence, reps done right, flagged sessions")
    rp.add_argument("--child", required=True)
    rp.add_argument("--weeks", type=int, default=4)
    rp.add_argument("--clinic", type=Path, default=Path("clinic"))
    if not (argv if argv is not None else sys.argv[1:]):
        ap.print_help()
        print()
        print("Therapist's own video:  python -m tbcv.therapist analyze <video.mp4> --out runs/<name>")
        print("Approve the draft:      python -m tbcv.therapist approve runs/<name>/exercise_0 --exercise <id> "
              "--by <name> --reason <why>")
        print("Prescribe to a child:   python -m tbcv.therapist prescribe --child <id> --exercise <id> "
              "[--overrides child.json]")
        print("See the child's work:   python -m tbcv.therapist report --child <id>")
        print("Several people:         python -m tbcv.therapist detect <video.mp4> --out runs/<name>")
        print("                        python -m tbcv.therapist draft runs/<name> --person <id> --performer child")
        return 0
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = CVConfig()
    if args.cmd in ("analyze", "detect"):
        if args.backend:
            cfg.pose_backend = args.backend
        if args.device:
            cfg.device = args.device
        if args.fps:
            cfg.pose_fps = args.fps
    try:
        if args.cmd in ("approve", "prescribe", "report"):
            return _clinic_cmd(args)
        if args.cmd == "analyze":
            res = analyze(args.video, args.out, cfg, performer=args.performer, **_draft_kwargs(args))
            _print_draft(res, args.out)
        elif args.cmd == "detect":
            res = detect(args.video, args.out, cfg)
            print(f"\n{len(res['people'])} people tracked ({res['pose_model']}). Look at "
                  f"{args.out / 'people_sheet.jpg'} and pick one:")
            for p in res["people"]:
                print(f"  person {p['person_id']}: on screen {p['coverage']:.0%} of the video, "
                      f"{p['t_first']:.1f}-{p['t_last']:.1f}s, height {p['median_height_px']:.0f}px")
            print(f"\nNext: python -m tbcv.therapist draft {args.out} --person <id> --performer child")
        else:
            res = draft(args.run_dir, args.person, cfg, performer=args.performer, **_draft_kwargs(args))
            _print_draft(res, args.run_dir)
    except PipelineError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def _clinic_cmd(args) -> int:
    from tbcv.clinic import Clinic, ClinicError
    from tbcv.report import child_report, print_report

    clinic = Clinic(args.clinic)
    try:
        if args.cmd == "approve":
            a = clinic.approve(args.draft_dir, args.exercise, args.by, args.reason)
            print(f"Approved {a['exercise_id']} v{a['version']} by {a['approved_by']} at {a['approved_at']}.")
            if a["open_review_flags"]:
                print(f"  note: {a['open_review_flags']} review flag(s) were still open in the draft.")
            print(f"Next: python -m tbcv.therapist prescribe --child <id> --exercise {a['exercise_id']} "
                  f"--overrides child.json")
        elif args.cmd == "prescribe":
            ov = json.loads(args.overrides.read_text(encoding="utf-8")) if args.overrides else None
            rx = clinic.prescribe(args.child, args.exercise, prescribed_by=args.by, version=args.version,
                                  overrides=ov, per_week=args.per_week, notes=args.notes)
            item = clinic.prescription(args.child, args.exercise)
            t = item["template"]
            main = next(r for r in t["rules"] if r["type"] in ("rep_rom", "hold"))
            print(f"Prescribed {rx['exercise_id']} v{rx['version']} to {args.child}: "
                  f"{main['feature'].replace('_', ' ')} target {main.get('target')} deg +/- {main.get('tolerance')} deg, "
                  f"{t.get('rep_target')} reps x {t['sets']}, {rx['per_week']}x per week.")
            print(f"Parent: python -m tbcv.parent session --child {args.child} --exercise {rx['exercise_id']} --show")
        else:
            print_report(child_report(clinic, args.child, args.weeks))
    except (ClinicError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
