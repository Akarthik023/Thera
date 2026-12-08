"""Parent-side CV: the child repeats the therapist-approved exercise and the app checks whether it is done right.

Session flow (planning document 6.2):
 1. The plan lists the child's active prescriptions (approved templates + the child's own targets).
 2. Exercise detail: instructions, camera view, safety notes, therapist notes.
 3. Camera setup check: the session starts only when one person is locked and every joint the exercise needs
    has been clearly visible for 1.5 s.
 4. Live: therapist's reference clip next to the live camera, skeleton, green/red state, rep counter, hold
    timer, one debounced cue at a time.
 5. Completion: rep-by-rep verdict (reached the target? held? compensation?) and a headline for the parent;
    the record is saved for the therapist. Camera frames are not saved unless --save-video is given.

    python -m tbcv.parent plan    --clinic clinic --child aarav
    python -m tbcv.parent session --clinic clinic --child aarav --exercise arm_raise --source 0 --show --speak
    python -m tbcv.parent try     runs/demo/exercise_0/template.json --source kid.mp4 --out runs/kid

Keys in the --show window: q quit, a "I'm helping", c this cue was wrong, p pain, d distress, f fatigue,
r resume.
"""

import argparse
import json
import logging
import queue
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tbcv.assessment import assess, headline
from tbcv.clinic import Clinic, ClinicError
from tbcv.config import CVConfig, make_pose
from tbcv.feedback import EngineOutput, FrameInput, SessionEngine
from tbcv.geometry import CANONICAL_JOINTS
from tbcv.pose import PersonPose
from tbcv.render import draw_skeleton
from tbcv.template import ExerciseTemplate, approval_issues, resolve_template
from tbcv.tracker import ByteTrackLite, core_box

log = logging.getLogger("tbcv.parent")

SETUP_OK_MS = 1500  # required joints continuously visible this long before the session starts


# ------------------------------------------------------------------------------------------- template
def load_template(path: Path, overrides: dict | None = None) -> dict[str, Any]:
    """Validate a template file, apply the child's overrides, refuse it if it has blocking issues (`try` mode)."""
    base = json.loads(Path(path).read_text(encoding="utf-8"))
    tpl = resolve_template(base, overrides) if overrides else ExerciseTemplate.model_validate(base)
    issues = approval_issues(tpl)
    if issues:
        raise ValueError("template is not ready for a parent session: " + "; ".join(issues))
    return tpl.model_dump()


# ------------------------------------------------------------------------------------------- person lock
def _area(b: np.ndarray) -> float:
    return float(max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]))


def _overlap(child: np.ndarray, other: np.ndarray) -> float:
    ix = max(0.0, min(child[2], other[2]) - max(child[0], other[0]))
    iy = max(0.0, min(child[3], other[3]) - max(child[1], other[1]))
    a = _area(child)
    return ix * iy / a if a > 0 else 0.0


class PersonLock:
    """Keeps measuring the same person across frames. The first pick uses `rule` (the phone app would let the
    parent tap the child instead). If that person is lost for `relock_ms`, it re-locks onto whoever is nearest
    to where the child was last seen, never by the size rule again."""

    def __init__(self, rule: str = "largest", relock_ms: int = 1500):
        if rule not in ("largest", "smallest", "best"):
            raise ValueError("pick must be largest | smallest | best")
        self.rule, self.relock_ms = rule, relock_ms
        self.tracker = ByteTrackLite()
        self.track_id: int | None = None
        self._last_seen: int | None = None
        self._last_center: tuple[float, float] | None = None

    def _choose(self, people: list[tuple[int, PersonPose]]) -> int:
        if self._last_center is not None:  # re-lock: the person nearest to where the child was last seen
            def dist(p: tuple[int, PersonPose]) -> float:
                c = core_box(p[1])
                return float(np.hypot((c[0] + c[2]) / 2 - self._last_center[0], (c[1] + c[3]) / 2 - self._last_center[1]))
            return min(people, key=dist)[0]
        if self.rule == "best":
            return max(people, key=lambda p: p[1].score)[0]
        key = (lambda p: _area(p[1].bbox))
        return (max if self.rule == "largest" else min)(people, key=key)[0]

    def update(self, detections: list[PersonPose], t_ms: int) -> tuple[PersonPose | None, list[PersonPose]]:
        tracked = self.tracker.update(detections)
        by_id = dict(tracked)
        lost_too_long = self._last_seen is None or t_ms - self._last_seen > self.relock_ms
        if (self.track_id not in by_id) and tracked and lost_too_long:
            self.track_id = self._choose(tracked)
        child = by_id.get(self.track_id) if self.track_id is not None else None
        if child is not None:
            self._last_seen = t_ms
            c = core_box(child)
            self._last_center = ((c[0] + c[2]) / 2, (c[1] + c[3]) / 2)
        others = [p for tid, p in tracked if tid != self.track_id]
        return child, others


def joints_of(p: PersonPose | None) -> dict[str, tuple[float, float, float]]:
    if p is None:
        return {}
    return {j: (float(p.kps[i, 0]), float(p.kps[i, 1]), float(p.kp_scores[i])) for i, j in enumerate(CANONICAL_JOINTS)}


# ------------------------------------------------------------------------------------------- session
class ParentSession:
    """One exercise session: frames in, engine outputs out. `step` returns None while the camera setup check
    is still running, then the engine's output for every frame."""

    def __init__(self, template: dict[str, Any], backend: Callable[[np.ndarray], list[PersonPose]], *,
                 pick: str = "largest", assist_overlap: float = 0.25, setup_ok_ms: int = SETUP_OK_MS):
        self.template = template
        self.engine = SessionEngine(template)
        self.backend = backend
        self.lock = PersonLock(pick)
        self.assist_overlap = assist_overlap
        self.setup_ok_ms = setup_ok_ms
        self.helping = False  # parent's manual "I'm helping" toggle
        self.last_child: PersonPose | None = None
        self.last_others: list[PersonPose] = []
        self.auto_assisted = False
        # camera setup check
        self.ready = setup_ok_ms <= 0
        self.setup_missing: list[str] = []
        self.setup_progress = 0.0
        self._ok_since: int | None = None
        self.setup_ms: int | None = 0 if self.ready else None
        self._t0: int | None = None
        # parent feedback
        self.last_cue: dict[str, Any] | None = None
        self.cue_reports: list[dict[str, Any]] = []

    def _check_setup(self, t_ms: int) -> None:
        vis = self.engine.visibility_min
        if self.last_child is None:
            self.setup_missing = ["no person found"]
        else:
            j = joints_of(self.last_child)
            self.setup_missing = [n for n in self.engine.required_joints if j.get(n, (0, 0, 0))[2] < vis]
        if self.setup_missing:
            self._ok_since, self.setup_progress = None, 0.0
            return
        self._ok_since = t_ms if self._ok_since is None else self._ok_since
        self.setup_progress = min(1.0, (t_ms - self._ok_since) / self.setup_ok_ms)
        if t_ms - self._ok_since >= self.setup_ok_ms:
            self.ready = True
            self.setup_ms = t_ms - (self._t0 or 0)

    def step(self, frame: np.ndarray, t_ms: int) -> EngineOutput | None:
        self._t0 = t_ms if self._t0 is None else self._t0
        people = self.backend(frame, t_ms / 1000) if getattr(self.backend, "takes_time", False) else self.backend(frame)
        child, others = self.lock.update(people, t_ms)
        self.last_child, self.last_others = child, others
        self.auto_assisted = child is not None and any(_overlap(child.bbox, o.bbox) > self.assist_overlap
                                                       for o in others)
        if not self.ready:
            self._check_setup(t_ms)
            return None
        out = self.engine.update(FrameInput(t_ms, joints_of(child), self.helping or self.auto_assisted))
        if out.cue:
            self.last_cue = {"t_ms": t_ms, "cue_key": out.cue.key, "trigger": out.cue.trigger}
        return out

    def safety(self, kind: str, t_ms: int) -> EngineOutput:
        return self.engine.report_safety(kind, t_ms)

    def resume(self, t_ms: int) -> EngineOutput:
        return self.engine.resume(t_ms)

    def report_cue(self, t_ms: int, note: str = "") -> dict[str, Any] | None:
        """Parent says the last cue was wrong. Sent to the therapist with the session."""
        if self.last_cue is None:
            return None
        rep = {**self.last_cue, "reported_at_ms": t_ms, "note": note}
        self.cue_reports.append(rep)
        return rep

    def record(self) -> dict[str, Any]:
        """What the app would sync: reps, events, summary, setup and cue reports. No frames, no keypoints."""
        rec = {"template_name": self.template["name"], "summary": self.engine.summary(),
               "reps": self.engine.reps_as_dicts(), "events": [asdict(e) for e in self.engine.events],
               "setup_passed": self.ready, "setup_ms": self.setup_ms, "cue_reports": list(self.cue_reports)}
        rec["assessment"] = assess(self.template, rec)
        return rec


# ------------------------------------------------------------------------------------------- screen
GREEN, AMBER, RED, WHITE, GREY = (60, 200, 60), (0, 190, 255), (40, 40, 230), (255, 255, 255), (120, 120, 120)


def _text(img, line, org, scale=0.65, color=WHITE, thick=2):
    cv2.putText(img, line, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def state_color(out: EngineOutput | None, correcting: bool) -> tuple[int, int, int]:
    if out is None or out.status in ("uncertain", "paused_safety"):
        return AMBER
    if out.status == "stopped" or correcting:
        return RED
    if out.phase in ("at_target", "holding") or out.status == "complete":
        return GREEN
    return WHITE


def draw_setup(frame: np.ndarray, s: ParentSession, min_score: float) -> np.ndarray:
    img = frame
    if s.last_child is not None:
        img = draw_skeleton(img, s.last_child.kps, s.last_child.kp_scores, min_score, AMBER)
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w, 118), (0, 0, 0), -1)
    _text(img, "Camera setup", (12, 32), 0.9)
    if s.setup_missing == ["no person found"]:
        _text(img, "No one in view. Place the phone so the child is in the middle.", (12, 66))
    elif s.setup_missing:
        names = ", ".join(n.replace("_", " ") for n in s.setup_missing[:4])
        _text(img, "Step back so the whole body is visible.", (12, 66))
        _text(img, f"Not visible: {names}", (12, 98), 0.6, AMBER)
    else:
        _text(img, "Good - hold still...", (12, 66), 0.7, GREEN)
        cv2.rectangle(img, (12, 84), (12 + int(300 * s.setup_progress), 100), GREEN, -1)
        cv2.rectangle(img, (12, 84), (312, 100), WHITE, 1)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), AMBER, 8)
    return img


def draw_hud(frame: np.ndarray, s: ParentSession, out: EngineOutput, cue_text: str | None, lang: str,
             min_score: float, correcting: bool = False) -> np.ndarray:
    img = frame
    color = state_color(out, correcting)
    for o in s.last_others:
        img = draw_skeleton(img, o.kps, o.kp_scores, min_score, GREY)
    if s.last_child is not None:
        img = draw_skeleton(img, s.last_child.kps, s.last_child.kp_scores, min_score, color)
    h, w = img.shape[:2]
    p = s.engine.primary
    val = "--" if out.value is None else f"{out.value:.0f}"
    lines = [
        f"{s.template['name'].get(lang) or next(iter(s.template['name'].values()))}",
        f"Reps {out.reps_completed_in_set}/{out.rep_target}   Set {out.set_index + 1}/{out.sets}",
        f"{p['feature'].replace('_', ' ')}: {val}  (target {p.get('target', '-')})",
        f"{out.status}  {out.phase.replace('_', ' ')}",
    ]
    if out.hold_target_ms:
        lines.append(f"Hold {out.hold_ms / 1000:.1f}/{out.hold_target_ms / 1000:.1f}s")
    if s.helping or s.auto_assisted:
        lines.append("Helping" + (" (overlap)" if s.auto_assisted else ""))
    cv2.rectangle(img, (0, 0), (min(w, 520), 28 * len(lines) + 12), (0, 0, 0), -1)
    for k, line in enumerate(lines):
        _text(img, line, (10, 28 * (k + 1)), 0.75 if k == 1 else 0.6)
    if out.hold_target_ms and out.phase == "at_target":
        frac = min(1.0, out.hold_ms / out.hold_target_ms)
        cv2.ellipse(img, (w - 70, 70), (45, 45), -90, 0, int(360 * frac), GREEN, 10, cv2.LINE_AA)
    if cue_text:
        cv2.rectangle(img, (0, h - 54), (w, h), (40, 40, 40), -1)
        _text(img, cue_text, (12, h - 18), 0.8)
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, 8)
    return img


def draw_completion(frame: np.ndarray, a: dict[str, Any]) -> np.ndarray:
    img = (frame * 0.35).astype(np.uint8)
    h, w = img.shape[:2]
    _text(img, "Session complete" if a["completed"] else "Session ended", (30, 60), 1.2, GREEN, 3)
    _text(img, headline(a), (30, 110), 0.8)
    y = 160
    for r in a["reps"][:12]:
        mark, col = ("OK", GREEN) if r["correct"] else ("--", AMBER)
        detail = "; ".join(r["details"]) if r["details"] else f"peak {r['peak_value']:.0f}" if r["peak_value"] else ""
        _text(img, f"{mark}  set {r['set']} rep {r['rep']}  {detail}", (40, y), 0.6, col)
        y += 30
    return img


class RefPlayer:
    """Loops the therapist's reference clip next to the live view (the child copies it)."""

    def __init__(self, path: str | None):
        self.cap = cv2.VideoCapture(path) if path else None
        if self.cap is not None and not self.cap.isOpened():
            self.cap = None
        self.fps = (self.cap.get(cv2.CAP_PROP_FPS) or 25.0) if self.cap is not None else 25.0
        self.n = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) if self.cap is not None else 0
        self.idx = 0
        self.last: np.ndarray | None = None

    def frame(self, height: int, t_ms: int) -> np.ndarray | None:
        """The clip frame for session time t_ms, played in real time and looped."""
        if self.cap is None or self.n <= 0:
            return None
        target = int(t_ms / 1000 * self.fps) % self.n
        if target < self.idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.idx = 0
        while self.idx < target:  # skip ahead without decoding to an image
            self.cap.grab()
            self.idx += 1
        ok, f = self.cap.read()
        self.idx += 1
        if ok:
            scale = height / f.shape[0]
            self.last = cv2.resize(f, (max(1, int(f.shape[1] * scale)), height))
            _text(self.last, "Therapist", (10, height - 16), 0.7)
        return self.last

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()


def compose(live: np.ndarray, ref: np.ndarray | None) -> np.ndarray:
    return live if ref is None else np.hstack([ref, live])


# ------------------------------------------------------------------------------------------- speech
class Speaker:
    """Best-effort offline TTS (pyttsx3) on a background thread; silently disabled if unavailable."""

    def __init__(self):
        self.q: queue.Queue[str] = queue.Queue()
        try:
            import pyttsx3  # noqa: F401
        except ImportError:
            log.warning("pyttsx3 not installed: cues are shown on screen only")
            self.q = None  # type: ignore[assignment]
            return
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        import pyttsx3

        eng = pyttsx3.init()
        while True:
            eng.say(self.q.get())
            eng.runAndWait()

    def say(self, text: str) -> None:
        if self.q is not None and self.q.empty():  # never queue up stale cues
            self.q.put(text)


# ------------------------------------------------------------------------------------------- frame source
def _step(fps: float, target_fps: float, live: bool) -> int:
    return 1 if live else max(1, round(fps / target_fps))


def output_fps(source: str, target_fps: float) -> float:
    """Frame rate of the processed stream (what the overlay video should be written at)."""
    if source.isdigit():
        return target_fps
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return fps / _step(fps, target_fps, False)


class LatestFrame:
    """Reads the camera in its own thread and keeps only the newest frame. Without this, a model slower than
    the camera leaves frames queued in the driver and the picture falls further and further behind."""

    def __init__(self, cap: cv2.VideoCapture):
        import threading

        self.cap, self.frame, self.n, self.ok = cap, None, 0, True
        self._cv = threading.Condition()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while self.ok:
            ok, f = self.cap.read()
            with self._cv:
                if not ok:
                    self.ok = False
                else:
                    self.frame, self.n = f, self.n + 1
                self._cv.notify_all()

    def read(self, last_n: int) -> tuple[int, np.ndarray | None]:
        """Wait for a frame newer than last_n; return (its number, frame) or (n, None) when the camera stops."""
        with self._cv:
            self._cv.wait_for(lambda: self.n > last_n or not self.ok, timeout=2.0)
            return self.n, (self.frame if self.n > last_n else None)

    def stop(self) -> None:
        self.ok = False
        self._t.join(timeout=1.0)


def frames(source: str, target_fps: float, max_seconds: float | None) -> Iterator[tuple[int, np.ndarray]]:
    live = source.isdigit()
    if live:
        yield from _camera_frames(int(source), max_seconds)
        return
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise OSError(f"cannot open video source {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = _step(fps, target_fps, live)
    t0, i = time.monotonic(), 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = int((time.monotonic() - t0) * 1000) if live else int(i * 1000 / fps)
            i += 1
            if max_seconds is not None and t_ms > max_seconds * 1000:
                break
            if not live and (i - 1) % step:
                continue
            yield t_ms, frame
    finally:
        cap.release()


def _camera_frames(index: int, max_seconds: float | None) -> Iterator[tuple[int, np.ndarray]]:
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise OSError(f"cannot open camera {index}")
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    reader, n, t0 = LatestFrame(cap), 0, time.monotonic()
    try:
        while True:
            n, frame = reader.read(n)
            if frame is None:
                break
            t_ms = int((time.monotonic() - t0) * 1000)
            if max_seconds is not None and t_ms > max_seconds * 1000:
                break
            yield t_ms, frame
    finally:
        reader.stop()
        cap.release()


def run(template: dict[str, Any], source: str, *, cfg: CVConfig | None = None, backend=None,
        video_out: Path | None = None, show: bool = False, speak: bool = False, lang: str = "en",
        pick: str = "largest", max_seconds: float | None = None, reference_clip: str | None = None,
        setup_ok_ms: int = SETUP_OK_MS) -> dict[str, Any]:
    """Run one session and return its record (with the rep-by-rep assessment). Writes nothing except the
    optional overlay video."""
    cfg = cfg or CVConfig()
    backend = backend or make_pose(cfg, cfg.live_backend, smooth=True)
    log.info("pose model: %s", getattr(backend, "name", type(backend).__name__))
    s = ParentSession(template, backend, pick=pick, assist_overlap=cfg.assist_overlap, setup_ok_ms=setup_ok_ms)
    speaker = Speaker() if speak else None
    started = datetime.now(UTC).isoformat(timespec="seconds")
    ref = RefPlayer(reference_clip)
    last_img: np.ndarray | None = None
    try:
        last_img = _loop(s, source, cfg, max_seconds, show, video_out, speaker, lang, ref)
    except KeyboardInterrupt:
        log.info("stopped by user")
    finally:
        ref.release()
    rec = s.record()
    rec["started_at"], rec["ended_at"] = started, datetime.now(UTC).isoformat(timespec="seconds")
    if show:
        if last_img is not None:
            cv2.imshow("TheraBuddy parent session", draw_completion(last_img, rec["assessment"]))
            cv2.waitKey(6000)
        cv2.destroyAllWindows()
    return rec


def _loop(s: ParentSession, source: str, cfg: CVConfig, max_seconds, show: bool, video_out: Path | None,
          speaker, lang: str, ref: RefPlayer) -> np.ndarray | None:
    writer = None
    cue_text, cue_until, correcting_until = None, 0, 0
    img = None
    fps_ema, last_tick, last_log = 0.0, None, 0
    try:
        for t_ms, frame in frames(source, cfg.pose_fps, max_seconds):
            out = s.step(frame, t_ms)
            now = time.perf_counter()
            if last_tick is not None:  # processing speed: frames per second through pose + engine
                inst = 1.0 / max(now - last_tick, 1e-6)
                fps_ema = inst if fps_ema == 0 else 0.9 * fps_ema + 0.1 * inst
            last_tick = now
            if t_ms - last_log >= 5000 and fps_ema:
                log.info("%6.1fs  %.0f frames/s", t_ms / 1000, fps_ema)
                last_log = t_ms
            for o in _handle_keys(s, t_ms) if show else []:
                out = o
            if out is None:  # camera setup check still running
                live = draw_setup(frame, s, cfg.keypoint_min_score)
            else:
                if out.cue:
                    cue_text = out.cue.text.get(lang) or next(iter(out.cue.text.values()), out.cue.key)
                    cue_until = t_ms + 3000
                    if out.cue.trigger.startswith("correction"):
                        correcting_until = t_ms + 2000
                    log.info("%6.1fs  cue %-24s %s", t_ms / 1000, out.cue.trigger, cue_text)
                    if speaker:
                        speaker.say(cue_text)
                live = draw_hud(frame, s, out, cue_text if t_ms < cue_until else None, lang,
                                cfg.keypoint_min_score, correcting=t_ms < correcting_until)
            if fps_ema and source.isdigit():
                _text(live, f"{fps_ema:.0f} fps", (live.shape[1] - 90, live.shape[0] - 14), 0.5, GREY, 1)
            img = compose(live, ref.frame(live.shape[0], t_ms))
            if video_out:
                if writer is None:
                    video_out.parent.mkdir(parents=True, exist_ok=True)
                    h, w = img.shape[:2]
                    writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"),
                                             output_fps(source, cfg.pose_fps), (w, h))
                writer.write(img)
            if show:
                cv2.imshow("TheraBuddy parent session", img)
            if s.engine.status in ("complete", "stopped") and t_ms > cue_until:  # let the last cue show
                break
    finally:
        if writer is not None:
            writer.release()
            from tbcv.video import to_h264

            to_h264(video_out)
    return img


def _handle_keys(s: ParentSession, t_ms: int) -> list[EngineOutput]:
    k = cv2.waitKey(1) & 0xFF
    if k == ord("q"):
        raise KeyboardInterrupt
    if k == ord("a"):
        s.helping = not s.helping
    if k == ord("c"):
        rep = s.report_cue(t_ms)
        log.info("reported cue as wrong: %s", rep and rep["cue_key"])
    if not s.ready:
        return []
    if k in (ord("p"), ord("f"), ord("d")):
        return [s.safety({ord("p"): "pain", ord("f"): "fatigue", ord("d"): "distress"}[k], t_ms)]
    if k == ord("r"):
        return [s.resume(t_ms)]
    return []


# ------------------------------------------------------------------------------------------- printing
def print_assessment(a: dict[str, Any]) -> None:
    print(f"\n{a['exercise']}: {headline(a)}")
    tgt = f"target {a['target']} deg +/- {a['tolerance']} deg" if a.get("target") is not None else ""
    hold = f", hold {a['hold_seconds']}s" if a.get("hold_seconds") else ""
    print(f"  {a['feature'].replace('_', ' ')} {tgt}{hold}; {a['reps_correct']}/{a['reps_attempted']} correct, "
          f"target {a['reps_target']} reps, completed: {a['completed']}")
    for r in a["reps"]:
        peak = f"peak {r['peak_value']:.0f} deg" if r["peak_value"] is not None else ""
        extra = ("  <- " + "; ".join(r["details"])) if r["details"] else ""
        print(f"    {'OK' if r['correct'] else '--'} set {r['set']} rep {r['rep']}: {peak}, held {r['hold_s']}s"
              f"{' (helped)' if r['assisted'] else ''}{extra}")
    for f in a["flags"]:
        print(f"  flagged for the therapist: {f}")


# ------------------------------------------------------------------------------------------- CLI
def _cfg(args) -> CVConfig:
    cfg = CVConfig()
    if args.backend:
        cfg.live_backend = args.backend
    if args.device:
        cfg.device = args.device
    return cfg


def _live_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--source", default="0", help="webcam index (0) or a video file")
    p.add_argument("--show", action="store_true", help="open the session window")
    p.add_argument("--speak", action="store_true", help="speak cues with offline TTS (pyttsx3)")
    p.add_argument("--lang", default="en")
    p.add_argument("--pick", default="largest", choices=["largest", "smallest", "best"],
                   help="which person to lock onto when several are visible")
    p.add_argument("--backend", choices=["realtime", "rtmo", "rtmpose", "mediapipe"],
                   help="pose model (default realtime: RTMO finds the child, RTMPose follows them every frame; "
                        "mediapipe needs TB_MEDIAPIPE_MODEL_PATH, e.g. models/pose_landmarker_full.task)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], help="default auto: GPU when available")
    p.add_argument("--max-seconds", type=float)


def cmd_plan(clinic: Clinic, child: str) -> None:
    plan = clinic.active_plan(child)
    if not plan:
        print(f"{child} has no prescribed exercises yet.")
        return
    print(f"Plan for {child}:")
    for item in plan:
        t = item["template"]
        reps = f"{t['rep_target']} reps x {t['sets']}" if t.get("rep_target") else ""
        state = "due" if item["due"] else "done for this week"
        print(f"  {item['exercise_id']} (v{item['version']}): {t['name'].get('en')} - {reps}, "
              f"{item['sessions_this_week']}/{item['per_week']} this week [{state}]")
        if item["notes"]:
            print(f"      therapist: {item['notes']}")


def exercise_detail(item: dict[str, Any], lang: str) -> None:
    t = item["template"]
    pick = lambda d: d.get(lang) or d.get("en") or next(iter(d.values()), "")  # noqa: E731
    print(f"\n== {pick(t['name'])} (approved by {item['approval']['approved_by']}, v{item['version']}) ==")
    if t.get("instructions"):
        print(f"  {pick(t['instructions'])}")
    print(f"  camera: {t['camera_view'].replace('_', ' ')}, {t['framing'].replace('_', ' ')}; "
          f"{t.get('rep_target')} reps x {t['sets']} set(s)")
    if t["assistance"].get("level") not in (None, "none"):
        print(f"  helping: {t['assistance']['level']} {pick(t['assistance'].get('notes') or {})}")
    if t["safety"].get("notes"):
        print(f"  safety: {pick(t['safety']['notes'])}")
    print("  stop at once if your child has pain (press p).")
    if item["notes"]:
        print(f"  therapist note: {item['notes']}")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tbcv.parent", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="{plan,session,try}")
    p = sub.add_parser("plan", help="show the child's prescribed exercises")
    p.add_argument("--clinic", type=Path, default=Path("clinic"))
    p.add_argument("--child", required=True)
    s = sub.add_parser("session", help="the child does a prescribed exercise; results go to the therapist")
    s.add_argument("--clinic", type=Path, default=Path("clinic"))
    s.add_argument("--child", required=True)
    s.add_argument("--exercise", required=True)
    s.add_argument("--save-video", type=Path, help="also save the overlay video here (off by default: privacy)")
    _live_options(s)
    t = sub.add_parser("try", help="test a template file directly, without the clinic hand-off")
    t.add_argument("template", type=Path)
    t.add_argument("--overrides", type=Path, help="child-specific overrides JSON (targets, reps, assistance)")
    t.add_argument("--out", type=Path, help="write session.mp4 (overlay) and session.json here")
    _live_options(t)
    if not (argv if argv is not None else sys.argv[1:]):
        ap.print_help()
        return 0
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    try:
        if args.cmd == "plan":
            cmd_plan(Clinic(args.clinic), args.child)
            return 0
        if args.cmd == "session":
            clinic = Clinic(args.clinic)
            item = clinic.prescription(args.child, args.exercise)
            exercise_detail(item, args.lang)
            rec = run(item["template"], args.source, cfg=_cfg(args), video_out=args.save_video, show=args.show,
                      speak=args.speak, lang=args.lang, pick=args.pick, max_seconds=args.max_seconds,
                      reference_clip=item["reference_clip"])
            rec.update({"session_id": "ses_" + uuid.uuid4().hex[:16], "child_id": args.child,
                        "prescription_id": item["prescription_id"], "exercise_id": item["exercise_id"],
                        "version": item["version"], "source": "camera" if args.source.isdigit() else "video"})
            path = clinic.save_session(args.child, rec)
            print_assessment(rec["assessment"])
            print(f"\nSaved for the therapist: {path}")
            return 0
        ov = json.loads(args.overrides.read_text(encoding="utf-8")) if args.overrides else None
        tpl = load_template(args.template, ov)
        rec = run(tpl, args.source, cfg=_cfg(args), video_out=args.out / "session.mp4" if args.out else None,
                  show=args.show, speak=args.speak, lang=args.lang, pick=args.pick, max_seconds=args.max_seconds)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            (args.out / "session.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
        print_assessment(rec["assessment"])
        return 0
    except (ClinicError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
