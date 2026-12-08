"""Parent portal: the child does the exercises the therapist prescribed (local only, no cloud).

    python tools/parent_server.py            then open http://localhost:8766

Reads the same clinic/ folder the therapist portal writes to: the child's active plan (approved exercise +
child-specific targets), the therapist's reference clip and notes. A session runs the real-time pose model on
this computer's webcam (or a test video from dataset/), streams the picture with the skeleton to the page,
counts and checks each rep, and saves the result to clinic/children/<child>/sessions/ for the therapist.
Camera frames are never saved.
"""

import json
import logging
import queue
import re
import sys
import threading
import time
import uuid
from datetime import UTC, date, datetime, timedelta
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tbcv.assessment import headline  # noqa: E402
from tbcv.clinic import Clinic, ClinicError  # noqa: E402
from tbcv.config import CVConfig, make_pose  # noqa: E402
from tbcv.feedback import FORCED_TRIGGERS  # noqa: E402
from tbcv.parent import AMBER, ParentSession, frames, state_color  # noqa: E402
from tbcv.render import draw_skeleton  # noqa: E402
from tbcv.voice import build_cue_audio  # noqa: E402

log = logging.getLogger("tbcv.parent_portal")
CLINIC = Clinic(ROOT / "clinic")
PAGE = Path(__file__).with_name("parent_portal.html")
DATASET = ROOT / "dataset"
LANG = "en"
VOICE_FILE = re.compile(r"/clinic/voice/[a-z]{2,3}/(system|beep)_[0-9a-f]{20}\.wav")


def _t(d: dict | None) -> str:
    d = d or {}
    return d.get(LANG) or d.get("en") or next(iter(d.values()), "")


def _url(path: Path | str | None) -> str | None:
    if not path:
        return None
    p = Path(path).resolve()
    try:
        return "/" + str(p.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------- plan views
def children() -> list[dict]:
    out = []
    for d in sorted((ROOT / "clinic" / "children").glob("*")):
        if not (d / "plan.json").exists():
            continue
        try:
            plan = CLINIC.active_plan(d.name)
        except ClinicError:
            plan = []
        out.append({"id": d.name, "name": d.name.replace("_", " ").title(), "exercises": len(plan),
                    "due": sum(1 for p in plan if p["due"])})
    return out


def plan_view(child: str) -> list[dict]:
    out = []
    for item in CLINIC.active_plan(child):
        t = item["template"]
        rule = next(r for r in t["rules"] if r["type"] in ("rep_rom", "hold"))
        vdir = Path(item["reference_clip"]).parent if item["reference_clip"] else (
            ROOT / "clinic" / "exercises" / item["exercise_id"] / f"v{item['version']}")
        out.append({
            "exercise_id": item["exercise_id"], "prescription_id": item["prescription_id"],
            "version": item["version"], "name": _t(t["name"])[:1].upper() + _t(t["name"])[1:], "instructions": _t(t.get("instructions")),
            "reps": t.get("rep_target"), "sets": t.get("sets"), "per_week": item["per_week"],
            "done_this_week": item["sessions_this_week"], "due": item["due"], "notes": item.get("notes", ""),
            "approved_by": item["approval"]["approved_by"], "prescribed_by": item.get("prescribed_by", ""),
            "camera": t["camera_view"].replace("_", " "), "framing": t["framing"].replace("_", " "),
            "help_level": (t.get("assistance") or {}).get("level", "none"),
            "help_notes": _t((t.get("assistance") or {}).get("notes")),
            "safety": _t(t["safety"].get("notes")), "stop_instruction": _t(t["safety"].get("stop_instruction")),
            "pause_instruction": _t(t["safety"].get("pause_instruction")),
            "feature": rule["feature"].replace("_", " "), "target": rule.get("target"),
            "tolerance": rule.get("tolerance"), "hold": rule.get("hold_seconds") or 0,
            "reference": _url(item["reference_clip"]),
            "postures": [_url(vdir / p) for p in t.get("key_posture_media_ids", []) if (vdir / p).exists()],
        })
    return out


def history(child: str) -> dict:
    sessions = CLINIC.sessions(child)
    week_start = date.today() - timedelta(days=date.today().weekday())
    rows = []
    for s in reversed(sessions):
        a = s.get("assessment") or {}
        rows.append({"session_id": s["session_id"], "started_at": s["started_at"], "exercise": a.get("exercise"),
                     "exercise_id": s.get("exercise_id"), "headline": headline(a) if a else "",
                     "correct": a.get("reps_correct", 0), "attempted": a.get("reps_attempted", 0),
                     "target": a.get("reps_target", 0), "completed": a.get("completed", False),
                     "safety": s["summary"].get("safety_reports", []), "source": s.get("source")})
    return {"sessions": rows, "this_week": sum(1 for s in sessions
                                                 if date.fromisoformat(s["started_at"][:10]) >= week_start)}


def sources() -> list[dict]:
    out = [{"id": "0", "label": "Webcam (this computer)"}]
    for f in sorted(DATASET.glob("*.mp4")):
        out.append({"id": "dataset/" + f.name, "label": "Test video: " + f.stem[3:].replace("_", " ")})
    for f in sorted((ROOT / "samples").glob("*.mp4")):
        out.append({"id": "samples/" + f.name, "label": "Test video: " + f.stem.replace("_", " ")})
    return out


# ------------------------------------------------------------------------------------------- voice
def voice_urls(template: dict) -> dict[str, str]:
    """Cue key -> audio URL. A voice problem must never stop a session: the cues are still shown as text."""
    try:
        files = build_cue_audio(template, ROOT / "clinic" / "voice", LANG)
    except Exception:  # noqa: BLE001
        log.exception("no voice for this session")
        return {}
    return {key: _url(path) for key, path in files.items()}


# ------------------------------------------------------------------------------------------- live session
class Runner:
    """One live session on a background thread. The page reads `state()` and the MJPEG stream and sends
    controls; the frames never leave this computer and are not saved."""

    _backend = None
    _backend_lock = threading.Lock()
    realtime = True  # play test videos at their real speed, like a camera (tests turn this off)

    def __init__(self, child: str, exercise: str, source: str):
        self.item = CLINIC.prescription(child, exercise)
        self.child, self.source = child, source
        self.cfg = CVConfig()
        self.controls: queue.Queue = queue.Queue()
        self.jpeg: bytes | None = None
        self.jpeg_n = 0
        self.cv = threading.Condition()
        self.st: dict = {"phase": "loading", "message": "Starting the camera and the pose model..."}
        self.result: dict | None = None
        self.stop_flag = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    @classmethod
    def backend(cls, cfg: CVConfig):
        with cls._backend_lock:  # loading the model takes a few seconds: keep it for the next session
            if cls._backend is None:
                cls._backend = make_pose(cfg, cfg.live_backend, smooth=True)
                log.info("pose model: %s", getattr(cls._backend, "name", type(cls._backend).__name__))
            if hasattr(cls._backend, "reset"):
                cls._backend.reset()
            return cls._backend

    def state(self) -> dict:
        return {**self.st, "result": self.result}

    def control(self, action: str) -> None:
        if action == "stop":
            self.stop_flag = True
        self.controls.put(action)

    def _publish(self, img: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.cv:
                self.jpeg, self.jpeg_n = buf.tobytes(), self.jpeg_n + 1
                self.cv.notify_all()

    def _run(self) -> None:
        tpl = self.item["template"]
        started = datetime.now(UTC).isoformat(timespec="seconds")
        try:
            s = ParentSession(tpl, self.backend(self.cfg), assist_overlap=self.cfg.assist_overlap)
        except Exception as e:  # noqa: BLE001
            self.st = {"phase": "error", "message": f"Could not start the pose model: {e}"}
            return
        audio = voice_urls(tpl)
        spoken = {"audio": None, "audio_id": 0, "audio_urgent": False}  # the page plays each new audio_id once
        live = self.source.isdigit()
        src = self.source if live else str(ROOT / self.source)
        cue_text, cue_until, correcting_until = None, 0, 0
        fps, last = 0.0, None
        wall0 = time.monotonic()
        try:
            for t_ms, frame in frames(src, self.cfg.pose_fps, None):
                if not live and self.realtime:
                    lag = t_ms / 1000 - (time.monotonic() - wall0)
                    if lag > 0:
                        time.sleep(lag)
                out = s.step(frame, t_ms)
                while not self.controls.empty():
                    a = self.controls.get_nowait()
                    if a == "help":
                        s.helping = not s.helping
                    elif a == "cue_wrong":
                        s.report_cue(t_ms, "reported in the parent portal")
                    elif a in ("pain", "fatigue", "distress") and s.ready:
                        out = s.safety(a, t_ms)
                    elif a == "resume" and s.ready:
                        out = s.resume(t_ms)
                if self.stop_flag:
                    break
                now = time.perf_counter()
                if last is not None:
                    inst = 1.0 / max(now - last, 1e-6)
                    fps = inst if not fps else 0.9 * fps + 0.1 * inst
                last = now
                min_s = self.cfg.keypoint_min_score
                img = frame.copy()
                for o in s.last_others:
                    img = draw_skeleton(img, o.kps, o.kp_scores, min_s, (120, 120, 120))
                if out is None:
                    color = AMBER
                    self.st = {"phase": "setup", "missing": [m.replace("_", " ") for m in s.setup_missing],
                               "progress": round(s.setup_progress, 2), "fps": round(fps)}
                else:
                    if out.cue:
                        cue_text = _t(out.cue.text) or out.cue.key
                        cue_until = t_ms + 3000
                        spoken = {"audio": audio.get(out.cue.key), "audio_id": spoken["audio_id"] + 1,
                                  "audio_urgent": out.cue.trigger in FORCED_TRIGGERS}
                        if out.cue.trigger.startswith("correction"):
                            correcting_until = t_ms + 2000
                    color = state_color(out, t_ms < correcting_until)
                    self.st = {
                        "phase": "live", "status": out.status, "step": out.phase.replace("_", " "),
                        "value": None if out.value is None else round(out.value), "reps": out.reps_completed_in_set,
                        "rep_target": out.rep_target, "set": out.set_index + 1, "sets": out.sets,
                        "hold_ms": out.hold_ms, "hold_target_ms": out.hold_target_ms,
                        "cue": cue_text if t_ms < cue_until else None, "correcting": t_ms < correcting_until,
                        "helping": s.helping, "auto_helping": s.auto_assisted, "fps": round(fps),
                        "t": round(t_ms / 1000), "reports": len(s.cue_reports), **spoken,
                    }
                if s.last_child is not None:
                    img = draw_skeleton(img, s.last_child.kps, s.last_child.kp_scores, min_s, color)
                h, w = img.shape[:2]
                cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, max(6, w // 120))
                self._publish(img)
                if s.engine.status in ("complete", "stopped") and t_ms > cue_until:
                    break
        except OSError as e:
            self.st = {"phase": "error", "message": str(e)}
            return
        except Exception as e:  # noqa: BLE001
            log.exception("session failed")
            self.st = {"phase": "error", "message": f"The session stopped: {e}"}
            return
        rec = s.record()
        rec["started_at"], rec["ended_at"] = started, datetime.now(UTC).isoformat(timespec="seconds")
        rec.update({"session_id": "ses_" + uuid.uuid4().hex[:16], "child_id": self.child,
                    "prescription_id": self.item["prescription_id"], "exercise_id": self.item["exercise_id"],
                    "version": self.item["version"], "source": "camera" if live else "video",
                    "app": "parent_portal"})
        saved = None
        if s.ready:  # nothing to tell the therapist if the camera setup never passed
            saved = CLINIC.save_session(self.child, rec)
        a = rec["assessment"]
        self.result = {"headline": headline(a), "assessment": a, "saved": bool(saved),
                       "session_id": rec["session_id"], "safety": rec["summary"].get("safety_reports", []),
                       "stopped_by_parent": self.stop_flag, "setup_passed": s.ready}
        self.st = {"phase": "done"}
        with self.cv:
            self.cv.notify_all()


SESSION: dict[str, Runner | None] = {"current": None}


# ------------------------------------------------------------------------------------------- http
class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}") if 0 < n < 100_000 else {}

    def _stream(self):
        r = SESSION["current"]
        if r is None:
            return self._json({"error": "no session"}, 404)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        n = 0
        try:
            while SESSION["current"] is r:
                with r.cv:
                    r.cv.wait_for(lambda: r.jpeg_n > n or r.st.get("phase") in ("done", "error"), timeout=2.0)
                    jpg, n = r.jpeg, r.jpeg_n
                if jpg is not None:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
                if r.st.get("phase") in ("done", "error"):
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        u = urlparse(self.path)
        path, q = u.path, parse_qs(u.query)
        try:
            if path in ("/", "/index.html"):
                body = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                return self.wfile.write(body)
            if path == "/api/children":
                return self._json(children())
            if path == "/api/sources":
                return self._json(sources())
            m = re.fullmatch(r"/api/(plan|history)/([a-z0-9_-]{2,64})", path)
            if m:
                return self._json(plan_view(m[2]) if m[1] == "plan" else history(m[2]))
            if path == "/api/session":
                r = SESSION["current"]
                return self._json(r.state() if r else {"phase": "idle"})
            if path == "/stream.mjpg":
                return self._stream()
        except ClinicError as e:
            return self._json({"error": str(e)}, 400)
        # media only: the approved exercises' clips and pictures, the cue audio and the test videos. Never the
        # children's data.
        if path.startswith("/clinic/exercises/") or path.startswith("/dataset/") or VOICE_FILE.fullmatch(path):
            return super().do_GET()
        return self._json({"error": "not found"}, 404)

    def do_POST(self):
        b = self._body()
        try:
            if self.path == "/api/session/start":
                cur = SESSION["current"]
                if cur and cur.st.get("phase") in ("loading", "setup", "live"):
                    return self._json({"error": "a session is already running"}, 409)
                source = str(b.get("source", "0"))
                if not (source.isdigit() or (source in {x["id"] for x in sources()})):
                    return self._json({"error": "unknown camera or video"}, 400)
                SESSION["current"] = Runner(b.get("child", ""), b.get("exercise", ""), source)
                return self._json({"ok": True})
            if self.path == "/api/session/control":
                r = SESSION["current"]
                if r is None:
                    return self._json({"error": "no session"}, 404)
                r.control(str(b.get("action", "")))
                return self._json({"ok": True})
        except ClinicError as e:
            return self._json({"error": str(e)}, 400)
        return self._json({"error": "not found"}, 404)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
    print(f"Parent portal: http://localhost:{port}   (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
