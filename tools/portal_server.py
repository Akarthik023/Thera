"""Therapist portal with real analysis of uploaded videos (local only, no cloud).

    python tools/portal_server.py            then open http://localhost:8765

Upload a video in the page: the server saves it under uploads/, runs `python -m tbcv.therapist analyze` on it
into runs/upload_<time>/, streams the pipeline's log to the page, and the page then shows that run's own
template, chart, postures and review video.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_portal import ROOT, build_data, render  # noqa: E402

sys.path.insert(0, str(ROOT))
from tbcv.clinic import Clinic, ClinicError  # noqa: E402
from tbcv.template import ExerciseTemplate  # noqa: E402
from tbcv.voice import VoiceError, audio_for  # noqa: E402

CLINIC = Clinic(ROOT / "clinic")

DEFAULT_RUN = ROOT / "runs" / "meeting"
JOBS: dict[str, dict] = {}


def run_job(job_id: str, video: Path, out: Path, fps: int, hint: str = "") -> None:
    job = JOBS[job_id]
    extra = ["--hint", hint] if hint else []
    cmd = [sys.executable, "-u", "-m", "tbcv.therapist", "analyze", str(video), "--out", str(out), "--fps", str(fps),
           *extra]
    job["cmd"] = " ".join(["python", "-m", "tbcv.therapist", "analyze", str(video.relative_to(ROOT)),
                           "--out", str(out.relative_to(ROOT)), "--fps", str(fps)]).replace("\\", "/") + (
        f' --hint "{hint}"' if hint else "")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", env=env)
    for line in p.stdout:
        line = line.rstrip()
        if line:
            job["log"].append(line)
    p.wait()
    if p.returncode != 0 and (out / "people.json").exists() and any("not a one-person video" in l for l in job["log"]):
        # Several people: measure the main one (the portal has no person-picking step): among those on screen
        # nearly as long as anyone, the biggest, i.e. the one nearest the camera, not a reflection or passer-by.
        people = json.loads((out / "people.json").read_text(encoding="utf-8"))["people"]
        top = max(q.get("coverage", 0) for q in people)
        best = max((q for q in people if q.get("coverage", 0) >= 0.8 * top),
                   key=lambda q: (q.get("median_height_px", 0), q.get("coverage", 0)))
        job["log"].append(f"-> measuring person {best['person_id']} (on screen {best['coverage']:.0%} of the video)")
        cmd = [sys.executable, "-u", "-m", "tbcv.therapist", "draft", str(out), "--person", str(best["person_id"]),
               "--performer", "adult_demonstrator", *extra]
        job["cmd"] += f"  &&  python -m tbcv.therapist draft {str(out.relative_to(ROOT))} --person {best['person_id']}".replace("\\", "/")
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             encoding="utf-8", errors="replace", env=env)
        for line in p.stdout:
            if line.strip():
                job["log"].append(line.rstrip())
        p.wait()
    if p.returncode == 0 and (out / "analysis.json").exists():
        try:
            job["data"] = build_data(out, "/" + str(out.relative_to(ROOT)).replace("\\", "/"), inline=False)
            job["state"] = "done"
        except Exception as e:  # noqa: BLE001
            job["state"], job["error"] = "failed", f"could not read the results: {e}"
    else:
        job["state"] = "failed"
        errs = [l for l in job["log"] if "error" in l.lower()]
        job["error"] = (errs[-1] if errs else (job["log"][-1] if job["log"] else "analysis failed"))
    job["elapsed"] = round(time.time() - job["started"])


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT), **kw)

    def log_message(self, *a):  # keep the console quiet
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html", "/portal", "/portal/"):
            data = build_data(DEFAULT_RUN, "/" + str(DEFAULT_RUN.relative_to(ROOT)).replace("\\", "/"), inline=False)
            data["server"] = True
            body = render(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        m = re.fullmatch(r"/api/status/(\w+)", self.path)
        if m:
            job = JOBS.get(m.group(1))
            if not job:
                return self._json({"error": "unknown job"}, 404)
            return self._json({k: job.get(k) for k in ("state", "error", "cmd")} |
                              {"log": job["log"][-12:], "elapsed": round(time.time() - job["started"]),
                               "data": job.get("data")})
        return super().do_GET()

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(n) or b"{}") if 0 < n < 2_000_000 else {}

    def _draft_dir(self, run: str, folder: str) -> Path:
        """The exercise_<k> folder of a run, only inside runs/."""
        d = (ROOT / run.strip("/").replace("../", "") / folder).resolve()
        if not str(d).startswith(str((ROOT / "runs").resolve())) or not (d / "template.json").exists():
            raise ClinicError("unknown draft")
        return d

    def _approve(self, b: dict):
        d = self._draft_dir(b.get("run", ""), b.get("folder", ""))
        try:  # the therapist's edits from the review step become the draft's template.json
            tpl = ExerciseTemplate.model_validate(b["template"]).model_dump()
        except (KeyError, ValueError) as e:
            raise ClinicError(f"the edited template is not valid: {e}") from e
        backup = d / "template.draft.json"
        if not backup.exists():
            backup.write_bytes((d / "template.json").read_bytes())
        (d / "template.json").write_text(json.dumps(tpl, indent=2, ensure_ascii=False), encoding="utf-8")
        return CLINIC.approve(d, b.get("exercise_id", ""), b.get("by", ""), b.get("reason", ""))

    def _prescribe(self, b: dict):
        return CLINIC.prescribe(b.get("child_id", ""), b.get("exercise_id", ""), prescribed_by=b.get("by", ""),
                                version=b.get("version"), overrides=b.get("overrides") or None,
                                per_week=int(b.get("per_week", 3)), notes=b.get("notes", ""))

    def _voice_preview(self, b: dict):
        """The audio for one cue sentence, the same file the parent will hear."""
        text = str(b.get("text", "")).strip()
        if not text or len(text) > 300:
            raise ValueError("type a sentence of up to 300 characters")
        try:
            path = audio_for(text, "en", ROOT / "clinic" / "voice")
        except VoiceError as e:
            raise ValueError(f"no voice: {e}") from e
        return {"url": "/" + path.relative_to(ROOT).as_posix()}

    def do_POST(self):
        if self.path == "/api/voice-preview":
            try:
                return self._json(self._voice_preview(self._body()))
            except ValueError as e:
                return self._json({"error": str(e)}, 400)
        if self.path in ("/api/approve", "/api/prescribe"):
            try:
                b = self._body()
                return self._json(self._approve(b) if self.path == "/api/approve" else self._prescribe(b))
            except (ClinicError, ValueError) as e:
                return self._json({"error": str(e)}, 400)
        if self.path != "/api/analyze":
            return self._json({"error": "not found"}, 404)
        n = int(self.headers.get("Content-Length", 0))
        if n <= 0 or n > 500 * 1024 * 1024:
            return self._json({"error": "send a video up to 500 MB"}, 400)
        name = unquote(self.headers.get("X-Filename", "video.mp4"))
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:40] or "video"
        ext = Path(name).suffix.lower() if Path(name).suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".webm") else ".mp4"
        fps = max(5, min(15, int(self.headers.get("X-Fps", "10"))))
        hint = re.sub(r"[^\w \-]", "", unquote(self.headers.get("X-Hint", "")))[:60].strip()
        stamp = time.strftime("%Y%m%d_%H%M%S")
        (ROOT / "uploads").mkdir(exist_ok=True)
        video = ROOT / "uploads" / f"{stamp}_{stem}{ext}"
        remaining = n
        with video.open("wb") as f:
            while remaining:
                chunk = self.rfile.read(min(1 << 20, remaining))
                if not chunk:
                    break
                f.write(chunk)
                remaining -= len(chunk)
        job_id = stamp.replace("_", "")
        JOBS[job_id] = {"state": "running", "log": [], "started": time.time()}
        out = ROOT / "runs" / f"upload_{stamp}_{stem}"
        threading.Thread(target=run_job, args=(job_id, video, out, fps, hint), daemon=True).start()
        return self._json({"job": job_id})


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    print(f"Therapist portal: http://localhost:{port}   (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
