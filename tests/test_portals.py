"""The two web portals over one clinic folder: therapist approves and prescribes over HTTP, the parent portal
shows the plan, runs a session on a video file (synthetic person in place of the pose model) and saves it,
and never serves the children's data as files."""

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from tests.synth import ArmRaise, write_video
from tests.test_cv_flows import FPS, TherapistOnly, _cfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))


def _serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _call(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.fixture
def portals(tmp_path, monkeypatch):
    import parent_server
    import portal_server
    from tbcv.clinic import Clinic
    from tbcv.therapist import analyze

    root = tmp_path
    motion = ArmRaise(reps=5)
    write_video(root / "pt.mp4", motion.duration)
    analyze(root / "pt.mp4", root / "runs" / "demo", _cfg(), backend=TherapistOnly(motion, FPS), review_video=False)
    clinic = Clinic(root / "clinic")
    for mod in (portal_server, parent_server):
        monkeypatch.setattr(mod, "ROOT", root)
        monkeypatch.setattr(mod, "CLINIC", clinic)
    monkeypatch.setattr(parent_server, "DATASET", root / "dataset")
    monkeypatch.setattr(parent_server.Runner, "realtime", False)
    monkeypatch.setattr(parent_server.Runner, "_backend", TherapistOnly(ArmRaise(reps=5), FPS))
    ther, ther_url = _serve(portal_server.Handler)  # both serve files from ROOT, now the test folder
    par, par_url = _serve(parent_server.Handler)
    yield {"root": root, "clinic": clinic, "ther": ther_url, "par": par_url, "ps": parent_server}
    ther.shutdown()
    par.shutdown()


def test_therapist_to_parent_portal_loop(portals):
    root, ther, par = portals["root"], portals["ther"], portals["par"]
    tpl = json.loads((root / "runs" / "demo" / "exercise_0" / "template.json").read_text(encoding="utf-8"))
    main = next(r for r in tpl["rules"] if r["type"] == "rep_rom")

    # therapist portal: listen to a cue sentence before approving it
    code, preview = _call(ther + "/api/voice-preview", {"text": "Lovely work!"})
    assert code == 200 and urllib.request.urlopen(ther + preview["url"]).status == 200
    assert _call(ther + "/api/voice-preview", {"text": "  "})[0] == 400
    assert _call(ther + "/api/voice-preview", {"text": "a" * 301})[0] == 400
    tpl["cues"][1]["text"]["en"] = "Lovely work!"

    # therapist portal: approve with an edit made in the review step, then prescribe with child targets
    tpl["rep_target"] = 4
    code, a = _call(ther + "/api/approve", {"run": "/runs/demo", "folder": "exercise_0", "template": tpl,
                                            "exercise_id": "arm_raise", "by": "Dr. Priya", "reason": "test"})
    assert code == 200 and a["version"] == 1
    assert portals["clinic"].approved("arm_raise")[0]["rep_target"] == 4  # the edit is what got approved
    assert portals["clinic"].approved("arm_raise")[0]["cues"][1]["text"]["en"] == "Lovely work!"
    code, err = _call(ther + "/api/approve", {"run": "/runs/demo", "folder": "exercise_0", "template": tpl,
                                              "exercise_id": "arm_raise", "by": "", "reason": ""})
    assert code == 400 and "name" in err["error"]
    code, err = _call(ther + "/api/approve", {"run": "/../../etc", "folder": "x", "template": tpl,
                                              "exercise_id": "arm_raise", "by": "a", "reason": "b"})
    assert code == 400
    ov = {"rules": {main["id"]: {"target": main["target"] - 5, "tolerance": 12}}, "rep_target": 3}
    code, rx = _call(ther + "/api/prescribe", {"child_id": "diya", "exercise_id": "arm_raise", "version": 1,
                                               "overrides": ov, "per_week": 3, "notes": "slow is fine",
                                               "by": "Dr. Priya"})
    assert code == 200 and rx["prescription_id"] == "rx_arm_raise_1"

    # parent portal: the child, the plan with the child's targets, the therapist's media
    assert _call(par + "/api/children")[1] == [{"id": "diya", "name": "Diya", "exercises": 1, "due": 1}]
    plan = _call(par + "/api/plan/diya")[1]
    assert plan[0]["reps"] == 3 and plan[0]["target"] == main["target"] - 5 and plan[0]["notes"] == "slow is fine"
    assert urllib.request.urlopen(par + plan[0]["reference"]).status == 200

    # a session on a video file: setup check, reps, saved for the therapist
    vid = root / "dataset" / "01_kid.mp4"
    vid.parent.mkdir()
    write_video(vid, ArmRaise(reps=5).duration)
    assert _call(par + "/api/session/start", {"child": "diya", "exercise": "arm_raise", "source": "../x.mp4"})[0] == 400
    code, _ = _call(par + "/api/session/start", {"child": "diya", "exercise": "arm_raise",
                                                  "source": "dataset/01_kid.mp4"})
    assert code == 200
    for _ in range(300):
        s = _call(par + "/api/session")[1]
        if s["phase"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert s["phase"] == "done", s
    r = s["result"]
    assert r["saved"] and r["setup_passed"] and r["assessment"]["completed"]
    assert r["assessment"]["reps_correct"] == 3
    h = _call(par + "/api/history/diya")[1]
    assert h["this_week"] == 1 and h["sessions"][0]["correct"] == 3
    assert _call(par + "/api/plan/diya")[1][0]["done_this_week"] == 1

    # the cue audio was made and is served
    spoken = sorted((root / "clinic" / "voice" / "en").glob("*.wav"))
    assert spoken
    assert urllib.request.urlopen(f"{par}/clinic/voice/en/{spoken[0].name}").status == 200

    # the children's records are not served as files
    for path in ("/clinic/children/diya/plan.json", "/clinic/audit.jsonl", "/runs/demo/analysis.json",
                 "/clinic/voice/../children/diya/plan.json"):
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(par + path)


def test_session_state_points_the_page_at_the_cue_audio(portals, monkeypatch):
    """Each new cue gets a new audio_id and a playable file, including the pain warning."""
    ps, clinic, root = portals["ps"], portals["clinic"], portals["root"]
    clinic.approve(root / "runs" / "demo" / "exercise_0", "arm_raise", "Dr. Priya", "test")
    clinic.prescribe("diya", "arm_raise", prescribed_by="Dr. Priya")
    monkeypatch.setattr(ps.Runner, "realtime", True)
    vid = root / "dataset" / "01_kid.mp4"
    vid.parent.mkdir()
    write_video(vid, ArmRaise(reps=5).duration)

    runner = ps.Runner("diya", "arm_raise", "dataset/01_kid.mp4")
    seen, reported = {}, False
    while runner.thread.is_alive():
        s = runner.state()
        if s["phase"] == "live" and not reported:
            runner.control("pain")
            reported = True
        if s.get("audio_id"):
            seen[s["audio_id"]] = (s["audio"], s["audio_urgent"])
        time.sleep(0.02)

    url, urgent = seen[max(seen)]
    assert urgent and (root / url.lstrip("/")).exists()
    assert url == ps.voice_urls(runner.item["template"])["safety_stop"]
