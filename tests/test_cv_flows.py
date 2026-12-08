"""Both CV flows end to end on a real video file, with the pose model replaced by a synthetic person
(child doing arm raises next to a still adult). Video I/O, tracking, features, drafting, rendering and the
live engine are all real."""

import json

import numpy as np

from tbcv.config import CVConfig
from tbcv.parent import ParentSession, load_template, run
from tbcv.therapist import detect, draft
from tests.synth import ArmRaise, FakePoseBackend, body, to_person, write_video

FPS = 15.0


def _cfg():
    c = CVConfig()
    c.pose_fps = FPS
    return c


def test_therapist_then_parent(tmp_path):
    motion = ArmRaise(reps=5)
    vid = tmp_path / "demo.mp4"
    write_video(vid, motion.duration)
    run_dir = tmp_path / "run"

    # therapist stage 1: both people tracked, thumbnails written, pipeline waits for a choice
    people = detect(vid, run_dir, _cfg(), backend=FakePoseBackend(motion, FPS))["people"]
    assert len(people) == 2
    assert all((run_dir / p["thumbnail"]).stat().st_size > 0 for p in people)
    assert (run_dir / "people_sheet.jpg").exists()
    child = min(people, key=lambda p: p["median_height_px"])["person_id"]

    # therapist stage 2: measured template + reference clip, postures, CSV, review video
    res = draft(run_dir, child, _cfg(), performer="adult_demonstrator")
    ex = res["exercises"][0]
    assert ex["pattern"] == "rep_rom" and ex["reps_found"] == 5 and ex["approval_issues"] == []
    ex_dir = run_dir / ex["folder"]
    tpl = json.loads((ex_dir / "template.json").read_text(encoding="utf-8"))
    main = tpl["rules"][0]
    assert main["feature"] == "left_shoulder_angle" and abs(main["target"] - 90) < 5
    assert main["value_source"]["target"] == "measured"
    for name in [tpl["reference_media_id"], *tpl["key_posture_media_ids"], "review.mp4"]:
        assert (ex_dir / name).stat().st_size > 1000, name
    assert (run_dir / f"features_person_{child}.csv").read_text().count("\n") > 100

    # parent: child-specific overrides, then a live session from a recorded video
    ov = {"rules": {"main": {"target": 75, "tolerance": 15}}, "rep_target": 3}
    eff = load_template(ex_dir / "template.json", ov)
    assert eff["rules"][0]["target"] == 75
    kid = ArmRaise(peak=82, reps=4)
    kid_vid = tmp_path / "kid.mp4"
    write_video(kid_vid, kid.duration)
    rec = run(eff, str(kid_vid), cfg=_cfg(), backend=FakePoseBackend(kid, FPS), pick="smallest",
              video_out=tmp_path / "session" / "session.mp4")
    assert rec["summary"]["completed"] and rec["summary"]["reps_completed"] == 3
    assert (tmp_path / "session" / "session.mp4").stat().st_size > 1000
    assert rec["setup_passed"] and rec["assessment"]["reps_correct"] == 3 and rec["events"]


class OverlapBackend:
    """Child does reps; from 5 s on an adult stands right in front of them (helping)."""

    name = "fake-overlap"

    def __init__(self, motion, fps):
        self.motion, self.fps, self.i = motion, fps, 0

    def __call__(self, frame):
        t = self.i / self.fps
        self.i += 1
        child = to_person(body(200, 60, 110, self.motion.angle(t)))
        adult_x = 230 if t >= 5 else 520
        return [child, to_person(body(adult_x, 20, 160, 10))]


def test_parent_lock_and_auto_assist():
    from tests.synth import template, ARM_RULE

    motion = ArmRaise(reps=4)
    s = ParentSession(template(ARM_RULE, rep_target=3), OverlapBackend(motion, FPS), pick="smallest")
    frame = np.zeros((480, 640, 3), np.uint8)
    assisted_seen = []
    for i in range(int(motion.duration * FPS)):
        s.step(frame, int(i / FPS * 1000))
        assert s.last_child is not None and s.last_child.bbox[0] < 300  # stays locked on the child
        assisted_seen.append(s.auto_assisted)
    assert not any(assisted_seen[:60]) and all(assisted_seen[80:])
    summary = s.engine.summary()
    assert summary["reps_completed"] == 3 and summary["reps_assisted"] >= 2
    assert summary["cues_fired"].get("correction_not_reached", 0) == 0


def test_unusable_template_is_refused(tmp_path):
    import pytest

    p = tmp_path / "t.json"
    p.write_text(json.dumps({"name": {"en": "x"}, "instructions": {"en": "x"}, "required_joints": ["left_shoulder"], "rules": [
        {"id": "main", "type": "rep_rom", "feature": "left_shoulder_angle"}], "rep_target": 3}))
    with pytest.raises(ValueError, match="not ready"):
        load_template(p)


class TherapistOnly:
    """Only the therapist in frame. With `gap`, they are not detected for that frame range (stepped out),
    which makes the tracker give them a new ID when they come back."""

    name = "fake-single"

    def __init__(self, motion, fps, gap: tuple[int, int] | None = None):
        self.motion, self.fps, self.gap, self.i = motion, fps, gap, 0

    def __call__(self, frame):
        i = self.i
        self.i += 1
        if self.gap and self.gap[0] <= i < self.gap[1]:
            return []
        return [to_person(body(320, 40, 150, self.motion.angle(i / self.fps)))]


def test_analyze_one_step_for_therapist_video(tmp_path):
    from tbcv.therapist import analyze

    motion = ArmRaise(reps=5)
    vid = tmp_path / "pt.mp4"
    write_video(vid, motion.duration)
    res = analyze(vid, tmp_path / "run", _cfg(), backend=TherapistOnly(motion, FPS), review_video=False)
    assert res["performer"] == "adult_demonstrator"
    assert res["exercises"][0]["reps_found"] == 5 and res["exercises"][0]["approval_issues"] == []


def test_analyze_merges_the_same_person_split_by_a_gap(tmp_path):
    from tbcv.therapist import analyze

    motion = ArmRaise(reps=5)
    vid = tmp_path / "pt.mp4"
    write_video(vid, motion.duration)
    # 2.0 s (30 samples) without a detection: more than the tracker's 20-miss limit, so a new ID afterwards
    res = analyze(vid, tmp_path / "run", _cfg(), backend=TherapistOnly(motion, FPS, gap=(150, 180)),
                  review_video=False)
    people = json.loads((tmp_path / "run" / "people.json").read_text(encoding="utf-8"))["people"]
    assert len(people) == 1 and people[0]["merged_from"] == [1, 2]
    assert res["exercises"] and sum(e["reps_found"] for e in res["exercises"]) >= 4


def test_analyze_refuses_a_video_with_two_people(tmp_path):
    import pytest

    from tbcv.therapist import PipelineError, analyze

    motion = ArmRaise(reps=5)
    vid = tmp_path / "two.mp4"
    write_video(vid, motion.duration)
    with pytest.raises(PipelineError, match="not a one-person video"):
        analyze(vid, tmp_path / "run", _cfg(), backend=FakePoseBackend(motion, FPS))
    assert not list((tmp_path / "run").glob("exercise_*"))  # nothing drafted for an unconfirmed person


# ------------------------------------------------------------------ therapist -> parent -> therapist
def test_full_loop_approve_prescribe_session_report(tmp_path):
    """The therapist's own video -> approve -> prescribe with the child's targets -> the child repeats it at
    home (some reps short of the target, one with the trunk leaning) -> rep-by-rep verdicts -> therapist report."""
    from tbcv.clinic import Clinic
    from tbcv.report import child_report
    from tbcv.therapist import analyze

    motion = ArmRaise(reps=5)
    vid = tmp_path / "pt.mp4"
    write_video(vid, motion.duration)
    analyze(vid, tmp_path / "run", _cfg(), backend=TherapistOnly(motion, FPS), review_video=False)
    clinic = Clinic(tmp_path / "clinic")
    a = clinic.approve(tmp_path / "run" / "exercise_0", "arm_raise", "Dr. Priya", "Reviewed demo")
    assert a["version"] == 1 and a["approved_by"] == "Dr. Priya"
    clinic.prescribe("aarav", "arm_raise", prescribed_by="Dr. Priya", per_week=3,
                     overrides={"rules": {"main": {"target": 80, "tolerance": 10}}, "rep_target": 4})
    item = clinic.prescription("aarav", "arm_raise")
    assert item["reference_clip"] and item["due"] and item["template"]["rules"][0]["target"] == 80

    class Kid:  # reps peaking at 82, 84, 55 (too low), 83, 81
        name = "fake-kid"

        def __init__(self):
            self.i, self.peaks = 0, [82, 84, 55, 83, 81]
            self.m = ArmRaise(reps=5)

        def __call__(self, frame):
            t = self.i / FPS
            self.i += 1
            k = int((t - self.m.lead_in) // self.m.period) if t >= self.m.lead_in else 0
            m = ArmRaise(reps=5, peak=self.peaks[min(max(k, 0), 4)])
            return [to_person(body(200, 60, 110, m.angle(t)))]

    kid_vid = tmp_path / "kid.mp4"
    write_video(kid_vid, ArmRaise(reps=5).duration)
    rec = run(item["template"], str(kid_vid), cfg=_cfg(), backend=Kid(), reference_clip=item["reference_clip"],
              video_out=tmp_path / "kid_overlay.mp4")
    a = rec["assessment"]
    assert a["reps_correct"] == 4 and a["completed"]
    bad = [r for r in a["reps"] if not r["correct"]]
    assert len(bad) == 1 and bad[0]["issues"] == ["did not reach the target"] and "55" in bad[0]["details"][0]
    # split view: therapist clip on the left, live on the right
    import cv2
    w = int(cv2.VideoCapture(str(tmp_path / "kid_overlay.mp4")).get(cv2.CAP_PROP_FRAME_WIDTH))
    assert w > 640

    rec.update({"session_id": "ses_test1", "child_id": "aarav", "prescription_id": item["prescription_id"],
                "exercise_id": "arm_raise", "version": 1})
    clinic.save_session("aarav", rec)
    clinic.save_session("aarav", rec)  # retried save: no duplicate
    assert len(clinic.sessions("aarav")) == 1
    rep = child_report(clinic, "aarav")["exercises"][0]
    this_week = rep["weeks"][-1]
    assert this_week["sessions"] == 1 and this_week["reps_correct"] == 4 and this_week["reps_attempted"] == 5
    assert rep["recurring_issues"] == {"did not reach the target": 1}


def test_clinic_guards(tmp_path):
    import pytest

    from tbcv.clinic import Clinic, ClinicError
    from tbcv.therapist import analyze

    clinic = Clinic(tmp_path / "clinic")
    with pytest.raises(ClinicError, match="no approved version"):
        clinic.prescribe("aarav", "arm_raise", prescribed_by="x")
    motion = ArmRaise(reps=5)
    vid = tmp_path / "pt.mp4"
    write_video(vid, motion.duration)
    analyze(vid, tmp_path / "run", _cfg(), backend=TherapistOnly(motion, FPS), review_video=False)
    draft = tmp_path / "run" / "exercise_0"
    tpl = json.loads((draft / "template.json").read_text(encoding="utf-8"))
    broken = dict(tpl, rules=[dict(tpl["rules"][0], target=None), *tpl["rules"][1:]])
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "template.json").write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(ClinicError, match="cannot approve"):
        clinic.approve(tmp_path / "bad", "arm_raise", "Dr. P", "x")
    clinic.approve(draft, "arm_raise", "Dr. P", "first")
    assert clinic.approve(draft, "arm_raise", "Dr. P", "second")["version"] == 2  # new version, v1 untouched
    with pytest.raises(ClinicError, match="not valid"):
        clinic.prescribe("aarav", "arm_raise", prescribed_by="x", overrides={"rules": {"ghost": {"target": 1}}})
    # editing an approved file afterwards makes it unusable
    v1 = tmp_path / "clinic" / "exercises" / "arm_raise" / "v1" / "template.json"
    t = json.loads(v1.read_text(encoding="utf-8"))
    t["rules"][0]["target"] = 10
    v1.write_text(json.dumps(t), encoding="utf-8")
    with pytest.raises(ClinicError, match="changed after approval"):
        clinic.prescribe("aarav", "arm_raise", prescribed_by="x", version=1)
    assert len((tmp_path / "clinic" / "audit.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_setup_check_waits_for_the_whole_body():
    from tests.synth import ARM_RULE, template

    motion = ArmRaise(reps=3)

    class FeetHidden:  # ankles not visible for the first 3 s
        name = "fake"

        def __init__(self):
            self.i = 0

        def __call__(self, frame):
            t = self.i / FPS
            self.i += 1
            p = to_person(body(200, 60, 110, motion.angle(t)))
            if t < 3.0:
                p.kp_scores[[11, 12]] = 0.1
            return [p]

    tpl = template(ARM_RULE, rep_target=2)
    tpl["required_joints"] += ["left_ankle", "right_ankle"]
    s = ParentSession(tpl, FeetHidden())
    frame = np.zeros((480, 640, 3), np.uint8)
    outs = [s.step(frame, int(i / FPS * 1000)) for i in range(int(6 * FPS))]
    first = next(i for i, o in enumerate(outs) if o is not None)
    assert 4.4 <= first / FPS <= 4.7  # 3 s hidden + 1.5 s of clear view
    assert s.setup_missing == [] and s.ready
