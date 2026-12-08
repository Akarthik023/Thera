"""Reference live-feedback engine: reps, partials, uncertainty, assistance, safety, debounce, holds."""

from tbcv.feedback import FrameInput, SessionEngine
from tests.synth import ARM_RULE, ArmRaise, body, template, to_joints

FPS = 15


def run(engine: SessionEngine, motion: ArmRaise, *, lean=0.0, score_fn=None, assisted_fn=None, seconds=None):
    outs = []
    n = int((seconds or motion.duration) * FPS)
    for i in range(n):
        t = i / FPS
        joints = to_joints(body(200, 60, 110, motion.angle(t), trunk_lean_deg=lean))
        if score_fn:
            joints = {k: (x, y, score_fn(t, k)) for k, (x, y, _) in joints.items()}
        outs.append(engine.update(FrameInput(int(t * 1000), joints, assisted_fn(t) if assisted_fn else False)))
    return outs


def cues(outs):
    return [o.cue.trigger for o in outs if o.cue]


def test_counts_completed_reps_and_finishes():
    e = SessionEngine(template(ARM_RULE, rep_target=3))
    outs = run(e, ArmRaise(reps=4))
    s = e.summary()
    assert s["completed"] and s["reps_completed"] == 3
    assert "exercise_complete" in cues(outs)
    assert all(r.hold_ms >= 1000 for r in e.reps)
    assert 85 <= s["peak_value_mean"] <= 95


def test_partial_reps_are_not_counted_and_get_a_correction():
    e = SessionEngine(template(ARM_RULE, rep_target=3))
    outs = run(e, ArmRaise(peak=55, reps=3))
    s = e.summary()
    assert s["reps_completed"] == 0 and s["reps_partial"] == 3
    assert "correction_not_reached" in cues(outs)


def test_short_hold_is_partial():
    e = SessionEngine(template({**ARM_RULE, "hold_seconds": 3.0}, rep_target=2))
    outs = run(e, ArmRaise(hold=1.0, reps=2))
    assert e.summary()["reps_completed"] == 0
    assert "correction_hold_longer" in cues(outs)


def test_low_visibility_suppresses_corrections_and_asks_for_setup():
    e = SessionEngine(template(ARM_RULE, rep_target=5))
    hidden = lambda t, k: 0.1 if (k == "left_wrist" and 2.0 <= t < 12.0) else 0.9  # noqa: E731
    outs = run(e, ArmRaise(peak=55, reps=5), score_fn=hidden)
    during = [o for o in outs if 2.6 <= o.t_ms / 1000 < 12.0]
    assert all(o.status == "uncertain" for o in during)
    assert not any(o.cue and o.cue.trigger.startswith("correction") for o in during)
    assert any(o.cue and o.cue.trigger == "setup_visibility" for o in during)
    types = [ev.event_type for ev in e.events]
    assert "tracking_lost" in types and "tracking_restored" in types
    assert e.summary()["uncertain_ratio"] > 0.2


def test_assisted_reps_count_but_corrections_are_suppressed():
    e = SessionEngine(template(ARM_RULE, rep_target=3))
    outs = run(e, ArmRaise(reps=3), assisted_fn=lambda t: True)
    assert e.summary()["reps_assisted"] == 3
    e2 = SessionEngine(template(ARM_RULE, rep_target=3))
    outs = run(e2, ArmRaise(peak=55, reps=3), assisted_fn=lambda t: True)
    assert not any(c.startswith("correction") for c in cues(outs))


def test_pain_stops_the_session_with_therapist_instruction():
    e = SessionEngine(template(ARM_RULE, rep_target=5))
    run(e, ArmRaise(reps=1), seconds=5)
    out = e.report_safety("pain", 5000)
    assert out.status == "stopped" and out.cue.text == {"en": "Stop now."}
    assert e.update(FrameInput(5100, to_joints(body(200, 60, 110, 90)))).status == "stopped"


def test_fatigue_pauses_and_resumes():
    e = SessionEngine(template(ARM_RULE, rep_target=5))
    out = e.report_safety("fatigue", 1000)
    assert out.status == "paused_safety" and out.cue.trigger == "safety_pause"
    assert e.resume(2000).status == "tracking"


def test_compensation_cue_is_debounced_and_rate_limited():
    e = SessionEngine(template(ARM_RULE, rep_target=50, comp_max=10.0))
    outs = run(e, ArmRaise(reps=0, lead_in=20), lean=25.0, seconds=20)
    fired = [o.t_ms for o in outs if o.cue and o.cue.trigger == "correction_compensation"]
    assert fired and fired[0] >= 1200
    assert all(b - a >= 4500 for a, b in zip(fired, fired[1:]))
    assert e.summary()["compensation_episodes"] == 1


def test_one_cue_at_a_time():
    e = SessionEngine(template(ARM_RULE, rep_target=10, comp_max=10.0))
    outs = run(e, ArmRaise(peak=55, reps=6), lean=25.0)
    times = [o.t_ms for o in outs if o.cue]
    assert all(b - a >= 2500 for a, b in zip(times, times[1:]))


def test_static_hold_rule():
    hold_rule = {"id": "main", "type": "hold", "feature": "left_shoulder_angle", "target": 90.0,
                 "tolerance": 10.0, "hold_seconds": 3.0}
    e = SessionEngine(template(hold_rule, rep_target=2))
    run(e, ArmRaise(hold=4.0, reps=2))
    assert e.summary()["reps_completed"] == 2 and e.status == "complete"


def test_sets_with_rest():
    e = SessionEngine(template(ARM_RULE, rep_target=2, sets=2, rest_between_sets_seconds=2))
    outs = run(e, ArmRaise(reps=5))
    assert "set_done" in cues(outs)
    assert e.summary()["sets_completed"] == 2 and e.status == "complete"


def test_session_starting_mid_movement_is_not_a_partial_rep():
    """The camera starts 1.6 s into a rep (arm near the top): that rep must not count as a partial."""
    e = SessionEngine(template(ARM_RULE, rep_target=3))
    m = ArmRaise(reps=4, lead_in=0.0)
    for i in range(int((m.duration - 1.6) * FPS)):
        out = e.update(FrameInput(int(i / FPS * 1000), to_joints(body(200, 60, 110, m.angle(1.6 + i / FPS)))))
        if i == 0:
            assert out.phase == "waiting_for_rest"
    s = e.summary()
    assert s["reps_partial"] == 0 and "correction_not_reached" not in s["cues_fired"]
    assert s["reps_completed"] == 3


def test_small_drift_near_rest_is_not_a_partial_rep():
    """Rest band at the edge of where the child rests (as in a real demo): the arm drifts 15-20 deg above rest
    before and between reps. The drifts are not partial reps; the real reps still count."""
    rule = {**ARM_RULE, "target": 170.0, "tolerance": 8.0, "rest_value": 40.0, "rest_tolerance": 8.0}
    e = SessionEngine(template(rule, rep_target=3))
    drift = ArmRaise(rest=40.0, peak=58.0, reps=4, lead_in=1.0, up=0.6, hold=0.4, down=0.6, pause=0.6)
    reps = ArmRaise(rest=40.0, peak=170.0, reps=3, lead_in=0.5)
    for i in range(int((drift.duration + reps.duration) * FPS)):
        t = i / FPS
        a = drift.angle(t) if t < drift.duration else reps.angle(t - drift.duration)
        e.update(FrameInput(int(t * 1000), to_joints(body(200, 60, 110, a)), False))
    s = e.summary()
    assert s["reps_partial"] == 0 and s["reps_completed"] == 3
