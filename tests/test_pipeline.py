import numpy as np
import pytest

from tbcv.template import ExerciseTemplate, approval_issues, resolve_template
from tbcv.drafting import draft_template, finalize, merge_ai_text
from tbcv.features import compute_features, fill_gaps, overlap_fraction, series_from_artifact, smooth
from tbcv.segmentation import analyze_segment, find_segments
from tbcv.tracker import ByteTrackLite
from tests.synth import ARM_RULE, ArmRaise, FakePoseBackend, template

FPS = 15.0


def test_overrides_are_child_specific_and_validated():
    base = ExerciseTemplate.model_validate(template(ARM_RULE, comp_max=10.0)).model_dump()
    assert approval_issues(ExerciseTemplate.model_validate(base)) == []
    eff = resolve_template(base, {"rules": {"main": {"target": 70, "tolerance": 20}, "trunk": {"enabled": False}},
                                  "rep_target": 4, "assistance": {"level": "moderate"}})
    main = eff.rules[0]
    assert main.target == 70 and main.value_source["target"] == "child_specific"
    assert [r.id for r in eff.rules] == ["main"] and eff.rep_target == 4
    assert all(c.rule_id != "trunk" for c in eff.cues)
    with pytest.raises(ValueError):
        resolve_template(base, {"rules": {"nope": {"target": 1}}})
    with pytest.raises(ValueError):
        resolve_template(base, {"rules": {"main": {"enabled": False}}})
    with pytest.raises(ValueError):  # target too close to rest for the tolerances
        resolve_template(base, {"rules": {"main": {"target": 25}}})


def test_unapprovable_template_lists_issues():
    t = template({"id": "main", "type": "rep_rom", "feature": "left_shoulder_angle"}, rep_target=3)
    issues = approval_issues(ExerciseTemplate.model_validate(t))
    assert any("target" in i for i in issues) and any("rest_value" in i for i in issues)


def _artifact(motion: ArmRaise):
    backend = FakePoseBackend(motion, FPS)
    tracker = ByteTrackLite()
    n = int(motion.duration * FPS)
    tracks: dict = {}
    for i in range(n):
        for tid, p in tracker.update(backend(None)):
            tr = tracks.setdefault(str(tid), {"t_idx": [], "bbox": [], "score": [], "kps": [], "kp_scores": []})
            tr["t_idx"].append(i)
            tr["bbox"].append(p.bbox.tolist())
            tr["score"].append(p.score)
            tr["kps"].append(p.kps.tolist())
            tr["kp_scores"].append(p.kp_scores.tolist())
    return {"frames_t": [i / FPS for i in range(n)], "tracks": tracks, "pose_model": "fake",
            "video": {"sample_fps": FPS}}


def test_pipeline_finds_reps_and_drafts_measured_template():
    motion = ArmRaise(reps=5)
    art = _artifact(motion)
    assert set(art["tracks"]) == {"1", "2"}  # stable IDs for both people
    s = smooth(fill_gaps(series_from_artifact(art, 1), 0.35), 0.35)
    values, confs = compute_features(s, 0.35)
    other = series_from_artifact(art, 2).bbox
    assisted = overlap_fraction(s.bbox, [other]) > 0.25
    assert not assisted.any()
    segs = find_segments(values, s.t, np.ones(len(s.t), bool))
    assert len(segs) == 1
    a = analyze_segment(values, s.t, segs[0], assisted)
    assert a.dominant_feature == "left_shoulder_angle" and a.pattern == "rep_rom"
    assert len(a.peak_values) == 5
    tpl = finalize(draft_template(a, values, confs, assisted, job_id="j", track_id=1, seg_index=0,
                                  pose_model="fake", performer="adult_demonstrator", camera_view="frontal"), FPS)
    main = tpl["rules"][0]
    assert abs(main["target"] - 90) < 4 and abs(main["rest_value"] - 15) < 4
    assert main["hold_seconds"] >= 1.0 and tpl["rep_target"] == 5
    assert main["value_source"]["target"] == "measured"
    assert approval_issues(ExerciseTemplate.model_validate(tpl)) == []


def test_ai_text_with_invented_numbers_is_dropped():
    tpl = ExerciseTemplate.model_validate(template(ARM_RULE)).model_dump()
    ai = {"name": {"en": "Side arm lift", "ta": "கை தூக்குதல்"},
          "instructions": {"en": "Lift to 120 degrees for 7 seconds."},
          "cues": {"praise": {"en": "Super! Keep going."}}}
    out, dropped = merge_ai_text(tpl, ai)
    assert out["name"]["ta"] and out["name"]["en"] == "Side arm lift"
    assert out["instructions"]["en"] == "Raise the left arm."
    assert "instructions.en" in dropped
    assert out["rules"] == tpl["rules"]


def test_smoothing_never_leaves_the_angle_range():
    """Savitzky-Golay overshoots at the ends of the range; an elbow at 180 deg once became 184 deg and made the
    drafted template invalid (gym squat clip). Smoothed angles must stay in [0, 180]."""
    import numpy as np

    from tbcv.segmentation import _smooth

    t = np.arange(150) / 15
    x = np.clip(90 + 100 * np.sign(np.sin(2 * np.pi * 0.5 * t)), 0, 180)  # slams into both ends
    y = _smooth(x.astype(float), 15.0)
    assert y.min() >= 0.0 and y.max() <= 180.0


def test_exercise_name_points_to_the_right_joints():
    from tbcv.segmentation import ELBOWS, LOWER_BODY, SHOULDERS, features_for_hint

    assert features_for_hint("Squat") == LOWER_BODY
    assert features_for_hint("arm curl") == ELBOWS  # curl wins over arm
    assert features_for_hint("leg raise") == LOWER_BODY  # leg wins over raise
    assert features_for_hint("lateral arm raise") == SHOULDERS
    assert features_for_hint("") is None and features_for_hint("warm up") is None


def _seg_analysis(x, prefer=None, rest_upright=False, extra=None):
    import numpy as np

    from tbcv.segmentation import Segment, analyze_segment

    t = np.arange(len(x)) / 15
    values = {"left_hip_angle": np.asarray(x, float), **(extra or {})}
    seg = Segment(0, len(x), 0.0, float(t[-1]))
    return analyze_segment(values, t, seg, np.zeros(len(x), bool), prefer=prefer, rest_upright=rest_upright)


def test_squat_clip_starting_and_ending_mid_squat_still_rests_standing():
    import numpy as np

    t = np.arange(300) / 15
    hip = 120 - 55 * np.cos(2 * np.pi * t / 5)  # starts at 65 (bottom), standing 175 in between
    a = _seg_analysis(hip, rest_upright=True)
    assert a.pattern == "rep_rom" and a.direction == -1  # reps go down, away from standing
    assert np.median(a.peak_values) < 80 and a.baseline > 160


def test_arm_hold_clip_that_starts_with_arms_up():
    """Child starts with arms up (170), lowers them and rests for the rest of the clip: the exercise is the
    arms-up position, not the arms-down rest."""
    import numpy as np

    from tbcv.segmentation import Segment, analyze_segment

    t = np.arange(170) / 15
    sh = np.where(t < 2.0, 170.0, np.where(t < 3.0, 170 - 150 * (t - 2.0), 20.0))
    seg = Segment(0, len(t), 0.0, float(t[-1]))
    a = analyze_segment({"right_shoulder_angle": sh}, t, seg, np.zeros(len(t), bool))
    assert a.baseline < 40 and a.pattern == "hold" and max(h[2] for h in a.holds) > 150


def test_leg_exercise_measured_on_the_leg_even_when_arms_move_more():
    import numpy as np

    t = np.arange(300) / 15
    hip = 120 + 50 * np.cos(2 * np.pi * t / 4)
    elbow = 100 + 75 * np.cos(2 * np.pi * t / 4)  # arms swing more than the hip angle changes
    from tbcv.segmentation import LOWER_BODY

    assert _seg_analysis(hip, extra={"left_elbow_angle": elbow}).dominant_feature == "left_elbow_angle"
    assert _seg_analysis(hip, prefer=LOWER_BODY, extra={"left_elbow_angle": elbow}).dominant_feature == "left_hip_angle"
