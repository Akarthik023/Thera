"""Build a draft exercise template from measurements, then optionally let Gemini improve the wording.

Numbers (targets, tolerances, holds, reps, limits) are set here from measurements or from configured
defaults, each tagged with its source in rule.value_source. Gemini may only rewrite text fields; any text it
returns that contains a number not already in the template is discarded.
"""

import logging
import re
from typing import Any

import numpy as np

from tbcv.template import SCHEMA_VERSION, ExerciseTemplate, ReviewFlag
from tbcv.geometry import FEATURE_DEFS, feature_joints
from tbcv.segmentation import SegmentAnalysis

log = logging.getLogger(__name__)

DEFAULT_TOLERANCE = 15.0
BASE_JOINTS = ["left_shoulder", "right_shoulder", "left_hip", "right_hip"]
UPPER = {"nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
         "left_hip", "right_hip"}


def measured_stats(vals: np.ndarray, conf: np.ndarray, assisted_fraction: float) -> dict[str, Any]:
    v = vals[np.isfinite(vals)]
    if len(v) == 0:
        return {"n_frames": 0, "mean": 0, "std": 0, "min": 0, "max": 0, "p10": 0, "p50": 0, "p90": 0,
                "confidence": 0.0, "assisted_or_occluded_fraction": assisted_fraction}
    c = conf[np.isfinite(conf)]
    return {
        "n_frames": int(len(v)), "mean": round(float(v.mean()), 1), "std": round(float(v.std()), 1),
        "min": round(float(v.min()), 1), "max": round(float(v.max()), 1),
        "p10": round(float(np.percentile(v, 10)), 1), "p50": round(float(np.percentile(v, 50)), 1),
        "p90": round(float(np.percentile(v, 90)), 1),
        "confidence": round(float(c.mean()), 2) if len(c) else 0.0,
        "assisted_or_occluded_fraction": round(assisted_fraction, 3),
    }


def _movement_words(feature: str, increasing: bool, camera_view: str, both: bool) -> tuple[str, str, str]:
    """(name, short verb phrase, body part) in plain English for parents."""
    side, joint = feature.split("_")[0], feature.split("_")[1]
    who = "Both" if both else side.capitalize()
    if joint == "shoulder":
        where = "to the side" if camera_view in ("frontal", "back") else "forward"
        part = "arms" if both else f"{side} arm"
        return (f"{who} arm raise {where}", f"raise the {part} {where}" if increasing else f"lower the {part}", part)
    part = f"{'both' if both else side} {joint}{'s' if both else ''}"
    if increasing:
        return f"{who} {joint} straighten", f"straighten the {part}", part
    return f"{who} {joint} bend", f"bend the {part}", part


def default_cues(part: str, rule_id: str, comp_rule_id: str | None) -> list[dict[str, Any]]:
    cues = [
        {"key": "setup_visibility", "trigger": "setup_visibility",
         "text": {"en": "Please move the phone so your child's whole body is visible."}},
        {"key": "praise", "trigger": "praise", "text": {"en": "Well done! Keep going."}},
        {"key": "not_reached", "trigger": "correction_not_reached", "rule_id": rule_id,
         "text": {"en": f"Help your child move the {part} a little further."}},
        {"key": "overshoot", "trigger": "correction_overshoot", "rule_id": rule_id,
         "text": {"en": "Not quite so far. Stop at the target position."}},
        {"key": "below_target", "trigger": "correction_below_target", "rule_id": rule_id,
         "text": {"en": f"Help your child move the {part} a little further."}},
        {"key": "above_target", "trigger": "correction_above_target", "rule_id": rule_id,
         "text": {"en": f"Help your child move the {part} back a little."}},
        {"key": "hold_longer", "trigger": "correction_hold_longer", "rule_id": rule_id,
         "text": {"en": "Try to hold the position a little longer."}},
        {"key": "hold_done", "trigger": "hold_done", "text": {"en": "Good hold! Now slowly come back."}},
        {"key": "set_done", "trigger": "set_done", "text": {"en": "Set finished. Take a short rest."}},
        {"key": "complete", "trigger": "exercise_complete", "text": {"en": "Great job! The exercise is done."}},
    ]
    if comp_rule_id:
        cues.append({"key": "keep_upright", "trigger": "correction_compensation", "rule_id": comp_rule_id,
                     "text": {"en": "Help your child keep the body straight and upright."}})
    return cues


def draft_template(
    a: SegmentAnalysis,
    values: dict[str, np.ndarray],
    confs: dict[str, np.ndarray],
    assisted: np.ndarray,
    *,
    job_id: str,
    track_id: int,
    seg_index: int,
    pose_model: str,
    performer: str,
    camera_view: str,
    exercise_hint: str | None = None,
) -> dict[str, Any]:
    flags: list[ReviewFlag] = [ReviewFlag(field="rules", reason="All values are measured from one demonstration. "
                                          "Set this child's targets and tolerances before prescribing.",
                                          severity="attention")]
    seg = a.segment
    sl = slice(seg.start, seg.end)
    rules: list[dict[str, Any]] = []
    dom = a.dominant_feature or "left_shoulder_angle"
    rule_id = "main"
    if a.dominant_feature is None:
        flags.append(ReviewFlag(field="rules[main].feature", reason="Could not find a measurable movement; "
                                "choose the feature manually."))

    if a.pattern == "rep_rom":
        peaks = np.array(a.peak_values)
        troughs = np.array(a.trough_values) if a.trough_values else np.array([a.baseline])
        target = float(np.median(peaks))
        rest = float(np.median(troughs))
        if len(peaks) >= 3:
            tol = float(np.clip(2 * peaks.std(), 8.0, 25.0))
            tol_src = "measured"
        else:
            tol, tol_src = DEFAULT_TOLERANCE, "default"
        hold = float(np.round(np.median(a.hold_at_peak_s) * 2) / 2) if len(a.hold_at_peak_s) >= len(peaks) / 2 else 0.0
        rule = {
            "id": rule_id, "type": "rep_rom", "feature": dom, "target": round(target, 1),
            "tolerance": round(tol, 1), "rest_value": round(rest, 1), "rest_tolerance": round(tol, 1),
            "hold_seconds": hold, "allow_overshoot": True,
            "value_source": {"target": "measured", "rest_value": "measured", "tolerance": tol_src,
                             "rest_tolerance": tol_src, "hold_seconds": "measured"},
            "measured": measured_stats(peaks, confs[dom][a.peak_idx], a.assisted_fraction),
        }
        rep_target, rep_src = len(peaks), "measured"
        if tol_src == "default":
            flags.append(ReviewFlag(field="rules[main].tolerance",
                                    reason=f"Fewer than 3 reps demonstrated; tolerance is the default "
                                           f"{DEFAULT_TOLERANCE:.0f} degrees."))
    elif a.pattern == "hold":
        hs, he, m = max(a.holds, key=lambda h: h[1] - h[0])
        rule = {
            "id": rule_id, "type": "hold", "feature": dom, "target": round(m, 1),
            "tolerance": DEFAULT_TOLERANCE, "hold_seconds": None, "allow_overshoot": False,
            "value_source": {"target": "measured", "tolerance": "default", "hold_seconds": "measured"},
            "measured": measured_stats(values[dom][hs:he], confs[dom][hs:he], a.assisted_fraction),
        }
        rule["_hold_frames"] = he - hs  # converted to seconds in finalize() (needs the frame rate)
        rep_target, rep_src = len(a.holds), "measured"
    else:
        rule = {"id": rule_id, "type": "rep_rom", "feature": dom, "value_source": {}, "measured":
                measured_stats(values[dom][sl], confs[dom][sl], a.assisted_fraction)}
        rep_target, rep_src = None, "default"
        flags.append(ReviewFlag(field="rules[main]", reason="No clear pattern detected: set type, target and "
                                "rest values manually."))
    rules.append(rule)

    comp_id = None
    trunk = values["trunk_lean"][sl]
    trunk_ok = np.isfinite(np.where(assisted[sl], np.nan, trunk))
    if trunk_ok.mean() >= 0.6:
        p95 = float(np.nanpercentile(trunk[trunk_ok], 95))
        comp_id = "trunk"
        rules.append({
            "id": comp_id, "type": "compensation_limit", "feature": "trunk_lean",
            "max_value": round(min(60.0, p95 + 10.0), 1), "hysteresis_margin": 5.0,
            "value_source": {"max_value": "measured"},
            "measured": measured_stats(trunk[trunk_ok], confs["trunk_lean"][sl][trunk_ok], a.assisted_fraction),
        })
        flags.append(ReviewFlag(field="rules[trunk].max_value", severity="warning",
                                reason="Trunk-lean limit = demonstration's 95th percentile + 10 degrees. Confirm."))

    increasing = True
    if rule.get("target") is not None:
        ref = rule.get("rest_value", a.baseline)
        increasing = ref is None or rule["target"] >= ref
    both = a.mirror_feature is not None
    name, verb, part = _movement_words(dom, increasing, camera_view, both)
    if both:
        flags.append(ReviewFlag(field="rules", severity="warning",
                                reason=f"Both sides moved. Only {dom} is checked; add a rule for "
                                       f"{a.mirror_feature} if needed."))
    if exercise_hint:
        name = exercise_hint
    for note in a.notes:
        flags.append(ReviewFlag(field="segment", reason=note, severity="warning"))

    hold_txt = ""
    if rule.get("hold_seconds"):
        hold_txt = f" Hold for {rule['hold_seconds']:g} seconds, then come back slowly."
    elif rule["type"] == "rep_rom":
        hold_txt = " Then come back slowly."
    instructions = f"Help your child {verb}.{hold_txt} Stop if your child has pain."
    joints = sorted(set(BASE_JOINTS) | {j for r in rules for j in feature_joints(r["feature"])})
    framing = "upper_body" if set(joints) <= UPPER else "full_body"
    phases = (
        [{"id": "rest", "name": {"en": "Start position"}}, {"id": "move", "name": {"en": "Move"}},
         {"id": "hold", "name": {"en": "Hold"}}, {"id": "return", "name": {"en": "Return"}}]
        if rule["type"] == "rep_rom" else
        [{"id": "position", "name": {"en": "Get into position"}}, {"id": "hold", "name": {"en": "Hold"}},
         {"id": "release", "name": {"en": "Release"}}]
    )
    template = {
        "schema_version": SCHEMA_VERSION,
        "name": {"en": name},
        "description": {"en": f"{FEATURE_DEFS[dom][2]}. Drafted from a therapist demonstration."},
        "instructions": {"en": instructions},
        "setup_guidance": {"en": ("Place the phone at chest height about 2 metres away so the child's "
                                  f"{'upper body' if framing == 'upper_body' else 'whole body'} is visible. "
                                  "Use good front lighting.")},
        "performer": performer,
        "camera_view": camera_view,
        "framing": framing,
        "side": "both" if both else dom.split("_")[0],
        "required_joints": joints,
        "visibility_min": 0.5,
        "phases": phases,
        "rules": rules,
        "rep_target": rep_target,
        "sets": 1,
        "rest_between_sets_seconds": 30,
        "cues": default_cues(part, rule_id, comp_id),
        "assistance": {"level": "none", "notes": {}},
        "safety": {
            "stop_on": ["pain", "distress"], "pause_on": ["fatigue"],
            "stop_instruction": {"en": "Stop the exercise now. If your child has pain, contact your therapist."},
            "pause_instruction": {"en": "Take a rest. Continue only when your child is ready."},
            "notes": {},
        },
        "provenance": {"job_id": job_id, "track_id": track_id, "segment_index": seg_index,
                       "t_start": round(seg.t_start, 2), "t_end": round(seg.t_end, 2),
                       "pose_model": pose_model, "drafted_by": "pipeline"},
        "review_flags": [f.model_dump() for f in flags],
        "_rep_source": rep_src,
    }
    return template


def finalize(template: dict[str, Any], fs: float) -> dict[str, Any]:
    """Resolve frame-based values and validate against the schema."""
    for r in template["rules"]:
        frames = r.pop("_hold_frames", None)
        if frames is not None:
            r["hold_seconds"] = float(np.floor(frames / fs * 2) / 2)
    src = template.pop("_rep_source", None)
    if src == "measured" and template.get("rep_target"):
        template["review_flags"].append({"field": "rep_target", "severity": "attention",
                                         "reason": f"{template['rep_target']} reps were demonstrated; set the "
                                                   "child's target."})
    return ExerciseTemplate.model_validate(template).model_dump()


# ---------------------------------------------------------------- AI wording (text only)
_NUM = re.compile(r"\d+(?:\.\d+)?")


def allowed_numbers(template: dict[str, Any]) -> set[str]:
    nums: set[str] = set()
    for r in template["rules"]:
        for k in ("target", "rest_value", "hold_seconds", "max_value", "tolerance"):
            v = r.get(k)
            if v is not None:
                nums |= {f"{v:g}", f"{round(v):d}"}
    if template.get("rep_target"):
        nums.add(str(template["rep_target"]))
    nums |= {"2"}  # "2 metres" in setup guidance
    return nums


# Numbers written as English words ("ten seconds"). "one" and "once" are ordinary words ("one arm", "once ready"),
# so they count only before a unit.
_WORD_NUMBERS = {w: str(n) for n, w in enumerate(
    "two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split(), start=2)}
_WORD_NUMBERS |= {w: str(10 * n) for n, w in enumerate(
    "thirty forty fifty sixty seventy eighty ninety".split(), start=3)}
_WORD_NUMBERS |= {"hundred": "100", "twice": "2", "thrice": "3", "dozen": "12"}
_WORD_NUM = re.compile(rf"\b(?:{'|'.join(_WORD_NUMBERS)})\b|\bone(?=[ -](?:second|minute|time|rep|degree|set)s?\b)"
                       r"|\bonce(?= (?:a|per|every) )", re.IGNORECASE)


def _safe(text: str, allowed: set[str]) -> bool:
    words = [_WORD_NUMBERS.get(w.lower(), "1") for w in _WORD_NUM.findall(text)]
    return all(n in allowed for n in _NUM.findall(text) + words)


def merge_ai_text(template: dict[str, Any], ai: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Copy only text fields from the AI draft; drop any text containing numbers we did not measure."""
    allowed = allowed_numbers(template)
    dropped: list[str] = []
    out = dict(template)
    for field in ("name", "description", "instructions", "setup_guidance"):
        for lang, text in (ai.get(field) or {}).items():
            if not isinstance(text, str) or not text.strip():
                continue
            if _safe(text, allowed):
                out[field] = {**out[field], lang: text.strip()}
            else:
                dropped.append(f"{field}.{lang}")
    cue_texts = ai.get("cues") or {}
    new_cues = []
    for c in out["cues"]:
        c = dict(c)
        for lang, text in (cue_texts.get(c["key"]) or {}).items():
            if isinstance(text, str) and text.strip() and _safe(text, allowed):
                c["text"] = {**c["text"], lang: text.strip()}
            elif isinstance(text, str) and text.strip():
                dropped.append(f"cues.{c['key']}.{lang}")
        new_cues.append(c)
    out["cues"] = new_cues
    safety = dict(out["safety"])
    for field in ("stop_instruction", "pause_instruction"):
        for lang, text in ((ai.get("safety") or {}).get(field) or {}).items():
            if isinstance(text, str) and text.strip() and _safe(text, allowed):
                safety[field] = {**safety[field], lang: text.strip()}
    out["safety"] = safety
    flags = list(out["review_flags"])
    for note in ai.get("review_notes") or []:
        if isinstance(note, str) and note.strip():
            flags.append({"field": "ai_note", "reason": note.strip()[:500], "severity": "info"})
    if dropped:
        flags.append({"field": "ai_text", "severity": "warning",
                      "reason": f"AI text dropped because it contained unmeasured numbers: {dropped}"})
    out["review_flags"] = flags
    prov = dict(out.get("provenance") or {})
    prov["drafted_by"] = "pipeline+gemini"
    out["provenance"] = prov
    return ExerciseTemplate.model_validate(out).model_dump(), dropped
