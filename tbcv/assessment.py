"""Did the child do it right? Rep-by-rep check of a finished session against the prescribed template.

The live engine already decides, frame by frame, when a rep counts. This turns its record into an explicit
verdict per rep (reached the target band, held long enough, no compensation during the rep) with plain-language
reasons, plus a session verdict. The parent sees it on the completion screen and the therapist in the report.
POC scoring is deterministic and rule-based, as the plan specifies (DTW scoring is a later phase).
"""

from collections import Counter
from typing import Any

FEATURE_WORDS = {
    "trunk_lean": "leaned the body", "shoulder_level": "tilted the shoulders",
}


def _primary(template: dict[str, Any]) -> dict[str, Any]:
    return next(r for r in template["rules"] if r["type"] in ("rep_rom", "hold"))


def _reach_issue(rule: dict[str, Any], peak: float | None) -> tuple[str, str] | None:
    """(category, detail) when the rep's peak is outside the target band, else None."""
    if rule["type"] != "rep_rom" or peak is None or rule.get("target") is None:
        return None
    target, tol = float(rule["target"]), float(rule.get("tolerance") or 15)
    rest = float(rule.get("rest_value") if rule.get("rest_value") is not None else 0)
    gap = (target - peak) * (1.0 if target >= rest else -1.0)  # > 0: stopped short of the target
    if gap > tol:
        return "did not reach the target", f"stopped {gap:.0f} deg short ({peak:.0f} deg of {target:.0f} deg)"
    if -gap > tol and not rule.get("allow_overshoot", True):
        return "went past the target", f"went {-gap:.0f} deg past ({peak:.0f} deg of {target:.0f} deg)"
    return None


def assess(template: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    rule = _primary(template)
    hold_target_ms = int(float(rule.get("hold_seconds") or 0) * 1000)
    comp_rules = {r["id"]: r for r in template["rules"] if r["type"] == "compensation_limit"}
    comp_events = [e for e in record["events"] if e["event_type"] == "compensation_detected"]
    reps_out = []
    issues: Counter[str] = Counter()
    for rep in record["reps"]:
        start, end = rep["started_t_ms"], rep["started_t_ms"] + rep["duration_ms"]
        found: list[tuple[str, str]] = []
        reach = _reach_issue(rule, rep.get("peak_value"))
        if reach:
            found.append(reach)
        elif rep["outcome"] != "completed":
            found.append(("did not complete the movement", "turned back before finishing"))
        if rep["outcome"] == "completed" and rep["hold_ms"] < hold_target_ms:
            found.append(("did not hold long enough",
                          f"held {rep['hold_ms'] / 1000:.1f}s of {hold_target_ms / 1000:.1f}s"))
        for words in sorted({FEATURE_WORDS.get(comp_rules.get(e["rule_id"], {}).get("feature", ""), "changed posture")
                             for e in comp_events if start <= e["t_ms"] <= end}):
            found.append((words, words + " during the rep"))
        issues.update(cat for cat, _ in found)
        reps_out.append({
            "set": rep["set_index"] + 1, "rep": rep["rep_index"] + 1, "correct": not found,
            "peak_value": rep.get("peak_value"), "hold_s": round(rep["hold_ms"] / 1000, 1),
            "assisted": rep["assisted"], "issues": [cat for cat, _ in found], "details": [d for _, d in found],
        })
    s = record["summary"]
    correct = sum(r["correct"] for r in reps_out)
    flags = []
    if s.get("uncertain_ratio") and s["uncertain_ratio"] > 0.4:
        flags.append("child often not fully visible: check camera position")
    if s.get("safety_reports"):
        flags.append("safety concern reported: " + ", ".join(r["kind"] for r in s["safety_reports"]))
    if record.get("cue_reports"):
        flags.append(f"parent reported {len(record['cue_reports'])} cue(s) as wrong")
    if s.get("compensation_episodes", 0) >= 3:
        flags.append("repeated compensation")
    return {
        "exercise": template["name"].get("en") or next(iter(template["name"].values())),
        "feature": rule["feature"], "target": rule.get("target"), "tolerance": rule.get("tolerance"),
        "hold_seconds": rule.get("hold_seconds"),
        "reps_attempted": len(reps_out), "reps_correct": correct,
        "reps_target": s["rep_target_per_set"] * s["sets_target"],
        "accuracy": round(correct / len(reps_out), 2) if reps_out else None,
        "completed": s["completed"], "assisted_reps": sum(r["assisted"] for r in reps_out),
        "issues": dict(issues.most_common()), "main_issue": issues.most_common(1)[0][0] if issues else None,
        "flags": flags, "flag_for_therapist": bool(flags), "reps": reps_out,
    }


def headline(a: dict[str, Any]) -> str:
    """One line for the completion screen (addressed to the parent, encouraging)."""
    if not a["reps_attempted"]:
        return "No reps recorded this time."
    msg = f"{a['reps_correct']} of {a['reps_attempted']} reps done right"
    if not a["completed"]:
        msg += f" ({a['reps_attempted']} of {a['reps_target']} planned reps done)"
    good = a["accuracy"] is not None and a["accuracy"] >= 0.8
    msg += " - great job!" if good and a["completed"] else "."
    if a["main_issue"] and not good:
        msg += f" Most often: {a['main_issue']}."
    return msg
