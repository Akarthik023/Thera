"""Therapist's view of a child's home sessions: adherence, how often the reps were right, recurring form issues,
and sessions flagged for review (safety reports, wrong-cue reports, poor visibility, repeated compensation)."""

from collections import Counter
from datetime import date, timedelta
from typing import Any

from tbcv.clinic import Clinic


def child_report(clinic: Clinic, child_id: str, weeks: int = 4) -> dict[str, Any]:
    plan = clinic.active_plan(child_id)
    sessions = clinic.sessions(child_id)
    today = date.today()
    week0 = today - timedelta(days=today.weekday())
    out = []
    for item in plan:
        ss = [s for s in sessions if s["prescription_id"] == item["prescription_id"]]
        by_week = []
        for w in range(weeks - 1, -1, -1):
            start = week0 - timedelta(weeks=w)
            wk = [s for s in ss if start <= date.fromisoformat(s["started_at"][:10]) < start + timedelta(days=7)]
            reps = [r for s in wk for r in s["assessment"]["reps"]]
            by_week.append({
                "week_of": start.isoformat(), "sessions": len(wk), "prescribed": item["per_week"],
                "completed": sum(s["summary"]["completed"] for s in wk),
                "reps_correct": sum(r["correct"] for r in reps), "reps_attempted": len(reps),
                "accuracy": round(sum(r["correct"] for r in reps) / len(reps), 2) if reps else None,
            })
        issues: Counter[str] = Counter()
        peaks = []
        for s in ss:
            issues.update(s["assessment"].get("issues", {}))
            peaks += [r["peak_value"] for r in s["assessment"]["reps"] if r["correct"] and r["peak_value"] is not None]
        flagged = [{"session_id": s["session_id"], "started_at": s["started_at"], "flags": s["assessment"]["flags"]}
                   for s in ss if s["assessment"]["flag_for_therapist"]]
        t = item["template"]
        primary = next(r for r in t["rules"] if r["type"] in ("rep_rom", "hold"))
        out.append({
            "exercise_id": item["exercise_id"], "version": item["version"], "name": t["name"].get("en"),
            "feature": primary["feature"], "target": primary.get("target"), "tolerance": primary.get("tolerance"),
            "per_week": item["per_week"], "weeks": by_week, "total_sessions": len(ss),
            "recurring_issues": dict(issues.most_common()),
            "mean_peak_of_correct_reps": round(sum(peaks) / len(peaks), 1) if peaks else None,
            "flagged_sessions": flagged,
        })
    return {"child_id": child_id, "generated": today.isoformat(), "exercises": out}


def print_report(rep: dict[str, Any]) -> None:
    print(f"Home-session report for {rep['child_id']} ({rep['generated']})")
    if not rep["exercises"]:
        print("  no active prescriptions")
    for e in rep["exercises"]:
        tgt = f"target {e['target']} deg +/- {e['tolerance']} deg" if e["target"] is not None else ""
        print(f"\n  {e['name']} ({e['exercise_id']} v{e['version']}): {e['feature'].replace('_', ' ')} {tgt}")
        for w in e["weeks"]:
            acc = f"{w['accuracy']:.0%} reps right ({w['reps_correct']}/{w['reps_attempted']})" if w["accuracy"] is not None else "-"
            print(f"    week of {w['week_of']}: {w['sessions']}/{w['prescribed']} sessions, "
                  f"{w['completed']} completed, {acc}")
        if e["mean_peak_of_correct_reps"] is not None:
            print(f"    average reach on correct reps: {e['mean_peak_of_correct_reps']} deg")
        if e["recurring_issues"]:
            print("    recurring issues: " + ", ".join(f"{k} x{v}" for k, v in e["recurring_issues"].items()))
        for f in e["flagged_sessions"]:
            print(f"    REVIEW {f['session_id']} ({f['started_at']}): {'; '.join(f['flags'])}")
