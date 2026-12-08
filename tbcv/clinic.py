"""The hand-off between therapist and parent, as a local folder (stands in for the backend in this CV-only POC).

    clinic/
      audit.jsonl                                   append-only: approvals, prescriptions, sessions
      exercises/<exercise_id>/v<N>/                 approved versions, never modified after approval
          template.json  approval.json  reference.mp4  posture_*.jpg
      children/<child_id>/plan.json                 prescriptions (active and past)
      children/<child_id>/sessions/<session_id>/session.json

Rules from the planning document that this enforces:
* Only a template the therapist explicitly approved can be prescribed, and it must have no blocking issues.
* Approval records approver, time, change reason and a SHA-256 of the template; every new approval is a new
  version. The parent side re-checks the hash, so an edited or unapproved file is refused.
* Child-specific targets live in the prescription (overrides), never in the approved template.
* Session records hold reps, events and the summary only, not camera frames.
"""

import hashlib
import json
import re
import shutil
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from tbcv.template import ExerciseTemplate, approval_issues, resolve_template

_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")


class ClinicError(Exception):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _check_id(kind: str, value: str) -> str:
    if not _ID.match(value):
        raise ClinicError(f"{kind} '{value}' must be 2-64 characters: lowercase letters, digits, '-' or '_'")
    return value


def template_hash(tpl: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(tpl, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


class Clinic:
    def __init__(self, root: Path | str):
        self.root = Path(root)

    # ------------------------------------------------------------------ audit
    def _audit(self, action: str, **detail: Any) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "audit.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": _now(), "action": action, **detail}, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ therapist: approve
    def _ex_dir(self, exercise_id: str) -> Path:
        return self.root / "exercises" / _check_id("exercise id", exercise_id)

    def versions(self, exercise_id: str) -> list[int]:
        d = self._ex_dir(exercise_id)
        if not d.exists():
            return []
        return sorted(int(p.name[1:]) for p in d.glob("v*") if (p / "approval.json").exists())

    def approve(self, draft_dir: Path, exercise_id: str, approved_by: str, change_reason: str) -> dict[str, Any]:
        """Publish a reviewed draft (an exercise_<k> folder from the therapist pipeline) as a new version."""
        draft_dir = Path(draft_dir)
        if not approved_by.strip() or not change_reason.strip():
            raise ClinicError("approval needs the approver's name and a change reason")
        try:
            tpl = ExerciseTemplate.model_validate(_read(draft_dir / "template.json"))
        except (OSError, ValueError) as e:  # missing file, bad JSON, or schema errors after hand edits
            raise ClinicError(f"cannot approve, template.json is not valid: {e}") from e
        issues = approval_issues(tpl)
        if issues:
            raise ClinicError("cannot approve, fix these in template.json first: " + "; ".join(issues))
        version = (self.versions(exercise_id) or [0])[-1] + 1
        vdir = self._ex_dir(exercise_id) / f"v{version}"
        vdir.mkdir(parents=True)
        data = tpl.model_dump()
        for name in [data.get("reference_media_id"), *data.get("key_posture_media_ids", [])]:
            if name and (draft_dir / name).exists():
                shutil.copy2(draft_dir / name, vdir / name)
        _write(vdir / "template.json", data)
        approval = {
            "exercise_id": exercise_id, "version": version, "status": "approved",
            "approved_by": approved_by.strip(), "approved_at": _now(), "change_reason": change_reason.strip(),
            "template_sha256": template_hash(data), "source": str(draft_dir.resolve()),
            "open_review_flags": len(data.get("review_flags", [])),
        }
        _write(vdir / "approval.json", approval)
        self._audit("template_approved", exercise_id=exercise_id, version=version, by=approval["approved_by"],
                    reason=approval["change_reason"])
        return approval

    def approved(self, exercise_id: str, version: int | None = None) -> tuple[dict[str, Any], dict[str, Any], Path]:
        """(template, approval, folder) of an approved version; latest if version is None. Hash-checked."""
        vs = self.versions(exercise_id)
        if not vs:
            raise ClinicError(f"exercise '{exercise_id}' has no approved version")
        version = version or vs[-1]
        if version not in vs:
            raise ClinicError(f"exercise '{exercise_id}' has no approved version {version} (have {vs})")
        vdir = self._ex_dir(exercise_id) / f"v{version}"
        approval = _read(vdir / "approval.json")
        tpl = _read(vdir / "template.json")
        if approval.get("status") != "approved" or template_hash(tpl) != approval["template_sha256"]:
            raise ClinicError(f"{vdir} was changed after approval; it cannot be used")
        return tpl, approval, vdir

    # ------------------------------------------------------------------ therapist: prescribe
    def _plan_path(self, child_id: str) -> Path:
        return self.root / "children" / _check_id("child id", child_id) / "plan.json"

    def _plan(self, child_id: str) -> dict[str, Any]:
        p = self._plan_path(child_id)
        return _read(p) if p.exists() else {"child_id": child_id, "prescriptions": []}

    def prescribe(self, child_id: str, exercise_id: str, *, prescribed_by: str, version: int | None = None,
                  overrides: dict[str, Any] | None = None, per_week: int = 3,
                  notes: str = "") -> dict[str, Any]:
        tpl, approval, _ = self.approved(exercise_id, version)
        try:
            eff = resolve_template(tpl, overrides) if overrides else ExerciseTemplate.model_validate(tpl)
        except ValueError as e:
            raise ClinicError(f"child-specific values are not valid: {e}") from e
        issues = approval_issues(eff)
        if issues:
            raise ClinicError("prescription is not usable: " + "; ".join(issues))
        if not 1 <= per_week <= 21:
            raise ClinicError("sessions per week must be 1-21")
        plan = self._plan(child_id)
        for rx in plan["prescriptions"]:
            if rx["exercise_id"] == exercise_id and rx["active"]:
                rx["active"] = False
                rx["ended_at"] = _now()
        rx = {
            "prescription_id": f"rx_{exercise_id}_{len(plan['prescriptions']) + 1}",
            "exercise_id": exercise_id, "version": approval["version"],
            "template_sha256": approval["template_sha256"], "overrides": overrides or {},
            "per_week": per_week, "notes": notes, "prescribed_by": prescribed_by, "prescribed_at": _now(),
            "active": True,
        }
        plan["prescriptions"].append(rx)
        _write(self._plan_path(child_id), plan)
        self._audit("prescribed", child_id=child_id, **{k: rx[k] for k in ("prescription_id", "exercise_id",
                                                                           "version", "per_week")})
        return rx

    # ------------------------------------------------------------------ parent: plan
    def active_plan(self, child_id: str) -> list[dict[str, Any]]:
        """Active prescriptions with the effective (child-specific) template and this week's progress."""
        out = []
        week_start = date.today() - timedelta(days=date.today().weekday())
        sessions = self.sessions(child_id)
        for rx in self._plan(child_id)["prescriptions"]:
            if not rx["active"]:
                continue
            tpl, approval, vdir = self.approved(rx["exercise_id"], rx["version"])
            if approval["template_sha256"] != rx["template_sha256"]:
                raise ClinicError(f"prescription {rx['prescription_id']} does not match the approved template")
            eff = (resolve_template(tpl, rx["overrides"]) if rx["overrides"] else ExerciseTemplate.model_validate(tpl))
            done = [s for s in sessions if s["prescription_id"] == rx["prescription_id"]
                    and date.fromisoformat(s["started_at"][:10]) >= week_start]
            ref = tpl.get("reference_media_id")
            out.append({**rx, "template": eff.model_dump(), "approval": approval,
                        "reference_clip": str(vdir / ref) if ref and (vdir / ref).exists() else None,
                        "sessions_this_week": len(done),
                        "due": len(done) < rx["per_week"]})
        return out

    def prescription(self, child_id: str, exercise_id: str) -> dict[str, Any]:
        for item in self.active_plan(child_id):
            if item["exercise_id"] == exercise_id:
                return item
        raise ClinicError(f"'{exercise_id}' is not in {child_id}'s active plan")

    # ------------------------------------------------------------------ parent: sessions
    def _sessions_dir(self, child_id: str) -> Path:
        return self.root / "children" / _check_id("child id", child_id) / "sessions"

    def save_session(self, child_id: str, record: dict[str, Any]) -> Path:
        """Store a finished session. Idempotent on session_id (a retried save does not duplicate it)."""
        sid = _check_id("session id", record["session_id"])
        path = self._sessions_dir(child_id) / sid / "session.json"
        if path.exists():
            return path
        _write(path, record)
        s = record["summary"]
        self._audit("session_saved", child_id=child_id, session_id=sid, prescription_id=record["prescription_id"],
                    reps_completed=s["reps_completed"], completed=s["completed"])
        return path

    def sessions(self, child_id: str) -> list[dict[str, Any]]:
        d = self._sessions_dir(child_id)
        if not d.exists():
            return []
        return sorted((_read(p) for p in d.glob("*/session.json")), key=lambda r: r["started_at"])
