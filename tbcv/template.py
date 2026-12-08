"""Versioned, machine-readable exercise template (the contract between pipeline, portal and parent app).

Numbers in a template come from pose measurements or from the therapist. The AI drafter is only allowed to
write text fields. A template is usable by the parent app only after explicit therapist approval, and the
prescription can then apply child-specific overrides (targets, tolerances, reps, assistance, safety).
"""

from copy import deepcopy
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from tbcv.geometry import CANONICAL_JOINTS, FEATURE_DEFS, feature_joints

SCHEMA_VERSION = "1.0"

LangText = dict[str, str]

CueTrigger = Literal[
    "setup",
    "setup_visibility",
    "praise",
    "hold_done",
    "set_done",
    "exercise_complete",
    "correction_not_reached",
    "correction_overshoot",
    "correction_below_target",
    "correction_above_target",
    "correction_hold_longer",
    "correction_compensation",
    "safety_stop",
    "safety_pause",
]
ValueSource = Literal["measured", "default", "therapist", "child_specific"]
PRIMARY_RULE_TYPES = {"rep_rom", "hold"}


class MeasuredStats(BaseModel):
    n_frames: int
    mean: float
    std: float
    min: float
    max: float
    p10: float
    p50: float
    p90: float
    confidence: float = Field(description="Mean keypoint confidence of the joints used")
    assisted_or_occluded_fraction: float = 0.0


class Rule(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9_]{1,60}$")
    type: Literal["rep_rom", "hold", "compensation_limit"]
    feature: str
    target: float | None = Field(default=None, ge=0, le=180)
    tolerance: float | None = Field(default=None, gt=0, le=90)
    rest_value: float | None = Field(default=None, ge=0, le=180)
    rest_tolerance: float | None = Field(default=None, gt=0, le=90)
    hold_seconds: float | None = Field(default=None, ge=0, le=300)
    max_value: float | None = Field(default=None, ge=0, le=180)
    allow_overshoot: bool = True
    hysteresis_margin: float = Field(default=5.0, ge=0, le=30)
    value_source: dict[str, ValueSource] = Field(default_factory=dict)
    measured: MeasuredStats | None = None

    @field_validator("feature")
    @classmethod
    def _known_feature(cls, v: str) -> str:
        if v not in FEATURE_DEFS:
            raise ValueError(f"unknown feature '{v}'. Known: {sorted(FEATURE_DEFS)}")
        return v


class Cue(BaseModel):
    key: str = Field(pattern=r"^[a-z0-9_]{1,60}$")
    trigger: CueTrigger
    rule_id: str | None = None
    text: LangText


class Phase(BaseModel):
    id: str
    name: LangText
    description: LangText = Field(default_factory=dict)


class Assistance(BaseModel):
    level: Literal["none", "light", "moderate", "full"] = "none"
    notes: LangText = Field(default_factory=dict)


class Safety(BaseModel):
    stop_on: list[Literal["pain", "fatigue", "distress"]] = Field(default_factory=lambda: ["pain", "distress"])
    pause_on: list[Literal["pain", "fatigue", "distress"]] = Field(default_factory=lambda: ["fatigue"])
    stop_instruction: LangText = Field(default_factory=dict)
    pause_instruction: LangText = Field(default_factory=dict)
    notes: LangText = Field(default_factory=dict)


class ReviewFlag(BaseModel):
    field: str
    reason: str
    severity: Literal["info", "warning", "attention"] = "attention"


class Provenance(BaseModel):
    job_id: str | None = None
    track_id: int | None = None
    segment_index: int | None = None
    t_start: float | None = None
    t_end: float | None = None
    pose_model: str | None = None
    drafted_by: Literal["pipeline", "pipeline+gemini", "therapist"] = "pipeline"


class ExerciseTemplate(BaseModel):
    schema_version: Literal["1.0"] = SCHEMA_VERSION
    name: LangText
    description: LangText = Field(default_factory=dict)
    instructions: LangText = Field(default_factory=dict)
    setup_guidance: LangText = Field(default_factory=dict)
    performer: Literal["child", "adult_demonstrator", "unknown"] = "unknown"
    camera_view: Literal["frontal", "left_side", "right_side", "back"] = "frontal"
    framing: Literal["full_body", "upper_body", "lower_body"] = "full_body"
    side: Literal["left", "right", "both", "none"] = "none"
    required_joints: list[str]
    visibility_min: float = Field(default=0.5, ge=0.1, le=0.95)
    phases: list[Phase] = Field(default_factory=list)
    rules: list[Rule]
    rep_target: int | None = Field(default=None, ge=1, le=100)
    sets: int = Field(default=1, ge=1, le=10)
    rest_between_sets_seconds: float = Field(default=30, ge=0, le=600)
    cues: list[Cue] = Field(default_factory=list)
    assistance: Assistance = Field(default_factory=Assistance)
    safety: Safety = Field(default_factory=Safety)
    reference_media_id: str | None = None
    key_posture_media_ids: list[str] = Field(default_factory=list)
    provenance: Provenance | None = None
    review_flags: list[ReviewFlag] = Field(default_factory=list)

    @field_validator("name")
    @classmethod
    def _name_not_empty(cls, v: LangText) -> LangText:
        if not any(s.strip() for s in v.values()):
            raise ValueError("name needs at least one language")
        return v

    @field_validator("required_joints")
    @classmethod
    def _known_joints(cls, v: list[str]) -> list[str]:
        bad = [j for j in v if j not in CANONICAL_JOINTS]
        if bad:
            raise ValueError(f"unknown joints {bad}")
        return v

    @model_validator(mode="after")
    def _consistency(self) -> "ExerciseTemplate":
        ids = [r.id for r in self.rules]
        if len(ids) != len(set(ids)):
            raise ValueError("rule ids must be unique")
        keys = [c.key for c in self.cues]
        if len(keys) != len(set(keys)):
            raise ValueError("cue keys must be unique")
        for c in self.cues:
            if c.rule_id is not None and c.rule_id not in ids:
                raise ValueError(f"cue '{c.key}' refers to unknown rule '{c.rule_id}'")
        return self


def approval_issues(t: ExerciseTemplate, default_language: str = "en") -> list[str]:
    """Blocking problems that prevent approval or prescription. Empty list means approvable."""
    issues: list[str] = []
    primary = [r for r in t.rules if r.type in PRIMARY_RULE_TYPES]
    if len(primary) != 1:
        issues.append("exactly one primary rule (rep_rom or hold) is required in the POC")
    for r in t.rules:
        p = f"rules[{r.id}]"
        if r.type in PRIMARY_RULE_TYPES:
            if r.target is None:
                issues.append(f"{p}.target is not set")
            if r.tolerance is None:
                issues.append(f"{p}.tolerance is not set")
        if r.type == "rep_rom":
            if r.rest_value is None:
                issues.append(f"{p}.rest_value is not set")
            elif r.target is not None and r.tolerance is not None:
                rest_tol = r.rest_tolerance or r.tolerance
                if abs(r.target - r.rest_value) <= r.tolerance + rest_tol:
                    issues.append(f"{p}: target and rest_value are too close for the tolerances given")
        if r.type == "hold" and not r.hold_seconds:
            issues.append(f"{p}.hold_seconds must be > 0")
        if r.type == "compensation_limit" and r.max_value is None:
            issues.append(f"{p}.max_value is not set")
        missing = [j for j in feature_joints(r.feature) if j not in t.required_joints]
        if missing:
            issues.append(f"{p}: required_joints is missing {missing} needed by feature {r.feature}")
    if t.rep_target is None:
        issues.append("rep_target is not set")
    if not t.name.get(default_language):
        issues.append(f"name is missing the default language '{default_language}'")
    if not t.instructions.get(default_language):
        issues.append(f"instructions are missing the default language '{default_language}'")
    if not t.safety.stop_instruction.get(default_language):
        issues.append(f"safety.stop_instruction is missing the default language '{default_language}'")
    return issues


# ---------------------------------------------------------------- child-specific overrides
class RuleOverride(BaseModel):
    target: float | None = Field(default=None, ge=0, le=180)
    tolerance: float | None = Field(default=None, gt=0, le=90)
    rest_value: float | None = Field(default=None, ge=0, le=180)
    rest_tolerance: float | None = Field(default=None, gt=0, le=90)
    hold_seconds: float | None = Field(default=None, ge=0, le=300)
    max_value: float | None = Field(default=None, ge=0, le=180)
    allow_overshoot: bool | None = None
    enabled: bool = True  # a compensation rule can be switched off for a specific child


class PrescriptionOverrides(BaseModel):
    rules: dict[str, RuleOverride] = Field(default_factory=dict)
    rep_target: int | None = Field(default=None, ge=1, le=100)
    sets: int | None = Field(default=None, ge=1, le=10)
    rest_between_sets_seconds: float | None = Field(default=None, ge=0, le=600)
    visibility_min: float | None = Field(default=None, ge=0.1, le=0.95)
    assistance: Assistance | None = None
    extra_instructions: LangText | None = None
    safety: Safety | None = None


def resolve_template(template: dict[str, Any], overrides: dict[str, Any] | None) -> ExerciseTemplate:
    """Merge an approved template with a prescription's child-specific overrides.

    Raises ValueError when an override refers to an unknown rule, disables the primary rule, or leaves the
    template unusable.
    """
    base = ExerciseTemplate.model_validate(deepcopy(template))
    ov = PrescriptionOverrides.model_validate(overrides or {})
    rules_by_id = {r.id: r for r in base.rules}
    unknown = set(ov.rules) - set(rules_by_id)
    if unknown:
        raise ValueError(f"overrides refer to unknown rules {sorted(unknown)}")
    new_rules: list[Rule] = []
    for r in base.rules:
        o = ov.rules.get(r.id)
        if o is None:
            new_rules.append(r)
            continue
        if not o.enabled:
            if r.type in PRIMARY_RULE_TYPES:
                raise ValueError(f"the primary rule '{r.id}' cannot be disabled")
            continue
        data = r.model_dump()
        for field, value in o.model_dump(exclude={"enabled"}, exclude_none=True).items():
            data[field] = value
            data["value_source"][field] = "child_specific"
        new_rules.append(Rule.model_validate(data))
    data = base.model_dump()
    data["rules"] = [r.model_dump() for r in new_rules]
    active_ids = {r.id for r in new_rules}
    data["cues"] = [c for c in data["cues"] if c["rule_id"] is None or c["rule_id"] in active_ids]
    for field in ("rep_target", "sets", "rest_between_sets_seconds", "visibility_min"):
        value = getattr(ov, field)
        if value is not None:
            data[field] = value
    if ov.assistance is not None:
        data["assistance"] = ov.assistance.model_dump()
    if ov.safety is not None:
        data["safety"] = ov.safety.model_dump()
    if ov.extra_instructions:
        for lang, extra in ov.extra_instructions.items():
            base_text = data["instructions"].get(lang, "")
            data["instructions"][lang] = f"{base_text}\n{extra}".strip()
    resolved = ExerciseTemplate.model_validate(data)
    issues = approval_issues(resolved)
    if issues:
        raise ValueError("overrides make the template unusable: " + "; ".join(issues))
    return resolved
