"""AI wording for a drafted exercise: name, description, instructions and cue sentences. Never numbers.

There is no Gemini API key yet, so ``DummyGemini`` stands in: it returns JSON in the shape Gemini will be asked
for, written by simple rules. The real client will be another class with the same ``generate`` method.

Off by default. TB_AI_PROVIDER=dummy turns it on for `python -m tbcv.therapist analyze` / `draft` (and so for
the therapist portal).

Every reply, dummy or real, goes through the same steps: parse against a strict schema, drop any text with a
number that was not measured (``merge_ai_text``), and flag the result for the therapist. A reply that fails
leaves the measured draft as it was.
"""

import json
import logging
import os
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tbcv.drafting import merge_ai_text

log = logging.getLogger(__name__)

LangText = dict[str, str]


class AIDraft(BaseModel):
    """What the model may return. Unknown fields (targets, reps, safety wording...) make the reply invalid."""

    model_config = ConfigDict(extra="forbid", strict=True)

    name: LangText = Field(default_factory=dict)
    description: LangText = Field(default_factory=dict)
    instructions: LangText = Field(default_factory=dict)
    setup_guidance: LangText = Field(default_factory=dict)
    cues: dict[str, LangText] = Field(default_factory=dict)  # cue key -> text
    review_notes: list[str] = Field(default_factory=list)


def build_request(template: dict[str, Any], transcript: str | None = None) -> dict[str, Any]:
    """What is sent to the model: current wording, measured values and the therapist's narration if there is one.
    No video, no child details."""
    return {
        "task": "Rewrite the wording in plain language for a parent. Do not state any number that is not in "
                "measured_rules. Do not diagnose or promise results. Reply only with JSON matching reply_schema.",
        "wording": {k: template.get(k) for k in ("name", "description", "instructions", "setup_guidance")},
        "cues": {c["key"]: c["text"] for c in template.get("cues", [])},
        "measured_rules": [{k: v for k, v in r.items() if k not in ("measured", "value_source")}
                           for r in template.get("rules", [])],
        "rep_target": template.get("rep_target"),
        "transcript": transcript,
        "reply_schema": AIDraft.model_json_schema(),
    }


class DummyGemini:
    name = "dummy-gemini"

    CUES = {
        "praise": "Lovely work! Keep going.",
        "hold_done": "Great holding! Now come back slowly.",
        "set_done": "That set is finished. Have a little rest.",
        "complete": "Fantastic! You have finished the exercise.",
    }

    def generate(self, request: dict[str, Any]) -> str:
        wording = request["wording"]
        name = (wording.get("name") or {}).get("en", "this exercise")
        reply: dict[str, Any] = {
            "description": {"en": f"Home practice of {name.lower()}, as shown by your therapist."},
            "cues": {k: {"en": text} for k, text in self.CUES.items() if k in request["cues"]},
            "review_notes": ["Sample wording from the dummy AI. Check every sentence before approving."],
        }
        if request.get("transcript"):
            reply["review_notes"].append("A narration transcript was received with this request.")
        instructions = (wording.get("instructions") or {}).get("en")
        if instructions:
            reply["instructions"] = {"en": f"Watch the video together first. {instructions}"}
        return json.dumps(reply)


def provider(choice: str | None = None):
    """The configured model, or None when AI wording is off."""
    choice = (choice if choice is not None else os.environ.get("TB_AI_PROVIDER", "")).strip().lower()
    if choice in ("", "off", "none"):
        return None
    if choice == "dummy":
        return DummyGemini()
    raise ValueError(f"unknown AI provider '{choice}': use dummy or off")


def improve_wording(template: dict[str, Any], model, transcript: str | None = None) -> dict[str, Any]:
    """The template with the model's wording, or unchanged (plus a warning) if the reply cannot be used."""
    try:
        reply = AIDraft.model_validate_json(model.generate(build_request(template, transcript)))
        out, dropped = merge_ai_text(template, reply.model_dump())
    except (ValidationError, ValueError, OSError) as e:
        log.warning("AI wording not used: %s", e)
        flag = {"field": "ai_text", "severity": "warning",
                "reason": "The AI reply could not be used; this is the measured draft without AI wording."}
        return {**template, "review_flags": [*template.get("review_flags", []), flag]}
    if dropped:
        log.warning("AI text with unmeasured numbers dropped: %s", dropped)
    if isinstance(model, DummyGemini):
        out["provenance"]["drafted_by"] = "pipeline"  # no real AI took part
        out["review_flags"].append({"field": "ai_text", "severity": "attention",
                                    "reason": "DUMMY AI wording (not from Gemini)."})
    return out
