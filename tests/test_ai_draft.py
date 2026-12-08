"""AI wording: only text can change, bad replies are ignored, dummy output is labelled."""

import json

import pytest

from tbcv.ai_draft import DummyGemini, build_request, improve_wording, provider
from tbcv.drafting import merge_ai_text
from tbcv.template import ExerciseTemplate, approval_issues
from tests.synth import ARM_RULE, template


def draft():
    return ExerciseTemplate.model_validate(template(ARM_RULE)).model_dump()


class Reply:
    def __init__(self, text):
        self.text = text

    def generate(self, request):
        return self.text


def test_dummy_changes_words_only_and_is_labelled():
    before = draft()
    after = improve_wording(before, DummyGemini())
    assert after["instructions"]["en"].startswith("Watch the video together first.")
    assert after["rules"] == before["rules"] and after["rep_target"] == before["rep_target"]
    assert after["safety"] == before["safety"]
    assert after["provenance"]["drafted_by"] == "pipeline"
    assert any("DUMMY" in f["reason"] for f in after["review_flags"])
    assert approval_issues(ExerciseTemplate.model_validate(after)) == []


@pytest.mark.parametrize("reply", ["not json", '{"rep_target": 20}', '{"name": "just a string"}'])
def test_unusable_reply_keeps_the_measured_draft(reply):
    before = draft()
    after = improve_wording(before, Reply(reply))
    assert {**after, "review_flags": before["review_flags"]} == before
    assert "could not be used" in after["review_flags"][-1]["reason"]


@pytest.mark.parametrize("text", ["Hold for ten seconds.", "Do it twenty times.", "Lift it a dozen times.",
                                  "Hold for Forty seconds."])
def test_numbers_written_as_words_are_dropped(text):
    out, dropped = merge_ai_text(draft(), {"instructions": {"en": text}})
    assert "instructions.en" in dropped and out["instructions"]["en"] == "Raise the left arm."


def test_one_before_a_unit_counts_as_a_number():
    held_longer = ExerciseTemplate.model_validate(template({**ARM_RULE, "hold_seconds": 4.0})).model_dump()
    assert merge_ai_text(held_longer, {"instructions": {"en": "Hold for one second."}})[1] == ["instructions.en"]


@pytest.mark.parametrize("text", ["Move one arm at a time.", "Stand about two metres away.", "Listen, then lift."])
def test_ordinary_words_are_kept(text):
    assert merge_ai_text(draft(), {"instructions": {"en": text}})[1] == []


def test_request_has_measurements_but_no_video_or_child():
    request = build_request(draft(), transcript="lift slowly")
    assert request["measured_rules"][0]["target"] == 90 and request["transcript"] == "lift slowly"
    assert not {"provenance", "reference_media_id", "child"} & set(json.dumps(request).split('"'))


def test_off_unless_asked(monkeypatch):
    monkeypatch.delenv("TB_AI_PROVIDER", raising=False)
    assert provider() is None
    monkeypatch.setenv("TB_AI_PROVIDER", "dummy")
    assert isinstance(provider(), DummyGemini)
    with pytest.raises(ValueError):
        provider("gemini")
