"""Voice cue audio: every spoken sentence gets a file, made once, with a fallback when a voice fails."""

import wave

import pytest

from tbcv.drafting import default_cues
from tbcv.voice import SAMPLE_TEMPLATE, BeepVoice, VoiceError, audio_for, build_cue_audio, cue_lines, providers


class CountingVoice(BeepVoice):
    name = "counting"

    def __init__(self):
        self.said = []

    def synthesize(self, text, lang, dest):
        self.said.append(text)
        super().synthesize(text, lang, dest)


class BrokenVoice:
    name = "broken"

    def synthesize(self, text, lang, dest):
        dest.write_bytes(b"half a file")
        raise VoiceError("no voice here")


def test_every_drafted_cue_and_safety_warning_has_a_sentence():
    cues = default_cues("left arm", "main", "trunk")
    lines = cue_lines({**SAMPLE_TEMPLATE, "cues": cues})
    assert set(lines) == {c["key"] for c in cues} | {"safety_stop", "safety_pause"}


def test_a_safety_cue_of_its_own_replaces_the_instruction():
    cue = {"key": "stop_now", "trigger": "safety_stop", "text": {"en": "Stop now."}}
    lines = cue_lines({**SAMPLE_TEMPLATE, "cues": [cue]})
    assert lines["stop_now"] == "Stop now." and "safety_stop" not in lines


def test_a_missing_language_has_no_sentences():
    assert cue_lines(SAMPLE_TEMPLATE, "ta") == {}


def test_audio_is_made_once_and_new_wording_makes_a_new_file(tmp_path):
    voice = CountingVoice()
    first = audio_for("Well done!", "en", tmp_path, [voice])
    assert audio_for("Well done!", "en", tmp_path, [voice]) == first
    assert audio_for("Very good!", "en", tmp_path, [voice]) != first
    assert voice.said == ["Well done!", "Very good!"]
    with wave.open(str(first)) as w:
        assert w.getnframes() > 0


def test_falls_back_to_the_next_voice_and_leaves_no_half_file(tmp_path):
    path = audio_for("Well done!", "en", tmp_path, [BrokenVoice(), BeepVoice()])
    assert path.name.startswith("beep_")
    assert list(path.parent.iterdir()) == [path]
    with pytest.raises(VoiceError):
        audio_for("Other", "en", tmp_path, [BrokenVoice()])


def test_builds_a_file_for_each_sentence(tmp_path):
    files = build_cue_audio(SAMPLE_TEMPLATE, tmp_path, voices=[BeepVoice()])
    assert set(files) == set(cue_lines(SAMPLE_TEMPLATE))
    assert all(p.exists() for p in files.values())


def test_unknown_voice_is_refused():
    with pytest.raises(VoiceError):
        providers("sarvam")
