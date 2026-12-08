"""Dummy speech-to-text: reads the video's sound, labels its output, and reaches the AI wording step."""

import json
import subprocess

import pytest

from tbcv import video
from tbcv.speech import DummySarvamSTT, provider, transcribe_video
from tbcv.therapist import analyze
from tests.synth import ArmRaise, write_video
from tests.test_cv_flows import FPS, TherapistOnly, _cfg


def add_sound(silent, dest):
    exe = video.ffmpeg_exe()
    if exe is None:
        pytest.skip("FFmpeg is not available")
    subprocess.run([exe, "-y", "-v", "error", "-i", str(silent), "-f", "lavfi", "-i", "sine=frequency=300",
                    "-shortest", "-c:v", "copy", "-c:a", "aac", str(dest)], check=True)


def test_transcribes_a_video_with_sound_only(tmp_path):
    write_video(tmp_path / "silent.mp4", 2)
    add_sound(tmp_path / "silent.mp4", tmp_path / "talking.mp4")
    out = transcribe_video(tmp_path / "talking.mp4", tmp_path, DummySarvamSTT())
    assert out["dummy"] and out["text"]
    assert json.loads((tmp_path / "transcript.json").read_text(encoding="utf-8")) == out
    assert not list(tmp_path.glob("*.wav"))  # the audio is not kept
    assert transcribe_video(tmp_path / "silent.mp4", tmp_path, DummySarvamSTT()) is None
    assert not (tmp_path / "transcript.json").exists()
    assert transcribe_video(tmp_path / "missing.mp4", tmp_path, DummySarvamSTT()) is None


def test_off_unless_asked(monkeypatch):
    monkeypatch.delenv("TB_STT_PROVIDER", raising=False)
    assert provider() is None
    with pytest.raises(ValueError):
        provider("sarvam")


def test_transcript_reaches_the_ai_draft(tmp_path, monkeypatch):
    monkeypatch.setenv("TB_STT_PROVIDER", "dummy")
    monkeypatch.setenv("TB_AI_PROVIDER", "dummy")
    motion = ArmRaise(reps=5)
    write_video(tmp_path / "silent.mp4", motion.duration)
    add_sound(tmp_path / "silent.mp4", tmp_path / "pt.mp4")
    analyze(tmp_path / "pt.mp4", tmp_path / "run", _cfg(), backend=TherapistOnly(motion, FPS), review_video=False)
    tpl = json.loads((tmp_path / "run" / "exercise_0" / "template.json").read_text(encoding="utf-8"))
    reasons = " ".join(f["reason"] for f in tpl["review_flags"])
    assert "narration transcript was received" in reasons and "DUMMY transcript" in reasons
