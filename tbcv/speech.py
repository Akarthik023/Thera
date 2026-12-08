"""Speech-to-text for the therapist's narration.

There is no Sarvam API key yet, so ``DummySarvamSTT`` stands in: it does not listen to the audio, it returns a
sample sentence marked as dummy. The real client will be another class with the same ``transcribe`` method.

Off by default. TB_STT_PROVIDER=dummy turns it on for `python -m tbcv.therapist analyze` / `draft`. The result
is written to <run>/transcript.json and handed to the AI wording step. The extracted audio is not kept.
"""

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from tbcv import video

log = logging.getLogger(__name__)


class DummySarvamSTT:
    name = "dummy-sarvam"
    dummy = True

    def transcribe(self, audio: Path, lang: str) -> str:
        return "This is a sample transcript. Move slowly and stay close to your child."


def provider(choice: str | None = None):
    """The configured speech-to-text service, or None when it is off."""
    choice = (choice if choice is not None else os.environ.get("TB_STT_PROVIDER", "")).strip().lower()
    if choice in ("", "off", "none"):
        return None
    if choice == "dummy":
        return DummySarvamSTT()
    raise ValueError(f"unknown speech-to-text provider '{choice}': use dummy or off")


def transcribe_video(source: Path, out_dir: Path, service, lang: str = "en") -> dict[str, Any] | None:
    """Transcribe the original video's sound (the working copy has none). None if there is nothing to use;
    a speech problem never stops the video analysis."""
    result_path = Path(out_dir) / "transcript.json"
    result_path.unlink(missing_ok=True)  # never leave an older run's words behind
    if not Path(source).exists():
        log.warning("no transcript: the original video %s is not there any more", source)
        return None
    with tempfile.TemporaryDirectory() as tmp:
        audio = Path(tmp) / "narration.wav"
        if not video.extract_audio(Path(source), audio):
            log.info("no transcript: the video has no sound")
            return None
        try:
            text = service.transcribe(audio, lang).strip()
        except (OSError, ValueError) as e:
            log.warning("no transcript: %s", e)
            return None
    if not text:
        return None
    result = {"text": text, "language": lang, "provider": service.name, "dummy": service.dummy}
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
