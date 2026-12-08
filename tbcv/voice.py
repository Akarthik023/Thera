"""Voice cue audio: one audio file for every sentence the parent can hear in a session.

    python -m tbcv.voice                         sample sentences (dummy data) into clinic/voice/
    python -m tbcv.voice path/to/template.json   the sentences of one exercise

There is no Sarvam API key yet, so the voice is a stand-in: the computer's built-in voice (macOS or
Windows), or a short beep where neither works. The Sarvam Bulbul voice will be another class with the same
``synthesize`` method. TB_VOICE_PROVIDER=auto (default) | system | beep chooses the voice.

Files are named from the voice, language and sentence, so a sentence is made once and new wording makes a
new file. Standard library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import wave
from collections.abc import Mapping
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DEFAULT_OUT = Path("clinic") / "voice"
SAMPLE_RATE = 22050


class VoiceError(Exception):
    pass


class BeepVoice:
    """A short tone in place of speech. Works on every computer."""

    name = "beep"

    def synthesize(self, text: str, lang: str, dest: Path) -> None:
        n = int(SAMPLE_RATE * 0.25)
        samples = (int(8000 * math.sin(2 * math.pi * 660 * i / SAMPLE_RATE)) for i in range(n))
        with wave.open(str(dest), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(SAMPLE_RATE)
            w.writeframes(b"".join(struct.pack("<h", s) for s in samples))


_WINDOWS_SCRIPT = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$s.SetOutputToWaveFile($env:TB_VOICE_DEST); "
    "$s.Speak([Console]::In.ReadToEnd()); "
    "$s.Dispose()"
)


class SystemVoice:
    """The computer's own English voice. The sentence goes in on stdin, never on the command line."""

    name = "system"

    @staticmethod
    def available() -> bool:
        if sys.platform == "darwin":
            return shutil.which("say") is not None
        return sys.platform == "win32" and shutil.which("powershell") is not None

    def synthesize(self, text: str, lang: str, dest: Path) -> None:
        if not lang.startswith("en"):
            raise VoiceError(f"the built-in stand-in voice only speaks English, not '{lang}'")
        if not self.available():
            raise VoiceError("this computer has no built-in voice that can be used")
        env = {**os.environ, "TB_VOICE_DEST": str(dest)}
        if sys.platform == "darwin":
            cmd = ["say", "--file-format=WAVE", f"--data-format=LEI16@{SAMPLE_RATE}", "-o", str(dest), "-f", "-"]
        else:
            cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", _WINDOWS_SCRIPT]
        try:
            subprocess.run(cmd, input=text, text=True, env=env, check=True, capture_output=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as e:
            raise VoiceError(f"the built-in voice failed: {e}") from e
        if not dest.exists() or dest.stat().st_size <= 44:  # 44 bytes = a WAV header with no sound
            raise VoiceError("the built-in voice made no sound")


def providers(choice: str | None = None) -> list[Any]:
    """The voices to try, in order."""
    choice = choice or os.environ.get("TB_VOICE_PROVIDER") or "auto"
    if choice == "beep":
        return [BeepVoice()]
    if choice == "system":
        return [SystemVoice()]
    if choice == "auto":
        return [SystemVoice(), BeepVoice()]
    raise VoiceError(f"unknown voice '{choice}': use auto, system or beep")


def cue_lines(template: Mapping[str, Any], lang: str = "en") -> dict[str, str]:
    """Cue key -> sentence, for everything the feedback engine can ask the app to say."""
    lines: dict[str, str] = {}
    triggers = set()
    for cue in template.get("cues", []):
        triggers.add(cue["trigger"])
        text = (cue["text"].get(lang) or "").strip()
        if text:
            lines[cue["key"]] = text
    # Pain / tiredness warnings: without their own cue the engine uses the safety instruction, under these keys.
    safety = template.get("safety") or {}
    for key, field in (("safety_stop", "stop_instruction"), ("safety_pause", "pause_instruction")):
        text = ((safety.get(field) or {}).get(lang) or "").strip()
        if text and key not in triggers:
            lines[key] = text
    return lines


def audio_for(text: str, lang: str, out_dir: Path, voices: list[Any] | None = None) -> Path:
    """The audio file for one sentence, made now if it does not exist yet."""
    voices = voices or providers()
    out_dir = Path(out_dir) / lang
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]
    errors = []
    for voice in voices:
        dest = out_dir / f"{voice.name}_{digest}.wav"
        if dest.exists():
            return dest
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"tmp_{os.getpid()}_{dest.name}")  # so a half-made file is never played
        try:
            voice.synthesize(text, lang, tmp)
            tmp.replace(dest)
            return dest
        except VoiceError as e:
            log.warning("%s voice: %s", voice.name, e)
            errors.append(str(e))
        finally:
            tmp.unlink(missing_ok=True)
    raise VoiceError("; ".join(errors))


def build_cue_audio(template: Mapping[str, Any], out_dir: Path = DEFAULT_OUT, lang: str = "en",
                    voices: list[Any] | None = None) -> dict[str, Path]:
    """Cue key -> audio file for one exercise."""
    voices = voices or providers()
    return {key: audio_for(text, lang, out_dir, voices) for key, text in cue_lines(template, lang).items()}


# Dummy data: the wording the drafting step gives a new arm exercise, for trying the voice without a video.
SAMPLE_TEMPLATE: dict[str, Any] = {
    "cues": [
        {"key": key, "trigger": key, "text": {"en": text}}
        for key, text in {
            "setup_visibility": "Please move the phone so your child's whole body is visible.",
            "praise": "Well done! Keep going.",
            "not_reached": "Help your child move the left arm a little further.",
            "overshoot": "Not quite so far. Stop at the target position.",
            "hold_longer": "Try to hold the position a little longer.",
            "hold_done": "Good hold! Now slowly come back.",
            "keep_upright": "Help your child keep the body straight and upright.",
            "set_done": "Set finished. Take a short rest.",
            "complete": "Great job! The exercise is done.",
        }.items()
    ],
    "safety": {
        "stop_instruction": {"en": "Stop the exercise now. If your child has pain, contact your therapist."},
        "pause_instruction": {"en": "Take a rest. Continue only when your child is ready."},
    },
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tbcv.voice", description="Make the voice cue audio files.")
    ap.add_argument("template", nargs="?", type=Path, help="an exercise template.json (default: sample sentences)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--lang", default="en")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    try:
        template = json.loads(args.template.read_text(encoding="utf-8")) if args.template else SAMPLE_TEMPLATE
        files = build_cue_audio(template, args.out, args.lang)
    except (OSError, ValueError, VoiceError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    for key, path in files.items():
        print(f"{key:18} {path}")
    print(f"\n{len(files)} audio files ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
