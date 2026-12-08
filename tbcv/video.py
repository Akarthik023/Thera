"""Video normalisation (FFmpeg) and frame access (OpenCV)."""

import logging
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

import os

log = logging.getLogger(__name__)


def ffmpeg_exe() -> str | None:
    if os.environ.get("TB_FFMPEG_PATH"):
        return os.environ["TB_FFMPEG_PATH"]
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        return None


def _run(args: list[str], timeout: int = 1800) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, check=False)


def normalize(src: Path, dst: Path, height: int, fps: int) -> bool:
    """Transcode to H.264 (yuv420p), at most `height` px tall, constant `fps`, no audio. False if unavailable."""
    exe = ffmpeg_exe()
    if exe is None:
        return False
    vf = f"scale=-2:'trunc(min({height},ih)/2)*2':flags=bicubic,fps={fps}"
    r = _run([exe, "-y", "-v", "error", "-i", str(src), "-vf", vf, "-c:v", "libx264", "-preset", "veryfast",
              "-crf", "23", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart", str(dst)])
    if r.returncode != 0:
        log.warning("ffmpeg normalise failed: %s", r.stderr[-500:])
        return False
    return dst.exists() and dst.stat().st_size > 0


def to_h264(path: Path) -> bool:
    """Re-encode an OpenCV-written video (MPEG-4 Part 2) in place as H.264, so it plays in browsers and VS Code.
    Leaves the file as it is if FFmpeg is unavailable or fails."""
    exe = ffmpeg_exe()
    path = Path(path)
    if exe is None or not path.exists():
        return False
    tmp = path.with_name(path.stem + ".h264.mp4")
    r = _run([exe, "-y", "-v", "error", "-i", str(path), "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
              "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-an", "-movflags", "+faststart",
              str(tmp)])
    if r.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        log.warning("H.264 re-encode failed for %s: %s", path, r.stderr[-300:])
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(path)
    return True


def extract_audio(src: Path, dst: Path) -> bool:
    """16 kHz mono WAV for speech-to-text. False when there is no audio stream or no FFmpeg."""
    exe = ffmpeg_exe()
    if exe is None:
        return False
    r = _run([exe, "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000", "-f", "wav", str(dst)])
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 1000


def cut_clip(src: Path, dst: Path, t_start: float, t_end: float) -> bool:
    exe = ffmpeg_exe()
    if exe is None:
        return False
    r = _run([exe, "-y", "-v", "error", "-ss", f"{max(0.0, t_start):.3f}", "-to", f"{t_end:.3f}", "-i", str(src),
              "-c:v", "libx264", "-preset", "veryfast", "-crf", "24", "-pix_fmt", "yuv420p", "-an",
              "-movflags", "+faststart", str(dst)])
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return {"fps": float(fps), "frames": frames, "duration_s": frames / fps if fps else 0.0,
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))}
    finally:
        cap.release()


def iter_frames(path: Path, sample_fps: float, max_height: int | None = None) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (t_seconds, BGR frame) sampled at roughly sample_fps. Frames are decoded sequentially."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1.0, fps / sample_fps)
    next_pick = 0.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx >= next_pick:
                next_pick += step
                if max_height and frame.shape[0] > max_height:
                    scale = max_height / frame.shape[0]
                    frame = cv2.resize(frame, (int(frame.shape[1] * scale) // 2 * 2, max_height))
                yield idx / fps, frame
            idx += 1
    finally:
        cap.release()


def read_frame_at(path: Path, t_seconds: float) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, t_seconds * 1000.0)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def normalize_opencv(src: Path, dst: Path, height: int, fps: int) -> bool:
    """Fallback when FFmpeg is unavailable: re-encode with OpenCV (mp4v), resized and resampled."""
    writer = None
    try:
        for _, frame in iter_frames(src, fps, max_height=height):
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
            writer.write(frame)
    finally:
        if writer is not None:
            writer.release()
    return dst.exists() and dst.stat().st_size > 0
