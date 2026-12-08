"""Settings for the CV pipelines. Each field can be overridden by the CLI or a TB_* environment variable."""

import os
from dataclasses import dataclass, field


def _env(name: str, default):
    raw = os.environ.get(f"TB_{name.upper()}")
    if raw is None or raw == "":
        return default
    return type(default)(raw) if default is not None else raw


@dataclass
class CVConfig:
    pose_backend: str = field(default_factory=lambda: _env("pose_backend", "rtmo"))  # rtmo | rtmpose | mediapipe | realtime
    # live parent sessions: detect-then-track engine (tbcv/realtime.py); see docs/pose_benchmark.md
    live_backend: str = field(default_factory=lambda: _env("live_backend", "realtime"))
    pose_mode: str = field(default_factory=lambda: _env("pose_mode", "balanced"))  # lightweight | balanced | performance
    device: str = field(default_factory=lambda: _env("pose_device", "auto"))  # auto (GPU if available) | cpu | cuda
    mediapipe_model: str | None = field(default_factory=lambda: _env("mediapipe_model_path", None))
    pose_fps: float = field(default_factory=lambda: _env("pose_fps", 15.0))
    working_height: int = 720
    working_fps: int = 30
    keypoint_min_score: float = field(default_factory=lambda: _env("keypoint_min_score", 0.35))
    assist_overlap: float = 0.25  # fraction of the measured person's box covered by someone else


def make_pose(cfg: CVConfig, name: str | None = None, *, smooth: bool = False):
    from tbcv.pose import make_backend

    return make_backend(name or cfg.pose_backend, mode=cfg.pose_mode, device=cfg.device,
                        min_score=cfg.keypoint_min_score, mediapipe_model_path=cfg.mediapipe_model, smooth=smooth)
