"""Real-time pose engine: smoothing filter, crop boxes, newest-frame camera reader, and (when the ONNX models
are on disk) the detect-then-track loop on a real video."""

import time
from pathlib import Path

import numpy as np
import pytest

from tbcv.parent import LatestFrame
from tbcv.realtime import OneEuro, _box_from_kps, _iou

ROOT = Path(__file__).resolve().parents[1]


def test_one_euro_still_input_stays_put_and_noise_shrinks():
    f = OneEuro()
    rng = np.random.default_rng(0)
    out = [f(np.array([1.0, 2.0]) + rng.normal(0, 0.01, 2), i / 30) for i in range(120)]
    raw_jitter = 0.01 * np.sqrt(6)  # std of a second difference of white noise
    sm = np.array(out[30:])
    jitter = np.std(sm[2:] - 2 * sm[1:-1] + sm[:-2])
    assert np.allclose(sm.mean(axis=0), [1.0, 2.0], atol=0.01)
    assert jitter < 0.7 * raw_jitter


def test_one_euro_follows_fast_motion_with_little_lag():
    f = OneEuro()
    t = np.arange(60) / 30
    x = np.sin(2 * np.pi * 1.0 * t)  # one rep a second, full swing
    y = np.array([f(np.array([v]), ti)[0] for v, ti in zip(x, t)])
    assert np.max(y[30:]) > 0.9  # the peak is still reached (rep targets depend on it)


def test_box_covers_head_and_skips_low_confidence_joints():
    kps = np.array([[100, 50], [80, 80], [120, 80], [500, 500]], dtype=np.float32)
    sc = np.array([0.9, 0.9, 0.9, 0.1], dtype=np.float32)
    b = _box_from_kps(kps, sc, 0.3)
    assert b[1] < 50 and b[2] < 200  # room above the nose; the low-score joint is ignored
    assert _iou(b, b) == pytest.approx(1.0)


class _SlowCam:
    """Fake camera: 100 frames/s, numbered."""

    def __init__(self):
        self.i = 0

    def read(self):
        time.sleep(0.01)
        self.i += 1
        return (self.i <= 60), np.full((2, 2, 3), self.i, dtype=np.uint8)


def test_latest_frame_drops_stale_frames():
    r = LatestFrame(_SlowCam())
    n, got = 0, []
    while True:
        n, f = r.read(n)
        if f is None:
            break
        got.append(int(f[0, 0, 0]))
        time.sleep(0.05)  # a slow model: the reader must skip ahead, not queue
    r.stop()
    assert len(got) < 25 and got[-1] >= 55


def _models_present() -> bool:
    ck = Path.home() / ".cache/rtmlib/hub/checkpoints"
    return any(ck.glob("rtmpose-s_*.onnx")) and any(ck.glob("rtmo-s_*.onnx"))


@pytest.mark.skipif(not _models_present() or not (ROOT / "samples/therapist_demo.mp4").exists(),
                    reason="needs the RTMO-s / RTMPose-s ONNX files and samples/therapist_demo.mp4")
def test_realtime_engine_follows_the_person_on_a_real_video():
    import cv2

    from tbcv.realtime import RealtimePose

    rt = RealtimePose("rtmpose-s", "rtmo-s", "cpu", det_every=10, smooth=True)
    cap = cv2.VideoCapture(str(ROOT / "samples/therapist_demo.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 240)
    found = 0
    for i in range(30):
        ok, f = cap.read()
        assert ok
        people = rt(cv2.resize(f, (613, 720)), i / 30)
        found += bool(people)
        for p in people:
            assert p.kps.shape == (13, 2) and np.isfinite(p.kps).all()
    rt.close()
    assert found >= 28
    assert rt.stats["detections"] <= 5  # people were found a few times, then followed
