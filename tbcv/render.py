"""Images for the therapist review studio: person thumbnails and key-posture frames with a skeleton."""

import cv2
import numpy as np

from tbcv.geometry import JOINT_INDEX, SKELETON_EDGES


def _clip_box(bbox: np.ndarray, w: int, h: int, margin: float = 0.15) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    mx, my = margin * (x2 - x1), margin * (y2 - y1)
    return int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(w, x2 + mx)), int(min(h, y2 + my))


def draw_skeleton(frame: np.ndarray, kps: np.ndarray, scores: np.ndarray, min_score: float,
                  color: tuple[int, int, int] = (0, 200, 120)) -> np.ndarray:
    img = frame.copy()
    for a, b in SKELETON_EDGES:
        ia, ib = JOINT_INDEX[a], JOINT_INDEX[b]
        if scores[ia] >= min_score and scores[ib] >= min_score:
            cv2.line(img, tuple(int(v) for v in kps[ia]), tuple(int(v) for v in kps[ib]), color, 3, cv2.LINE_AA)
    for j in range(len(kps)):
        if scores[j] >= min_score:
            cv2.circle(img, tuple(int(v) for v in kps[j]), 4, (255, 255, 255), -1, cv2.LINE_AA)
    return img


def thumbnail(frame: np.ndarray, bbox: np.ndarray, size: int = 256) -> bytes:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _clip_box(bbox, w, h)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = frame
    scale = size / max(crop.shape[:2])
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), max(1, int(crop.shape[0] * scale))))
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else b""


def key_posture(frame: np.ndarray, kps: np.ndarray, scores: np.ndarray, bbox: np.ndarray, min_score: float,
                label: str) -> bytes:
    img = draw_skeleton(frame, kps, scores, min_score)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = _clip_box(bbox, w, h, 0.3)
    crop = img[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else img
    cv2.putText(crop, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else b""


def review_video(src, dst, series, values, analysis, assisted, min_score: float) -> bool:
    """Annotated clip of one segment for the therapist to check the measurement: the measured person's
    skeleton, the main angle, reps counted so far, and a banner on frames excluded because another person
    overlaps (assisting or occluding)."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    seg = analysis.segment
    cap.set(cv2.CAP_PROP_POS_MSEC, seg.t_start * 1000.0)
    out = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    feat = analysis.dominant_feature
    peaks_t = sorted(float(series.t[i]) for i in analysis.peak_idx)
    t_axis = series.t
    while True:
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        ok, frame = cap.read()
        if not ok or t > seg.t_end + 0.05:
            break
        i = int(np.clip(np.searchsorted(t_axis, t), 0, len(t_axis) - 1))
        if np.isfinite(series.kps[i]).all(axis=1).any():
            frame = draw_skeleton(frame, np.nan_to_num(series.kps[i]), series.scores[i], min_score,
                                  (0, 140, 255) if assisted[i] else (0, 200, 120))
        lines = [f"t {t:5.1f}s"]
        if feat:
            v = values[feat][i]
            lines.append(f"{feat}: {v:5.1f} deg" if np.isfinite(v) else f"{feat}: --")
        lines.append(f"reps {sum(1 for p in peaks_t if p <= t)}/{len(peaks_t)}  ({analysis.pattern})")
        cv2.rectangle(frame, (0, 0), (w, 26 * len(lines) + 10), (0, 0, 0), -1)
        for k, line in enumerate(lines):
            cv2.putText(frame, line, (10, 26 * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        cv2.LINE_AA)
        if assisted[i]:
            cv2.putText(frame, "ANOTHER PERSON OVERLAPS - NOT MEASURED", (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 140, 255), 2, cv2.LINE_AA)
        out.write(frame)
    cap.release()
    out.release()
    return True
