"""Record a demonstration clip from the webcam, with on-screen guidance and a countdown.

    python tools/record.py samples/arm_raise.mp4 --seconds 40

Stand 2-3 m from the camera so your whole body (head to feet) is visible, face the camera, and do 5 slow
side arm raises with the LEFT arm, holding about 2 s at the top. Press q to stop early.
"""

import argparse
import time
from pathlib import Path

import cv2

GUIDE = ["Whole body in view (head to feet), 2-3 m away",
         "Face the camera, good light, plain background",
         "5 slow LEFT-arm raises to the side, hold 2 s at the top"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--seconds", type=float, default=40)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--countdown", type=int, default=8, help="seconds to get into position")
    a = ap.parse_args()
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ok, frame = cap.read()
    if not ok:
        raise SystemExit(f"cannot open camera {a.camera}")
    h, w = frame.shape[:2]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    t0 = time.monotonic()
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        el = time.monotonic() - t0
        view = frame.copy()
        if el < a.countdown:
            for i, line in enumerate(GUIDE):
                cv2.putText(view, line, (20, 40 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(view, f"recording in {a.countdown - int(el)}", (20, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        (0, 255, 255), 3)
        else:
            if writer is None:
                writer = cv2.VideoWriter(str(a.out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                t_rec = time.monotonic()
            writer.write(frame)  # the saved video has no overlay
            n += 1
            left = a.seconds - (time.monotonic() - t_rec)
            cv2.circle(view, (30, 30), 12, (0, 0, 255), -1)
            cv2.putText(view, f"REC {left:4.0f}s", (50, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            if left <= 0:
                break
        cv2.imshow("TheraBuddy recorder (q to stop)", view)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    if writer is not None:
        writer.release()
        # store the real frame rate so timing (hold seconds) is correct
        real_fps = n / max(1e-6, time.monotonic() - t_rec)
        fix = cv2.VideoCapture(str(a.out))
        tmp = a.out.with_suffix(".tmp.mp4")
        wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), real_fps, (w, h))
        while True:
            ok, f = fix.read()
            if not ok:
                break
            wr.write(f)
        fix.release()
        wr.release()
        tmp.replace(a.out)
        print(f"saved {a.out}: {n} frames at {real_fps:.1f} fps")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
