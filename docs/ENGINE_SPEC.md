# Live feedback engine: contract for the mobile app

The reference implementation is `tbcv/feedback.py`, with feature formulas in `tbcv/geometry.py`. Port both to TypeScript without changing their behaviour. Then replay the cases in `tests/test_engine.py` against your port to confirm it matches.

## Input, once per frame (about 15–30 fps)

```
FrameInput { t_ms, joints: { <canonical joint>: [x, y, visibility] }, assisted: boolean }
```

- **Canonical joints.** The 13 names in `CANONICAL_JOINTS`. Map them from MediaPipe's 33 landmarks using `MEDIAPIPE33_INDEX`.
- **Coordinates.** Pixel coordinates (or any coordinates where both axes use the same scale), with y pointing down.
- **`assisted`.** The parent's "I'm helping" toggle.

## Output, once per frame

`status`, `phase`, `value`, `reps_completed_in_set`, `set_index`, `hold_ms`, at most one `cue`, and new `events`.

What to do with them:
- Play `cue.text[lang]`, or the pre-generated audio for `cue.key` from `plan.media.cue_audio_urls`.
- Store `events` and the rep records for `the session record (`session.json`)`.

Status values: `tracking`, `uncertain`, `resting`, `paused_safety`, `stopped`, `complete`.

## Parent safety actions

- `report_safety("pain" | "fatigue" | "distress")`. Stop or pause according to the template's `safety.stop_on` and `safety.pause_on`.
- `resume()`.

## Rules that must not change in the port

- A rep session starts in `waiting_for_rest`, and so does each new set and each resume after a safety pause. Nothing is counted or corrected until the child has been seen in the rest position, because the child may be mid-movement when the camera starts.
- A rep counts only after this sequence: rest → moving → target band (held for `hold_seconds`) → back to rest. If the movement turns back early, it is a `partial` rep.
- **Hysteresis.** Enter the target band within `target ± tolerance`. Leave it only past `tolerance + hysteresis_margin`.
- **Corrections.** A correction fires only after the error has lasted 1200 ms. The same cue key waits at least 4500 ms before repeating. Any two cues are at least 2500 ms apart. Safety and completion cues bypass these gaps.
- **Low visibility.** If any required joint is below `visibility_min`, the status is `uncertain`:
  - pending corrections are cleared
  - the hold timer pauses
  - the only cue allowed is `setup_visibility`, after 3 s of uncertainty
- **Assisted frames.** Reps still count and are tagged as assisted. Correction cues are suppressed.
- **Event ids.** Each event's `client_event_id` must be unique within a session; the server uses it to skip duplicates.
