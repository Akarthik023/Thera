# TheraBuddy CV POC

This is the computer-vision part of TheraBuddy only. There is no API, database, login or UI. It has two command-line pipelines that share one set of joint definitions and one feedback engine.

| Side | Command | In | Out |
|---|---|---|---|
| Therapist | `python -m tbcv.therapist analyze` (or `detect` / `draft`) | Demonstration video | People thumbnails → measured exercise template, reference clip, key-posture images, feature CSV, annotated review video |
| Parent | `python -m tbcv.parent plan` / `session` (or `try`) | The child's plan + webcam or video | Reference/live split view, setup check, cues, rep-by-rep verdict, session saved for the therapist |
| Hand-off | `clinic/` folder | Approve → prescribe → sessions → report | Stands in for the backend: approved versions, child plans, session records, audit log |

## Setup

```powershell
pip install -r requirements.txt
```

**Pose models.**
- Therapist videos: RTMO-m (rtmlib) on every frame. Live parent sessions: the real-time engine (below).
- ONNX weights download to `~/.cache/rtmlib` on first use; they are already cached on this machine.
- MediaPipe (what the phone will run): `.task` files are in `models/`. Use `--backend mediapipe` with
  `TB_MEDIAPIPE_MODEL_PATH=models/pose_landmarker_full.task`.

## Real-time pose

Live sessions use `tbcv/realtime.py`: **RTMO-s finds people** (when nobody is tracked, then about every half
second in a background thread) and **RTMPose follows each person on a crop every frame**, all crops in one
batch. A light One Euro filter steadies the joints. No separate person detector (no YOLO).

Measured on this laptop (i5-12450H, RTX 3050), 3 clips × 150 frames at 720p. Full table: `docs/pose_benchmark.md`.

| Model | GPU ms / frame | GPU FPS | CPU ms / frame (on battery) | Angle error | Jitter |
|---|---|---|---|---|---|
| RTMO-m every frame (before) | 45 | 22 | 448 | 1.3° | 0.84 |
| **Real-time: RTMPose-m + RTMO-s (live default, GPU)** | **22** | **46** | 86 | **1.2°** | 0.96 |
| Real-time, smoothed (what the parent session uses) | 21 | 47 | – | 1.4° | **0.66** |
| Real-time: RTMPose-s + RTMO-s (live default, CPU) | 20 | 51 | **68** | 1.7° | 1.04 |
| MediaPipe full / heavy (CPU) | 84 / 211 | 12 / 5 | – | 2.3° / 1.8° | 1.08 / 1.03 |

- Angle error is against the median of three strong models (RTMO-m, RTMPose-m, MediaPipe heavy), so the rows
  that share one of them have a small head start. Fair comparison: RTMPose-s tracked (1.7°) equals RTMO-s on
  every frame (1.7°), so following people instead of re-detecting them costs no accuracy.
- A whole parent session (pose + rep engine + drawing) runs at about 40 frames/s on the GPU, against 17 before.
- The camera is read in its own thread and only the newest frame is used, so the picture never lags behind
  when the model is slower than the camera. The live view shows frames/s in the corner.

**GPU setup** (done on this machine). ONNX Runtime needs its GPU build, matching the CUDA 12 libraries that
PyTorch already ships:

```powershell
pip uninstall -y onnxruntime onnxruntime-gpu
```
```powershell
pip install --user onnxruntime-gpu==1.23.2
```

Newer onnxruntime-gpu (1.24+) needs CUDA 13 and falls back to CPU here. `--device auto` (the default) uses the
GPU when it works, otherwise the CPU. Re-running `pip install rtmlib` can bring the CPU build back; repeat the
two commands if the log shows `-cpu` in the pose model name.

```powershell
python tools/bench_pose.py
```
re-runs the benchmark (about 10 minutes; plug the laptop in for fair CPU numbers).

## Therapist side

**The therapist's own video, with only them in frame (the normal case): one step.**

```powershell
python -m tbcv.therapist analyze demo.mp4 --out runs/demo --hint "arm raise"
```

`analyze` checks that the video really shows one person:
- If tracking split the therapist into several IDs (they stepped out for a moment), the pieces never appear together, so they are merged into one person. `people.json` lists them under `merged_from`.
- If two people are on screen together for more than 10% of the video, it stops without drafting anything and points to the two-step route below.

The performer defaults to `adult_demonstrator`.

**A video with several people (for example therapist and child): choose the person between two steps.**

```powershell
python -m tbcv.therapist detect demo.mp4 --out runs/demo
```

Open `runs/demo/people_sheet.jpg` and pick the person to measure. The pipeline never decides who the child is.

```powershell
python -m tbcv.therapist draft runs/demo --person 2 --performer child --hint "arm raise"
```

Pipeline steps:
1. Normalise the video (FFmpeg, 720p, 30 fps).
2. Run RTMO multi-person pose at 15 fps and track people (two-stage ByteTrack-style matching).
3. The therapist chooses the person.
4. Fill short gaps and smooth the keypoints (Savitzky–Golay).
5. Compute features: shoulder, elbow, hip and knee angles, plus trunk lean and shoulder level.
6. **Mask frames where another person overlaps the chosen one** (parent helping or blocking the view). These frames are excluded from measurement.
7. Split the video into exercises at long neutral pauses, then count reps (peaks) and holds (low angular speed).
8. Draft a template per exercise. Every number has a `value_source` (measured or default) and the template carries review flags.

Outputs for each exercise, in `runs/demo/exercise_<k>/`:
- `template.json`
- `reference.mp4`
- `posture_*.jpg`
- `review.mp4`: skeleton, angle and rep count over the video, so you can check the measurement visually

`runs/demo/analysis.json` and `features_person_<id>.csv` hold the raw numbers.

Options:
- `--segment 3.5-21` (repeatable) sets segments by hand.
- `--view left_side` sets the camera view instead of estimating it.
- `--compare-models` runs MediaPipe on the person's crops and reports the per-angle difference against RTMO in degrees.

## Web portals (therapist and parent)

Two local web apps share the `clinic/` folder. Nothing goes to the cloud.

```powershell
python tools/portal_server.py
```
Therapist portal at http://localhost:8765: upload a video, video analyser, review the draft, **Approve** (writes a new locked version to `clinic/exercises/<id>/v<n>/`) and **Prescribe to child** (writes `clinic/children/<child>/plan.json` with the child's own targets).

```powershell
python tools/parent_server.py
```
Parent portal at http://localhost:8766:
- Choose the child, then see this week's exercises and progress (sessions done of the prescribed number per week).
- Exercise page: the therapist's reference clip and postures, how to do it, the therapist's note, how to help, safety, and camera tips.
- Live session: the real-time pose model runs on this computer's webcam (or a test video from `dataset/` or `samples/`). The page shows the therapist clip next to the camera with the skeleton, reps, angle against the child's target, hold timer and tips. Buttons: I'm helping, That tip was wrong, Tired (pause), Pain and Upset (stop), Stop.
- Result: rep-by-rep verdict, saved to `clinic/children/<child>/sessions/` for the therapist report (`python -m tbcv.therapist report --child <id>`). Camera frames are never saved.
- Past sessions list.

The parent server serves only the approved exercise media and the test videos as files, never the children's records.

## Therapist → parent → therapist (the full loop)

This follows the planning document: AI proposes, the therapist approves, the parent app runs the approved plan, and the results come back to the therapist. A local `clinic/` folder stands in for the backend.

**1. Therapist records and checks the demonstration.** Watch `runs/arm/exercise_0/review.mp4` and fix `template.json` if needed.

```powershell
python -m tbcv.therapist analyze my_demo.mp4 --out runs/arm --hint "arm raise"
```

**2. Therapist approves it.** This creates version 1 of `arm_raise`.

```powershell
python -m tbcv.therapist approve runs/arm/exercise_0 --exercise arm_raise --by "Dr. Priya" --reason "Reviewed demo"
```

- Refused if the template still has blocking issues.
- Records the approver, the time, the reason and a SHA-256 of the template in `clinic/exercises/arm_raise/v1/approval.json`.
- Every approval is a new version; earlier versions are never modified.

**3. Therapist prescribes it to a child, with that child's own targets.**

```powershell
python -m tbcv.therapist prescribe --child aarav --exercise arm_raise --overrides aarav.json --per-week 5 --notes "Support the elbow"
```

Example `aarav.json`:

```json
{"rules": {"main": {"target": 75, "tolerance": 15}}, "rep_target": 5, "sets": 2}
```

The child's targets are validated and stored in the prescription. The approved template stays unchanged.

**4. Parent sees what's due.**

```powershell
python -m tbcv.parent plan --child aarav
```

**5. The child repeats the exercise.**

```powershell
python -m tbcv.parent session --child aarav --exercise arm_raise --source 0 --show --speak
```

What happens during the session:
1. **Exercise details** print first: instructions, camera view, helping level, safety notes and the therapist's note.
2. **Camera setup check.** Counting starts only once one person is locked and every joint the exercise needs has been visible for 1.5 s. Until then the screen says what to fix, for example "Step back so the whole body is visible".
3. **Live session.** The therapist's reference clip loops on the left and the camera view is on the right, with:
   - the child's skeleton, and a frame colour showing state: green on target, red during a correction, amber when the child can't be seen properly
   - rep counter and hold ring
   - one short cue at a time
4. **Completion.** The verdict for each rep: did the child reach the target band, hold long enough, and avoid compensation such as leaning? Then a headline for the parent, such as "4 of 5 reps done right. Most often: did not reach the target."
5. **Saved for the therapist** in `clinic/children/aarav/sessions/<id>/session.json`: reps, events, the verdict and any cue the parent marked as wrong. No camera frames are saved unless you pass `--save-video`.

Keys in the window:

| Key | Action |
|---|---|
| `a` | "I'm helping" |
| `c` | This cue was wrong |
| `p` | Pain: stop |
| `d` | Distress: stop |
| `f` | Fatigue: pause |
| `r` | Resume |
| `q` | Quit |

**6. Therapist reviews the child's work.**

```powershell
python -m tbcv.therapist report --child aarav
```

For each prescribed exercise, week by week, the report shows:
- sessions done against sessions prescribed
- the share of reps done right
- the average reach on correct reps
- recurring issues
- sessions flagged for review: safety reports, cues the parent marked wrong, the child often not visible, or repeated compensation

**Testing a template without the clinic folder:**

```powershell
python -m tbcv.parent try runs/arm/exercise_0/template.json --overrides child.json --source kid.mp4 --out runs/kid
```

## Code map

| Module | What it does |
|---|---|
| `tbcv/geometry.py` | Canonical 13 joints, mappings from COCO-17 and MediaPipe-33, feature formulas. Shared by both sides. |
| `tbcv/pose.py`, `tbcv/tracker.py` | RTMO / RTMPose / MediaPipe backends; ByteTrack-lite tracker. |
| `tbcv/realtime.py` | Real-time engine: RTMO-s finds people, RTMPose follows them; One Euro smoothing; GPU/CPU choice. |
| `tools/bench_pose.py` | Speed and accuracy benchmark of the pose models; writes `docs/pose_benchmark.md`. |
| `tbcv/features.py`, `tbcv/segmentation.py` | Gap filling, smoothing, features, overlap mask, segments, reps and holds. |
| `tbcv/drafting.py`, `tbcv/template.py` | Template draft, schema, approval checks, child overrides. |
| `tbcv/feedback.py` | Live feedback engine. The phone app ports it; see `docs/ENGINE_SPEC.md`. |
| `tbcv/therapist.py`, `tbcv/parent.py` | The two pipelines and their command-line tools. |
| `tools/portal_server.py`, `tools/parent_server.py` | Therapist and parent web portals (`portal_template.html`, `parent_portal.html`). |
| `tbcv/clinic.py` | Hand-off store: approval with versions and hash check, prescriptions, sessions, audit log. |
| `tbcv/assessment.py`, `tbcv/report.py` | Rep-by-rep "done right?" verdict; therapist report. |
| `tbcv/render.py`, `tbcv/consistency.py` | Thumbnails, postures, review video; RTMO vs MediaPipe comparison. |

## Tests

```powershell
python -m pytest
```

There are 37 tests. `tests/test_portals.py` drives both web portals over HTTP (approve, prescribe, plan, a session on a video file, history, and that children's records are not served as files). `tests/test_cv_flows.py` runs both sides end to end on real video files, with a synthetic child and adult in place of the pose model:
- detect → draft → template with child overrides → parent session that counts 3 reps
- the person lock staying on the child
- automatic "assisted" when an adult steps in front of the child

**Real footage.** `samples/jumping_jacks.mp4` is a 12.6 s free Pexels clip ([source](https://www.pexels.com/video/men-doing-jumping-jacks-at-the-gym-6326725/)) of two men doing jumping jacks. It is not in version control. Results with RTMO on CPU (about 50 s for stage 1):
- Both men are tracked for the whole clip.
- On person 1, `draft` finds 7 reps with arm peaks of 168–180°.
- The parent run on person 2 completes 4 reps and marks 2 partial (about 1° short of the 174.8° ± 8° band), with 3% uncertain time.

**Not yet checked:** a live webcam session in the parent portal (tested with video files only), and footage of children.

## Sample video

```powershell
python -m tbcv.therapist detect samples/jumping_jacks.mp4 --out runs/jj
```
```powershell
python -m tbcv.therapist draft runs/jj --person 1 --performer adult_demonstrator --hint "jumping jacks"
```
```powershell
python -m tbcv.parent try runs/jj/exercise_0/template.json --source samples/jumping_jacks.mp4 --pick largest --out runs/jj_parent
```

To record your own clip, run `python tools/record.py samples/me.mp4`. It guides you through framing and a countdown.

## Limits

- Angles are 2D estimates from a single camera. They are for guidance only, not clinical measurement.
- The tracker is simplified (no Kalman filter). Watch for identity switches when people cross.
- Each template has exactly one main rule (reps or hold), plus any number of compensation limits.
- Side bends are not measured yet (no side-tilt feature); they are drafted as an arm hold.
- Test clips and how each is analysed: `dataset/README.md`.
