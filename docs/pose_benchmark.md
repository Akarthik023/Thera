# Pose model benchmark

Machine: Intel64 Family 6 Model 154 Stepping 3, GenuineIntel; pose models on **cuda**; MediaPipe on CPU. Clips: therapist demo (1 person, indoor), jumping jacks (2 people, fast), outdoor, backlit; 150 frames each at 720p.

Reference = per-joint median of RTMO-m, RTMPose-m (top-down) and MediaPipe heavy, every frame. Angle error = mean absolute difference of the 8 joint angles and trunk lean, in degrees. Jitter = frame-to-frame acceleration of the joints, % of body height (lower is steadier).

| Model | ms / frame | FPS | p95 ms | CPU ms / frame | Person found | Angle error (deg) | 90th pct | Keypoint error (% height) | Jitter | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| rtmo-m every frame (current) | 45.0 | 22 | 52.0 | 448 | 100% | 1.3 | 2.7 | 0.59 | 0.84 | RTMO-m in reference |
| rtmo-s every frame | 33.2 | 30 | 45.9 | 204 | 100% | 1.7 | 3.8 | 0.81 | 0.86 |  |
| track: RTMPose-s + RTMO-s | 19.8 | 51 | 30.5 | 68 | 100% | 1.7 | 3.8 | 0.86 | 1.04 |  |
| track: RTMPose-m + RTMO-s | 21.8 | 46 | 33.7 | 86 | 100% | 1.2 | 2.7 | 0.65 | 0.96 | RTMPose-m in reference |
| track: RTMPose-m + RTMO-s, smoothed | 21.4 | 47 | 30.6 | - | 100% | 1.4 | 3.1 | 0.88 | 0.66 | RTMPose-m in reference |
| MediaPipe lite | 68.6 | 15 | 79.7 | - | 98% | 3.1 | 6.7 | 1.57 | 1.14 |  |
| MediaPipe full | 84.2 | 12 | 90.6 | - | 98% | 2.3 | 5.0 | 1.15 | 1.08 |  |
| MediaPipe heavy | 211.3 | 5 | 240.7 | - | 98% | 1.8 | 3.7 | 0.90 | 1.03 | MediaPipe heavy in reference |

## Per clip

**rtmo-m every frame (current)**: therapist demo (1 person, indoor): 46 ms, found 100%, angle error 1.6 deg; jumping jacks (2 people, fast): 45 ms, found 100%, angle error 1.1 deg; outdoor, backlit: 44 ms, found 100%, angle error 1.3 deg

**rtmo-s every frame**: therapist demo (1 person, indoor): 35 ms, found 100%, angle error 2.0 deg; jumping jacks (2 people, fast): 32 ms, found 100%, angle error 1.3 deg; outdoor, backlit: 33 ms, found 100%, angle error 1.7 deg

**track: RTMPose-s + RTMO-s**: therapist demo (1 person, indoor): 20 ms, found 100%, angle error 2.1 deg; jumping jacks (2 people, fast): 22 ms, found 100%, angle error 1.5 deg; outdoor, backlit: 17 ms, found 100%, angle error 1.6 deg

**track: RTMPose-m + RTMO-s**: therapist demo (1 person, indoor): 23 ms, found 100%, angle error 1.5 deg; jumping jacks (2 people, fast): 25 ms, found 100%, angle error 0.9 deg; outdoor, backlit: 18 ms, found 100%, angle error 1.2 deg

**track: RTMPose-m + RTMO-s, smoothed**: therapist demo (1 person, indoor): 24 ms, found 100%, angle error 1.7 deg; jumping jacks (2 people, fast): 24 ms, found 100%, angle error 1.2 deg; outdoor, backlit: 17 ms, found 100%, angle error 1.3 deg

**MediaPipe lite**: therapist demo (1 person, indoor): 67 ms, found 93%, angle error 3.5 deg; jumping jacks (2 people, fast): 69 ms, found 100%, angle error 2.0 deg; outdoor, backlit: 70 ms, found 100%, angle error 3.9 deg

**MediaPipe full**: therapist demo (1 person, indoor): 80 ms, found 93%, angle error 2.4 deg; jumping jacks (2 people, fast): 91 ms, found 100%, angle error 1.6 deg; outdoor, backlit: 82 ms, found 100%, angle error 3.0 deg

**MediaPipe heavy**: therapist demo (1 person, indoor): 194 ms, found 95%, angle error 1.6 deg; jumping jacks (2 people, fast): 269 ms, found 100%, angle error 1.4 deg; outdoor, backlit: 171 ms, found 100%, angle error 2.3 deg
