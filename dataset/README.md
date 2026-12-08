# Test clips for the therapist portal

Free Pexels clips (Pexels licence: free to use, no attribution required), 720p. Used to check that the
portal (`python tools/portal_server.py`, then http://localhost:8765) uploads, analyses and shows every kind
of video. Results below are from the portal on 2026-12-08 (RTMO-m on the RTX 3050, about 30 s per clip).

| File | Source | What it tests | Portal result |
|---|---|---|---|
| 01_adult_jumping_jacks.mp4 | [4764177](https://www.pexels.com/video/video-of-woman-doing-jumping-jacks-4764177/) | one adult, fast reps | arm raise (shoulder), 5 reps, target 162°, rest 30° |
| 02_adult_squats.mp4 | [4267356](https://www.pexels.com/video/video-of-woman-doing-squats-4267356/) | squat, front view, shins cut off | hip bend, 5 reps, target 73°, rest 159° (same with the name "squat") |
| 03_adult_squats_gym.mp4 | [6980765](https://www.pexels.com/video/woman-doing-squats-in-the-gym-6980765/) | second person in the background; starts and ends mid-squat | main person, hip bend, 3 full squats, target 67°, rest 179° (standing) |
| 04_adult_side_stretch.mp4 | [8401383](https://www.pexels.com/video/a-woman-in-activewear-stretching-outside-a-building-8401383/) | side bend (not supported yet) | drafted as an arm hold at 170°; side bends need their own feature |
| 05_child_seated_arms_up.mp4 | [8046718](https://www.pexels.com/video/a-kid-doing-yoga-at-home-8046718/) | child, seated, starts with arms up | arms-up hold at 172° |
| 06_child_one_leg_balance.mp4 | [8046717](https://www.pexels.com/video/a-little-girl-standing-on-one-leg-8046717/) | child, balance hold | hold, lifted knee at 98° |
| 07_two_children_yoga.mp4 | [6952364](https://www.pexels.com/video/little-girl-and-boy-practicing-yoga-at-home-6952364/) | two children | measures the bigger child: hip bend, 2 reps |
| 08_two_adults_jumping_jacks.mp4 | [8402086](https://www.pexels.com/video/women-doing-jumping-jacks-8402086/) | two adults | measures the bigger one: arm raise, 7 reps, target 132° |

All 8 go through upload → analysis → review in the portal (25-40 s each on the GPU) with the video playing.

**How the measured joint is chosen** (`tbcv/segmentation.py`):
1. The exercise name typed in the portal (or `--hint`): "squat", "lunge", "knee"... → hips and knees;
   "curl", "press" → elbows; "raise", "arm", "shoulder" → shoulders.
2. Otherwise, if the thighs fold (knee comes up toward the hip by half a torso length or more), it is a leg
   exercise: hip or knee angle, even when the arms swing more. Jumping jacks fold them by under 0.3.
3. Otherwise, the joint that moved most.

**Rest position:** the start of the clip, unless the clip ends somewhere else that is closer to the natural
position (arms down, legs straight), or it is a standing leg exercise, where rest is standing.
