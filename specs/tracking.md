# Tracking: where each person is

Code: `guardrails/site.py` (calibrated cameras), `guardrails/tracker.py` (the rest).
Tests: `tests/test_site.py`.

## Shared ground tracker
All calibrated cameras feed one tracker that works in metres. A person therefore has one number
everywhere, and one camera can hold them while another cannot see them. This replaced a tracker per
camera, which was on the wrong person 44% of the time in a real crowd.

Each step, camera by camera:
1. Each box becomes a ground position with an uncertainty (at least 0.3 m). Only a box cut off by the bottom of the
   picture has its feet worked out from the head, using person heights the camera learns as it runs. Doing that for every
   box that looked short put people metres off on WILDTRACK (worst in C6), where the box's own feet were within 0.3 m.
2. Boxes are matched to tracks by predicted position and by look, all at once rather than one by one.
3. Unmatched people get a second look, for someone who just broke into a run: reachable at up to
   7 m/s, looking like the track, and seen in the last 0.6 s.
4. Anything left with confidence of 0.4 or more starts a new track.

How easily something counts as new depends on how common new things are: `NEW` in `site.py`, 0.03 per m² for people in a crowd and
0.002 for vehicles. With 0.03 for both, a vehicle whose speed was not known yet got a new number at every picture: always at 2
pictures a second, and at 5 a second when far away. 0.002 was chosen by reasoning (vehicles are large and few), not fitted.

A person unseen for 5 s (a vehicle for 3 s) is dropped. If they come back, the mesh reconnects them.

A box with no usable ground position gets no number in a calibrated camera, so it cannot be followed.

## People in a camera without a map
`tracker.py` follows people all at once, by the log odds that each box is each person rather than somebody new: where their
speed puts them, measured in their own heights (up and down the picture counts less), how tall they look, and their look.
On the WILDTRACK tuning clip without its map, the share of tracks of 4 s or more that stayed on one person went from 31% to 73-79%
(3 variations of the boxes). Settings in `tracker.py`; vehicles are followed separately (`_things`, see below), and only vehicle tracks are compared with vehicle boxes.

## People detector
People come from a detector trained on crowds when `weights/crowd_yolo26s_safe.pt` is there (`python -I eval/convert_crowd.py
<best.pt>` from [Rokayya/Crowd_Tracking_yolo26s_detector](https://huggingface.co/Rokayya/Crowd_Tracking_yolo26s_detector),
Apache-2.0 on the page; trained on CrowdHuman and MOT17/20, which are for non-commercial research). Vehicles still come from
yolo11s. Without the file, yolo11s finds both, as before. See `vision.py` for the settings.

## Vehicle types
A camera with `"vehicle_types": true` finds vehicles with IISc's UVH-26 model, which tells 14 Indian types apart. People
still come from the ordinary detector, which also takes over the vehicles, untyped, if the second model fails.
- One frame's type flickers, so every frame votes, weighted by confidence, and the track carries the winner. The
  camera view and `/state` (alerts, cases, sightings) show it. Calibrated cameras share track numbers, so they vote together.
- The type is information for the operator. Matching uses only "vehicle", and vehicles are still never followed automatically.
- All vehicles are followed down to 32 px tall (more in pictures over 1080 high, `vehicle_px`). Only from 64 px, three times, are they offered as matches.
- `Engine.vote(cam, track, "model", name, weight)` is where a make-and-model recogniser adds its opinion.

In a camera without ground calibration, a vehicle seen before may be 0.3 m plus 0.4 m per second from where its speed
puts it (one standard deviation), and a new one eight times that per second, because its speed is not known yet. That
stops growing after 0.5 s unseen (`SETTLED`). A box that overlaps where the track was heading counts for it (`OVERLAP`):
cars in neighbouring lanes are close in metres but rarely overlap the wrong one's box.

The detector keeps a box per class, so one vehicle could come as both car and truck, with two numbers. `one_box_each`
keeps the surer one where two vehicle boxes overlap by half, or one lies 85% inside the other and is at least 0.3 of
its size (a motorbike in front of a bus stays).

## Requirements
- Walking or running up to 5 m/s, at 2, 3 or 5 frames a second, through a crowd of 25: the same number
  for more than 90% of sightings (`test_runner_through_a_crowd_keeps_one_id`).
- Hidden from one camera but seen by another: the number is kept.
- Real video: no worse than the scores in [evaluation.md](evaluation.md).

## Why the 0.6 s limit
Without it, people who disappeared behind others had their number taken by a lookalike nearby. The
runner test still passed, but the held-out clip fell from 98.8% to 89.1%.

## Known limits
- Two people dressed alike who cross while hidden can swap numbers.
- Frame rate matters for runners. Aim for 5 frames a second or more.
- Calibration errors move people on the map. Nothing detects a camera that has been knocked.
