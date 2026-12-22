# Tracking in hard conditions

`eval/conditions.py` makes degraded copies of one labelled traffic video in memory, runs the detector and the camera tracker
on each exactly as `eval/traffic_tracking.py` does (yolo11s, ordinary camera, vehicles from 64 px, `tracker.py`), and scores
them with `eval/motmetrics_small.py`. It measures only; nothing was tuned on it.

```sh
python C:/dev/gr/tools/turn.py eval/conditions.py [video] [frames]   # default detrac_64_MVI_39271, first 150 frames; about 90 s
```

UA-DETRAC `detrac_64_MVI_39271` (a held-out video), first 150 labelled frames, 5 frames a second:

| Condition | IDF1 | MOTA | Found | ID switches | IDF1 vs clean |
|---|---|---|---|---|---|
| clean | 30.8% | 8.2% | 20.4% | 0 | |
| 1 of 3 frames kept (1.7 fps) | 19.5% | 2.2% | 19.0% | 17 | -11.3 pts |
| 1 of 5 frames kept (1 fps) | 22.0% | 1.2% | 19.3% | 7 | -8.8 pts |
| night (gamma 1.6, 30% light, noise sd 6) | 29.6% | 4.4% | 20.7% | 5 | -1.2 pts |
| rain (900 streaks, slight blur) | 30.6% | 7.5% | 20.8% | 2 | -0.2 pts |
| motion blur (15 px sideways) | 29.7% | 2.1% | 20.9% | 3 | -1.2 pts |
| JPEG quality 20 | 22.7% | -2.3% | 15.7% | 5 | -8.1 pts |
| JPEG quality 8 | 0.0% | 0.0% | 0.0% | 0 | -30.8 pts |

What fails worst:
- **Heavy compression.** At JPEG quality 8 the detector finds almost nothing (about 55 boxes a frame fall to 1 to 7, none of
  them a labelled vehicle of 64 px or more), so there is nothing to track. Quality 20 already loses a quarter of what is found.
  The frames are 960x540 and are enlarged to 1600 px for the detector, which enlarges the blocks too. A low-bit-rate camera
  stream is the most likely real case of this.
- **Low frame rate.** The detector sees the same pictures, so what is found barely moves, but the tracker loses vehicles
  between frames: 17 ID switches at 1.7 fps against none at 5 fps. The tracker expects frames close together.
- Night, rain and blur cost little IDF1 here, but blur and night halve MOTA or worse with the same share found, so they add
  wrong boxes or switches rather than losing vehicles.

How far to trust this:
- One video, 150 frames, one run. The degradations are made up and seeded, not filmed: real night has headlights, glare and
  a camera that changes exposure, and real rain has drops on the lens. Treat the rows as a ranking, not a forecast.
- Only about 20% of labelled vehicles are found even when clean, because an ordinary camera drops vehicles under 64 px. The
  conditions therefore only test large, near vehicles, the easiest ones; small far vehicles would likely suffer more.
- Low frame rate rows are scored on the kept frames only, so their ID switch counts come from fewer frames.
- The typed vehicle camera (UVH-26 model) was not measured. People are below.

## People: the whole multi-camera system

`eval/conditions_people.py` applies the same degradations to every picture of all four WILDTRACK cameras as the real
`Camera.read` returns it, so the detector, the look model and the shared ground tracker (`site.py`) all see the degraded
picture, and scores the result as `eval/wildtrack_e2e.py` does (mesh following at 0.9). It measures only; nothing was tuned on it.

```sh
python C:/dev/gr/tools/turn.py eval/conditions_people.py [condition ...]   # default all; about 2 min a condition on an RTX 3050
python C:/dev/gr/tools/turn.py eval/conditions_people.py clean night "1 of 3 frames" "jpeg q20"
```

WILDTRACK tuning clip, whole clip (60 moments, 2 pictures a second, 1920x1080), one run each, Windows, RTX 3050,
detections made fresh (no cache), commit 6da6b38 plus this script. "Right place" is within 2 m of where the person really was.

| Condition | People marked | Right place | Wrong place | No position | Right once moved >2 m | Wrong once moved >2 m | Right place vs clean |
|---|---|---|---|---|---|---|---|
| clean | 38 | 78.2% | 7.2% | 14.6% | 69.3% | 11.0% | |
| night (gamma 1.6, 30% light, noise sd 6) | 39 | 70.3% | 20.1% | 9.6% | 50.5% | 36.9% | -7.9 pts |
| JPEG quality 20 | 38 | 69.0% | 25.3% | 5.7% | 53.2% | 39.5% | -9.2 pts |
| 1 of 3 pictures kept (0.67 a second) | 15 | 77.4% | 12.2% | 10.4% | 50.0% | 26.3% | see caveats |

What fails worst:
- **Wrong place, not lost.** Night and JPEG quality 20 cost about 8 to 9 points of right place, which is inside the spread of
  single runs (65 to 88 on the clean clip, see specs/evaluation.md). What moves well outside it is **wrong place: 7% clean,
  20% at night, 25% at quality 20**, and once the person has moved away from where they were marked, 37% and 40% wrong against
  11%. "No position" falls at the same time. So the system does not lose people in bad pictures, it hands them to somebody
  else and keeps showing a confident position: the worse failure for an operator. Camera links to the wrong person go from 3
  to 20 (night) and 16 (quality 20). The likely cause is the look model, which matches people on degraded crops, but this was
  not separated out.
- **Low frame rate** at 0.67 pictures a second: right place holds, but wrong place nearly doubles and, once people moved,
  right falls from 69% to 50%. Only 15 people get marked (see caveats), so this row is the least certain.
How far to trust this:
- One run per condition, one 30 s clip. A single WILDTRACK run swings by several points with boxes moved by a pixel, so a
  right-place change under about 10 points means nothing on its own. The wrong-place rise at night and at quality 20 is two
  to three times the clean figure and is the one result here worth acting on; even that needs the 11 variations of
  specs/evaluation.md before it counts.
- People are marked from what the degraded system finds in the first 5 s, so a condition that hides people marks fewer, and
  perhaps easier, people. At low frame rate only 15 of 38 are marked: few pictures come in during the first 5 s, and a track
  needs several of them before it is reported. The low frame rate rows are scored only at the moments a picture came in, so
  they are scored on fewer moments and fewer people than the clean row.
- The degradations are the vehicle ones, unchanged. They were set for 960x540 traffic frames; WILDTRACK is 1920x1080, so the
  15 px blur and 900 rain streaks are milder here relative to the picture. The noise and the streaks are the same pattern in
  every picture and camera, which real noise and rain are not. All four cameras are degraded alike; in real life one camera
  is usually worse than the others.
- IDF1 is not given: the official WILDTRACK scorer runs on the official test split with its own tracker path
  (`eval/wildtrack_official.py`), not on this clip and the whole system, so it could not be reused here.
