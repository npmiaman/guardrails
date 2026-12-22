# Evaluation

## Scores to beat
Measured 2026-12-21. "Right place" means within 2 m of where the person really was. WILDTRACK scores are the mean and range of
11 runs with slightly moved boxes, explained below. The Mac has not been measured that way yet. **Compare only with your own machine.**

| Test | What it is | Score |
|---|---|---|
| WILDTRACK tuning clip | Real video, dense crowd, 4 overlapping cameras, 38 people | **Windows, RTX 3050:** 76.8% right place (65 to 88), 8.9% wrong, 14.3% no position. **Mac:** one run, 82.8%, 6.1%, 11.1% |
| WILDTRACK second clip (`heldout`) | Next 30 s of the same square and cameras, 19 people. **Not unseen**, see below | **Windows, RTX 3050:** 88.7% right place (80 to 96), 4.3% wrong, 7.0% no position. **Mac:** one run, 98.5%, 0.5%, 1.0%. That was a lucky run: the same code gave 82.6% on Windows |
| Market-1501, automatic only | 1,534 cases, 6 real cameras, no ground calibration | 530 handoffs, 97.4% correct; 15.9% of later sightings linked; 0.9% of cases jumped to a stranger |
| Market-1501, simulated perfect operator | Same, with yes/no answers | 61.5% linked; 68.7% of cases fully right; 1.9 photos looked at per case |

How to read these:
- WILDTRACK is four overlapping cameras in one square. It tests crowds, not distance between cameras.
- **No score here comes from an unseen test set.** The second clip was called held-out, but a drop in its score (98.8% to 89.1%) led to the
  `SPRINT` limit in `site.py`, so it has been used for tuning. It is also the same place, cameras and half hour as the first,
  and cannot show how the system does somewhere new.
- **One run of either clip says little.** Each is 30 s with 38 and 19 people followed, and a single lost track moves the score
  by up to 13 points. Quote the spread below, not one number.
- For cameras far apart, Market-1501 is the honest guide: the system rarely picks the wrong person,
  but usually needs the operator.
- Nothing here tests night, rain, Indian streets, vehicles or a real hit-and-run.

## How steady the WILDTRACK scores are
Moving every box edge by about 1.5 pixels at random, 11 times, with everything else the same (Windows, RTX 3050, own detections):

| Clip | Code | Right place, mean (range) | Wrong place | No position |
|---|---|---|---|---|
| Tuning | Before | 76.7% (67 to 88) | 8.9% | 14.4% |
| Tuning | After | 76.8% (65 to 88) | 8.9% | 14.3% |
| Second | Before | 89.2% (82 to 96) | 4.2% | 6.6% |
| Second | After | 88.7% (80 to 96) | 4.3% | 7.0% |

"Before" is commit 2c81ac6. "After" fixes the original mark once its track is 5 s old, and lets old looks fade. Both ran on the
same 11 variations, so each can be compared with its own twin (mean difference in points, with its standard error):

| Clip | Right place | Wrong place | No position |
|---|---|---|---|
| Tuning | +0.2 (0.3) | 0.0 (0.2) | -0.1 (0.5) |
| Second | -0.5 (0.7) | +0.1 (0.4) | +0.4 (0.4) |

**So this fix shows no measurable gain here.** It is in because the code was wrong (a mark could drift to another person, issue
#6) and a test shows it. The 5 s was chosen after a first version did worse on the second clip, so that clip has been tuned
on for this too.

### Runs of the second clip
It should be run once per change, and each run noted here.

| Date | Code | Right place |
|---|---|---|
| 2026-12-21 | Before and after the runner fix | 98.8%, 98.5% |
| 2026-12-21 | 2c81ac6 on Windows | 82.6%; over 11 variations, see above |
| 2026-12-21 | Fixed mark, first version (mark frozen at once): not kept | 87.2% mean of 11, wrong place 5.2% (before: 89.2% and 4.2%) |
| 2026-12-21 | Fixed mark, as it is now | 88.7% mean of 11, wrong place 4.3% |
| 2026-12-21 | Another look model, 2 variations, see "Another person look model". Current model in the same runs: 88.5% | 68.3%; 90.2% with settings fitted on the tuning clip |

### An unseen test set is still needed
It must be another place, chosen before anyone looks at a score on it, never used to choose a setting, and run once per
release with the date, commit and score added here. The footage described at the end of this page would be best.

MEVA was reserved for this until 2026-12-21, when it was run as described next. **It is no longer unseen**, so another place is needed.

## Four new cameras: MEVA
`python -I eval/get_meva.py`, then `python eval/show_cameras.py data/meva/cameras.json <folder>`. Four real cameras in the USA, 2018-03-07,
17:00:55 to 17:02:20: G436 (a road) and G341 (a bus stop), G424 (car parks) and G336 (a drive) about 200 m away.

First run 2026-12-21 (Windows, RTX 3050), normal settings, and the vehicle number fix described in [tracking.md](tracking.md) already in.
That fix came from the demo clips. Nothing was tuned on MEVA. A second run gave the same tracks and cases. **This is not a score:** nobody has labelled who
is who, so the matches below were checked by eye, by the one who ran it.

| What | Result |
|---|---|
| Runs through | All 85 s, no faults, about 15 pictures a second over 4 cameras at image size 1600, drawing the video included |
| One number in both mapped cameras (G436, G341) | 3 found, all 3 right: a grey car, a white SUV, a person with red shoes. That person's number moved to someone else at a door 20 s later |
| Missed between them | At least one: a silver SUV that left G341 and entered G436 at 30 s got two numbers |
| Followed automatically (probability 0.9 or more) | 1, and it was **wrong**: from one road worker to another, 0.92, in the same camera. All wear the same vest and helmet |
| Suggested to the operator, for the person marked first | 3 sightings in the other camera, all 3 the same person, at 0.38 to 0.43 |
| Found by eye but not by the detector | People and cars far away, and many of the parked cars in the back row of G424 |

- **People in uniform are the weak spot this run shows.** The look model sees clothes. Check automatic follows of anyone in a uniform or a safety vest.
- Seven people were marked by a fixed rule (the first two in each camera in view for 3 s), not chosen.
- Only G436 and G341 have a homography, fitted to the site's 3D ground (half the ground points within 0.4 m and 0.6 m, 95%
  within 1.7 m and 2.4 m). G336 zooms during the clip, and G424 is metres out where it overlaps G436.
- The cameras are in step to about 0.5 s, because the file names give the start only to the second. This has not been measured.
- 85 s, in daylight. It is one more place, not proof for every place.

## Cameras that are not in step
WILDTRACK tuning clip, 2026-12-21, Windows. One camera is made late on purpose (`python eval/late_camera.py C1 2 0`), with the
boxes and looks of the current model. Mean of 12 runs: each of the 4 cameras in turn, times 3 variations of the boxes. In step,
the same 3 variations give 73.9% right place, 10.3% wrong, 15.8% no position.

| One camera late by | Right place | Wrong place | No position |
|---|---|---|---|
| 0.5 s | -0.3 points (standard error 1.9) | +0.5 (1.2) | -0.2 (1.2) |
| 1 s | -0.3 (1.6) | -0.4 (0.7) | +0.7 (1.3) |
| 2 s | -1.2 (1.5) | **+3.1 (1.2)** | -1.9 (0.8) |

- Up to 1 s, no difference can be seen in this clip. At 2 s there are more wrong places. The runs share cameras and variations,
  so the real uncertainty is larger than the standard errors say.
- With the right `delay_s` the score is exactly the in-step one (checked for each camera: C4 at 1 s, the others at 2 s). That is
  expected: it lines the same pictures up again. It shows that the setting works, not how well anyone can measure a delay.
- People here walk or stand. Fast vehicles move much further in a second, and were not tested.

## WILDTRACK, official test
This is the published test, so it can be set beside papers: 7 cameras, the last 40 annotated frames (1800 to 1995, two per second),
952 labelled positions of 41 people, on a 12 x 36 m area. **It is not the "right place" score at the top of this page.**
Measured 2026-12-21, Windows, RTX 3050.

| Method | IDF1 | MOTA | MOTP | MODA | ID switches |
|---|---|---|---|---|---|
| The live system's detector and tracker (813fdd9) | 49.1 | -88.2 | 78.5 | -97.0 | 21 |
| Same detector, new joining and tracking | 81.1 | 70.9 | 81.6 | 63.6 | 16 |
| Fine-tuned detector, same joining and tracking with its own settings | 75.0 | 75.0 | 82.8 | 69.6 | 11 |
| **Not ours:** TrackTacular's published weights, run here | 95.3 | 91.7 | 85.5 | 91.4 | 5 |
| Published: [EarlyBird](https://github.com/tteepe/EarlyBird) | 92.3 | 89.5 | | | |
| Published: [TrackTacular](https://github.com/tteepe/TrackTacular) | 95.3 | 91.8 | | | |
| Published: [MVTrajecter](https://arxiv.org/abs/2509.01157), the best we found | 96.5 | 94.3 | | | |

IDF1 says how well each person keeps one number. MOTA and MODA count mistakes, with and without identity, and fall below 0 when there are more
mistakes than people. The rows marked "Published" are copied from papers. TrackTacular's weights were also run here, once, with our
own code and its authors' settings, and gave the published score (raw detections: 92.1 MODA). They were trained on these 7 cameras, the test frames were used to pick them, and their
repository has no licence, so they are for comparison only and not part of this project.

- **The live system does not use this.** It needs exact calibration of every camera, and its settings (and the fine-tuned detector) come from this same square.
- The live tracker finds nearly everyone (28 of 952 missed within 1 m) but reports 2,667 positions for 952. It gives one person several marks and marks spots
  where nobody is labelled. In the one frame we looked at, that came from hidden feet and from people the dataset leaves unlabelled.
- What changed: boxes from all cameras are joined on the ground first, using both feet and head height. A spot loses points when
  a camera that should see somebody there does not. Then one tracker follows the joined spots, by movement only, without looks.
- Training used 1,129 images from frames 0 to 1595, and settings were chosen on frames 1600 to 1795. The test frames were scored three times: once per row
  above. The errors of the first row were also studied on them, before the new tracker's settings were chosen.
- **Validation promised more than the test gave.** Settings were searched on those 40 validation frames, which are also less crowded (16
  people per frame, the test has 24), so trust only the test column. They were not changed after the test was seen.

| | Validation IDF1 / MOTA | Same, 8 runs with boxes moved by about 1.5 pixels, mean (sd) | Test IDF1 / MOTA |
|---|---|---|---|
| Same detector, new joining and tracking | 90.8 / 85.7 | 89.8 (1.4) / 84.2 (1.2) | 81.1 / 70.9 |
| Fine-tuned detector | 92.2 / 85.4 | 91.1 (1.0) / 84.1 (1.2) | 75.0 / 75.0 |

- The fine-tuned detector makes fewer mistakes (35 false positions against 172) but misses more people (192 against 89), which breaks
  up tracks. Neither row is clearly better, and with 41 people a few points mean little.
- Training was stopped after 3 of 6 planned passes for lack of time. The averages the network keeps for normalising (batch norm) came out
  wrong, cause unknown, so `train/wildtrack_det.py norms` recomputes them from training frames. Without that step the detector misses most people.
- Same place, same half hour as the training data, as for the published methods. It says nothing about a new place.

```sh
python eval/wildtrack_official.py fetch                                    # about 3 GB
python eval/wildtrack_official.py run test out.csv                         # row 1
python eval/wildtrack_official.py look test boxes.pkl boxes                # row 2
python eval/wildtrack_tuned.py track boxes.pkl out.csv
python train/wildtrack_det.py data
python train/wildtrack_det.py train 6                                      # row 3; ours was stopped after 3
python train/wildtrack_det.py norms weights/wildtrack_yolo11s.pt weights/wildtrack.pt 84
python eval/wildtrack_tuned.py detect weights/wildtrack.pt test dets.pkl
python eval/wildtrack_tuned.py track dets.pkl out.csv trained
python eval/wildtrack_official.py score test out.csv                       # needs motmetrics 1.4.0 (pip install motmetrics)
```

## Is 90% really 90%?
`python eval/handoff_reliability.py` compares the probability the mesh gave each handoff with how often it was right, on both
WILDTRACK clips:

| Said | Handoffs | Average said | Right |
|---|---|---|---|
| 50 to 90% | 19 | 68% | 79% |
| 90% or more (followed without asking) | 12 | 95% | 83% |

**The stated probability looks too high above 90%, but twelve handoffs are too few to correct it with.** Most people never need a
handoff here, because calibrated cameras share track numbers. On Market-1501, with 531 automatic handoffs, 97.4% were right.
**Decision: `auto` stays at 0.9.** Raising or refitting it on twelve examples would be guessing. Repeat this on more video first.
The Market-1501 figure is from cut-out photos, so the video figure is the one to go by, small as it is. Until there is more, the
dashboard says "Strong match" (90% or more), "Likely" (50 to 90%) or "Possible", not a percentage it cannot back up.

## Person matching on the official Market-1501 test
The test everyone reports: 3,368 photos to look up among 19,732, one query at a time, photos of the same person from the same
camera ignored. `python eval/market_official.py <folder>`:

| Model | Rank-1 | mAP | Rank-1 / mAP after re-ranking |
|---|---|---|---|
| In use now (OSNet-AIN, trained on MSMT17 only) | 70.1% | 43.3% | |
| OSNet-AIN, trained by us on Market-1501 (`train/reid.py`) | 92.7% | 80.6% | 94.5% / 92.5% |
| **ViT-S/16, trained by us on Market-1501** (`train/reid_vit.py`) | **95.7%** | **90.5%** | 96.1% / 94.3% |
| For comparison, not ours: [PASS](https://github.com/CASIA-IVA-Lab/PASS-reID) ViT-S, the authors' weights scored here | 96.3% | 92.2% | 96.9% / 95.1% |
| Not ours: the same with taller photos (384 px) | 96.5% | 92.6% | 96.5% / 95.2% |
| Not ours: [SOLIDER](https://github.com/tinyvision/SOLIDER-REID) Swin-Base, the authors' weights scored here (published: 96.9% / 93.9%) | 96.8% | 93.9% | |
| Not ours: PASS at 384 px and SOLIDER together, equal weight | 97.3% | 94.4% | |

- Both of our models were trained on the 751 training people, and only the finished models were scored on the test photos. The
  OSNet recipe was tried first on 100 training people held back (60.5% to 90.3% mAP on them), then run once on all 751. The larger
  model uses its authors' settings, for a sixth as long and at twice the learning rate, and was run once. It was stopped and
  resumed, so a rerun will not give exactly the same model.
- Both start from weights trained on MSMT17, another labelled set of people, which most published scores do not.
- Scoring the PASS authors' weights gives their published 96.3% / 92.2%, so the scoring agrees with theirs. At 384 px they report
  96.8% / 92.6%: the mAP matches, rank-1 is 0.3 points lower here.
- The last row joins the vectors of two published models. The pair and the weights were written down before SOLIDER was scored. The
  scripts for running SOLIDER are not in this repository. Averaging with the mirror image gives our ViT-S 96.0% / 90.7%.
- Re-ranking (`eval/rerank.py`) uses all the test photos at once. The live system cannot do that, so go by the plain scores.
- An independent scorer, written separately from the published rules, gives the same numbers for the first two and for PASS.
- **The system does not use these models.** Tried on video, our OSNet put more people in the wrong place, see "Another person look
  model" below. The larger one has not been tried there.
## Vehicle tracking on traffic video
Real fixed cameras without ground calibration, so this tests `tracker.py`. Cars are tracked on movement alone.
Measured 2026-12-22, same detections (yolo11s at 1600 px; UVH-26 at 640 px for "typed"). IDF1 / MOTA / ID switches:

| Video | Ordinary camera, before -> after | Typed camera, before -> after |
|---|---|---|
| UA-DETRAC, 4 tuning videos (1,146 pictures, 5 a second) | 55.9 / 38.6 / 55 -> **86.4 / 75.2 / 10** | 78.0 / 66.5 / 35 -> **80.2 / 68.3 / 22** |
| UA-DETRAC, 4 videos run once at the end | 56.5 / 41.2 / 72 -> **84.2 / 72.0 / 28** | 78.9 / 71.4 / 52 -> **81.8 / 73.1 / 46** |
| VNTraffic (Hanoi junction, 17 s), run once | 56.9 / 42.9 / 68 -> **73.5 / 61.2 / 42** | 60.9 / 31.2 / 36 -> **60.0 / 33.8 / 41** (worse) |
| RoundaboutHD cameras 2-4 (4K, 10 min each, its own YOLOv12x detections), run once | 58.0 / 41.3 / 636 -> 58.2 / 41.6 / 581 | |

What changed: one box per vehicle across car, truck and bus; vehicles followed from 32 px instead of 64 (ordinary
camera; typed cameras already did); overlap with the predicted box counts for a match; a vehicle's possible place stops
growing after 0.5 s unseen. Most of the gain is the 32 px: at 64 only 44% of UA-DETRAC's vehicles were found.

- **The scores before 2026-12-22 were wrong.** This copy of UA-DETRAC does have its "ignore" areas, as boxes of class
  `ignored`, and they were scored as vehicles that are never found, and right finds inside them as mistakes (IDF1 about
  38% where it was 55%). Now, as in the official evaluation, boxes half or more inside such an area that match no
  labelled vehicle are left out: neither rewarded nor penalised (`fair` in `eval/traffic_tracking.py`).
- On UA-DETRAC, with perfect numbers on the same boxes, IDF1 would be 85.4% (ordinary) and 84.1% (typed): what is left is
  mostly vehicles not found, not wrong numbers.
- Typed cameras leave out two-wheelers and bicycles on UA-DETRAC, which does not label them.
- RoundaboutHD (University of Bath, 2025; the page states only "MIT" for software, no data licence) is 4K: the smallest size
  scales up to 64 px there, so only the matching changed. Camera 1 was used to choose settings, 2 to 4 only checked once.
  Its labels leave out the car park, which counts against every version alike. It gave 165 -> 200 new numbers started on
  the spot where another track ended within 2 minutes (parked or queuing vehicles renumbered): **worse**.
- Tried and not kept (tuning videos, 3 to 6 box variations, 5 and 2.5 pictures a second): a second pass for weak detections
  (helps the ordinary camera, hurts the typed one), flow direction learned from the traffic (no gain or worse), colour
  histograms (+0.1 point, and no pictures in RoundaboutHD's detections), ending a track on a jump in size (worse), a
  longer memory (worse), a long memory for vehicles that stood still (no measurable change; would hand a waiting car's
  number to the next car stopping on the same spot).
- Both label sets leave out some visible vehicles. Use the numbers to compare versions.
- **Speed:** on VNTraffic's densest pictures (up to 56 vehicles) the camera tracker takes about 40 ms a picture on one core,
  against 12 ms when it followed vehicles from 64 px only. The four demo cameras are calibrated and use `site.py`, which this
  does not change; a dense uncalibrated traffic camera at 5 pictures a second is not measured in the whole engine.
- **Vehicle look calibration, measured but not switched.** On RoundaboutHD's ReID photos (310 real vehicles, 4 cameras, 1,664
  photos), fitted across cameras on half the vehicles: llr = 14.9 * similarity - 7.1 (five other halves: 13.6 to 15.8, -6.4
  to -7.7). On the other half it beats the guess in use (12, -7): log loss 0.187 against 0.233, and on simulated CARLA
  0.214 against 0.248. But on UA-DETRAC, the same car at two places in one camera, it is much worse (0.79 against 0.43):
  different cars look more alike there. So `calibration.json` is unchanged; vehicles are still never followed automatically.

## Vehicle types on Indian roads
IISc's UVH-26 YOLO11-S, used by cameras with `"vehicle_types": true`, on 800 random UVH-26 validation images (Bengaluru CCTV,
9,433 vehicles), mAP50 / mAP50-95. It works best at 640 px, the size it was trained at: 52.1% / 41.7% over all types,
against 46.8% / 33.6% at 1280 px. IISc's paper gives 44.9% / 33.9% on its own 400 test images.

| Type | Vehicles | Score |
|---|---|---|
| Hatchback | 848 | 62.9% / 53.0% |
| Sedan | 465 | 52.7% / 46.3% |
| SUV | 373 | 35.9% / 30.3% |
| MUV | 207 | 42.8% / 38.2% |
| Bus | 228 | 74.0% / 54.9% |
| Truck | 380 | 44.1% / 26.9% |
| Three-wheeler | 1519 | 90.7% / 75.3% |
| Two-wheeler | 4646 | 90.2% / 66.0% |
| LCV | 509 | 68.7% / 53.6% |
| Mini-bus | 35 | 13.3% / 11.9% |
| Tempo-traveller | 43 | 56.7% / 48.1% |
| Bicycle | 101 | 62.4% / 47.4% |
| Van | 68 | 34.8% / 31.6% |
| Others | 11 | 0.0% / 0.0% |

On the types that yolo11s also knows (hatchback, sedan, SUV, MUV and van as car; LCV as truck; mini-bus and tempo-traveller as bus):

| Type | Vehicles | yolo11s at 1600 px | UVH-26 model at 640 px |
|---|---|---|---|
| Car | 1961 | 81.8% / 64.8% | 85.5% / 73.4% |
| Two-wheeler | 4646 | 47.9% / 16.4% | 90.2% / 66.0% |
| Bus | 306 | 54.8% / 42.1% | 74.8% / 55.7% |
| Truck | 889 | 56.3% / 40.6% | 71.6% / 51.5% |
| Bicycle | 101 | 27.4% / 8.0% | 62.4% / 47.4% |
| all | 7903 | 53.6% / 34.4% | 76.9% / 58.8% |

- The rare types (Others, Mini-bus, Van) are weak and rest on few vehicles. SUV and MUV are hard to tell apart from other cars.
- UVH-26 does not label every parked or distant vehicle, which counts against both models.
- UVH-26 draws a two-wheeler with its rider, COCO without, so part of yolo11s's low score there is a different idea of the box.
- 640 px was chosen over 1280 on these same images.
- On the UA-DETRAC videos run once, scored before the fix for unlabelled areas, a typed camera tracks at 51.4% IDF1 and 78 ID switches (two-wheelers left out, since they are
  not labelled there) with 55.7% of vehicles found, because it keeps vehicles from 32 px. With the old tracker: 33.8% and 286.
- It adds about 7 ms a frame in batches of 8 on an RTX 3050 (about 34 ms one frame at a time while the card is shared).

## Car brand and model
`guardrails/carmodel.py`: a small classifier on frozen SigLIP vectors, trained on 7,942 car photos from Indian roads (FGVD) and
1,682 from Wikimedia Commons. It knows 59 models. Tested on 1,906 FGVD cars that are not in training; rows below 'as filmed' are
the same photos made smaller, blurred and compressed. "Answers" is how often it is sure enough to say something:

| Width of the car | Brand, best guess | Model, best guess | Brand: answers, right | Model: answers, right |
|---|---|---|---|---|
| As filmed (median 236 px) | 78% | 66% | 56%, 91% | 38%, 91% |
| 200 px | 75% | 67% | 64%, 89% | 41%, 92% |
| 100 px | 56% | 44% | 23%, 90% | 13%, 93% |
| 60 px | 41% | 23% | never | never |

- FGVD holds some scenes twice, and its own split has 17% of test cars in training too. Those were taken out.
- Missing: Nexon, Punch, Tiago, Altroz, Seltos, XUV700 and most cars launched since 2019. A car nobody could name still got a
  brand 20% of the time and a model 6%. Amaze is often read as Dzire, and Dzire as Swift.
- FGVD is dashcam video, much of it from 2018. Night and high cameras are untested.
- It is a hint for the operator. It is never used for matching.

## Speed
Pictures a second, all cameras together, on an RTX 3050 Laptop (4 GB) on 2026-12-21, while other jobs were using the processor.
`python eval/speed.py 1280 960`:

| `image_size` | Detector alone, 1 / 4 at once | Whole system, 8 people in view: 1 / 4 / 8 cameras | Whole system, dense crowd: 1 / 4 / 8 cameras | Labelled people found |
|---|---|---|---|---|
| 1280 | 35 / 56 | 14 / 26 / 26 | 9 / 13 / 13 | 57.5% |
| 960 | 39 / 100 | 14 / 35 / 32 | 7 / 12 / 13 | 50.6% |

- At the default 5 pictures a second, this machine keeps up with about 5 cameras in an ordinary street at 1280, or 2 in a dense crowd.
- **The whole system does not reach 60 pictures a second here.** Only the detector does, at 960.
- A smaller picture misses more people, so the default stays at 1600. "Found" counts only people at least 64 pixels tall.
- A group size the graphics card has not seen before costs about 2.3 s once. People are now looked at in groups of 8, 32 or 64.
  Without that, 4 cameras in a dense crowd at 1280 managed 2 pictures a second, not 13.
- People who stand clear of everyone else are looked at only every 0.5 s. **What that does to accuracy at the default 5 pictures
  a second is not measured:** the WILDTRACK test runs at 2 a second, where nobody is skipped. Skipping there, with 1 s, made the
  second clip worse (4.3% to 6.0% wrong), so 1 s was not used.
- These speeds were measured before one correction: a new person now gets three looks before any are skipped.

## UCF-Crime
A public benchmark for spotting crimes in CCTV video. **This model is not wired into the live system.** The score is the usual one:
frame-level AUC over all 290 official test videos pooled together. 50% is guessing, 100% is perfect.

| Model | All 290 test videos | Within the 140 crime videos alone |
|---|---|---|
| Ours, 2026-12-21 (Windows, RTX 3050) | **83.31%** | **58.6%** |
| **Not ours:** VadCLIP's published weights on our features, run here | 85.74% | 65.18% |
| **Not ours:** VadCLIP's published weights and features, run here | 88.01% | 70.22% |
| [VadCLIP](https://arxiv.org/abs/2308.11681), as published | 88.02% | 70.23% |
| [SESAD](https://arxiv.org/abs/2607.10298), the best published score we found | 88.46% | |

**Ours is about 5 points below the best.** Running VadCLIP's weights gives its published score, so our scoring agrees with theirs.
Its training code keeps the version that does best on the test videos, and ours was chosen on training videos only, so its lead
may be partly luck. Our features also differ from what it expects (other crop, every 32 frames instead of 16), which probably costs it the
2.3 points between the two rows. SESAD's score is from its abstract; we did not run it.

How to read this:
- **It mostly tells crime videos from normal ones, not the moment of the crime.** Within the crime videos alone it is only
  somewhat better than guessing. Knowing perfectly which videos contain a crime, and nothing about when, would already score 81.6%
  on the main measure.
- It could not raise live alerts as it is: it compares each moment with the average of the whole video, and smooths over
  later frames too.
- **The official lists overlap.** Eight normal test videos (203, 217, 597, 603, 621, 634, 641 and 894) are the same files as
  training videos, and a few more look alike. We kept the lists as they are, as papers do. Without the eight our score could be
  as low as 82.7% (worked out, not run).
- One test score is on record (`test_scores.jsonl`). Do not tune on the test set: choose on training videos, then add a row here.

How it works: a small network on top of frozen CLIP ViT-B/16 features plus a coarse motion grid, one score per 32 frames. It is told
only whether a training video contains a crime, not when. It learned from 1,607 of the 1,610 official training videos, and saw at
most 20 short windows (32 frames) of each, or the whole video if it is shorter than that. `Arrest050`, `Assault017` and `Robbery077` have no features and were left out. Features and
settings were picked by 5-fold cross-validation on the training videos (97.2% AUC at telling crime videos from normal ones, slightly flattered: it is the best of 18 settings).
A first round of settings was stopped after four runs, also on training videos only. The test score is the average of 15 networks.

| Step | Notes |
|---|---|
| Get the lists | `Anomaly_Train.txt`, `Anomaly_Test.txt` and `Temporal_Anomaly_Annotation_for_Testing_Videos.txt` from [jinmang2/ucf_crime](https://huggingface.co/datasets/jinmang2/ucf_crime), folder `UCF_Crimes-Train-Test-Split`, into `data/crime/ucf_meta/` |
| Get the models | [openai/clip-vit-base-patch16](https://huggingface.co/openai/clip-vit-base-patch16) into `weights/crime_clip_b16/`, [facebook/dinov2-small](https://huggingface.co/facebook/dinov2-small) into `weights/crime_dinov2_small/` (compared, not picked). Also `pip install transformers==5.27.1` |
| `python train/ucf_bench_get.py index`, then `test`, then `train` | Downloads. The test videos alone are 8 GB |
| `python train/ucf_bench_extract.py` | Features. Needs an NVIDIA GPU |
| `python train/ucf_bench_clean.py` | Optional: deletes downloaded videos whose features are saved |
| `python train/ucf_bench_train.py select`, then `test clip` | Picks the settings, then trains and scores |

## Commands
| Command | Notes |
|---|---|
| `python -m pytest -q` | Unit tests. No data, weights or GPU needed. One drives the real page in Chrome, and is skipped without it |
| `python eval/wildtrack_e2e.py [heldout]` | Detections are cached. Add `--fresh` after changing the detector or look model, `--replay` when only `mesh.py` changed |
| `python train/reid.py full 3.5e-4 20` | Trains OSNet-AIN on Market-1501. Then `python eval/market_features.py weights/osnet_ain_market.pt data/market_trained` and `python eval/market_official.py data/market_trained` |
| `python train/reid_vit.py train <PASS MSMT17 weights> 20 <save as>` | Trains the larger model. Carries on if stopped. Then `embed <weights> 256 <folder>` and the official test |
| `python eval/rerank.py <folder> [f\|m]` | Official test after re-ranking. `m`: photo averaged with its mirror image |
| `python eval/market_mesh.py mesh 0.9 [human]` | Uses cached look vectors from `eval/market_features.py` |
| `python eval/late_camera.py <camera> <seconds> <delay_s>` | One camera late on purpose. Run `compare_looks.py` first, see the file |
| `python eval/show_cameras.py <cameras.json> <folder>` | Runs a site's recordings and makes one video of what the system saw in all cameras. Needs `ffmpeg` |
| `python check_footage.py <folder>` | Any film, no labels: asks a person about 20 people. See [footage.md](footage.md) |
| `python eval/prove_footage.py record <folder> <site>...` | Runs the system over the labelled sites. Then the same without `record` compares that check with the truth, `--strict` with a stricter truth |
| `python eval/next_camera.py heldout [cameras per km2]` | Which camera sees them next, on real journeys. See [predict.md](predict.md). Data from `python -I eval/get_journeys.py` |
| `python eval/dashboard_e2e.py <dir>` | Clicks through the real page in Chrome. Start `server.py` first. Passed 9 of 9 on 2026-12-21 (Windows, Chrome). The system followed by itself in that run, so "Yes" was not pressed there; `tests/test_server.py` covers it |
| `python eval/handoff_reliability.py` | How far to trust the stated probability. Run `wildtrack_e2e.py` on both clips first |
| `python eval/compare_looks.py` | Another person look model in the whole system, on both clips with moved boxes. Steps are in the file |
| `python eval/uvh26_val.py <weights> <size> <results.json>` | Vehicle types. Images from `python eval/get_uvh26.py 800 0` |
| `python eval/traffic_tracking.py <detections.pkl> <tune\|heldout\|mixed>` | Vehicle tracking. Videos from `python eval/get_traffic.py` |
| `python eval/speed.py` | Detector speed on this machine, and what each speed-up costs |

## Another person look model: not switched
Measured 2026-12-21 with `eval/compare_looks.py` (Windows, RTX 3050). `osnet_ain_market.pt` is our OSNet-AIN trained on the
Market-1501 training photos. It scores far higher on Market-1501 (92.7% rank-1, against 70.1%), the place it was trained on.
**Only 2 variations of each clip** (boxes as found, and moved once), so differences of a few points mean nothing here.

| Model, slope and offset | Tuning clip: right / wrong | Second clip: right / wrong | Automatic follows, both clips: judged / wrong |
|---|---|---|---|
| Current, 24.9 / -15.85 | 75.2% / 10.3% | 88.5% / 5.5% | 23 / 4 |
| New, same settings | 67.8% / 19.8% | 68.3% / 25.8% | 46 / 16 |
| New, 16.68 / -12.01 fitted on the tuning clip | 73.7% / 11.1% | 90.2% / 4.3% | 3 / 0 |

- **Never swap this file in without changing `calibration.json`.** Strangers look more alike to it on this video (median similarity
  0.66, against 0.56), and with the current settings 59% of stranger pairs count as more likely the same person (now: 16%).
- Do not fit it with `market_mesh.py`: that gives 51.64 / -35.22, because it was trained on those very photos.
- Fitted on the clip it does no better than the current model, and it hardly ever dares to follow by itself.

## Published models we tried
Measured 2026-12-21. Nothing was switched.

**Person detectors for crowds.** WILDTRACK tuning clip, 48 pictures, 684 labelled people at least 64 px tall:

| Model | Size | People found | Clear mistakes a picture | Time a picture, 4 at once |
|---|---|---|---|---|
| In use: yolo11s, from 0.4 | 1280 | 57.6% | about 0.27 | about 24 ms |
| [YOLO26s for crowds](https://huggingface.co/Rokayya/Crowd_Tracking_yolo26s_detector), from 0.5 | 960 | 70.5% | about 0.27 | about 12 ms |
| [YOLO26n, CrowdHuman](https://huggingface.co/wesjos/YOLO26n-Crowdhuman-FullBody-Detection), from 0.53 | 960 | 70.2% | 0.25 | about 16 ms |

On the second clip (624 people), checked once: yolo11s finds 57.1% and the crowd YOLO26s 78.2%, with the same limits and sizes.

- A "clear mistake" is a box that matches no label and no box of a differently trained detector. The labels leave out many real people.
- Before switching: tracking scores on both clips, vehicles (it only knows people, so a second model must still find them), and
  where the feet are (its boxes end lower, which moves people on the ground by about 0.2 m more).

**Vehicle matching.** A [ResNet50 trained on VeRi-776](https://huggingface.co/sarahcalixto/vehicle-reid-veri776) does worse than the model in use:

| Test | In use, rank-1 / mAP | ResNet50, rank-1 / mAP |
|---|---|---|
| Simulated street, several cameras, 100 vehicles | 75.5% / 67.9% | 55.5% / 36.8% |
| UA-DETRAC, one real camera, 154 vehicles | 29.2% / 38.9% | 27.6% / 37.2% |

## Getting data and weights
| What | How |
|---|---|
| Models | `./get_weights.sh` (Windows: run it in Git Bash, after creating `.venv`) |
| WILDTRACK | `python eval/get_wildtrack.py`, again with `heldout`, then `python eval/get_ground.py` |
| MEVA | `python -I eval/get_meva.py`: downloads about 0.7 GB, needs `ffmpeg`. CC BY 4.0, credit in the `cameras.json` it makes. Used once, see "Four new cameras: MEVA" |
| EPFL lab and terrace | `python -I eval/get_epfl.py`: about 630 MB. For research only, from [EPFL CVLab](https://www.epfl.ch/labs/cvlab/data/data-pom-index-php/). Only used to test `check_footage.py` |
| Real journeys | `python -I eval/get_journeys.py`: 300 MB. [GeoLife](https://www.microsoft.com/en-us/research/publication/geolife-gps-trajectory-dataset-user-guide/), non-commercial research only, and streets from OpenStreetMap (ODbL) |
| Market-1501 | [Lekim89/market1501](https://huggingface.co/datasets/Lekim89/market1501), unpacked into `data/market/`, then `python eval/market_features.py` |

The demo videos come from the WILDTRACK script. `guardrails/osnet_ain.py` is from
[deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid) (MIT) and `static/leaflet/` is
[Leaflet](https://leafletjs.com) 1.9.4 (BSD-2-Clause).

In progress: scripts for cameras with gaps between them (`eval/gap_e2e.py`), vehicle matching
(`eval/vehicle_*.py`) and plates (`eval/plates_eval.py`). They have no accepted scores yet.

## Footage we still need
Five to ten minutes from two to four neighbouring cameras in India, recorded at the same time, with
permission and with each camera's location. Best of all with someone acting out the target scene: out
of a car and into a crowd. No public dataset we found has that on fixed CCTV.

MEVA (above) answers part of this: real neighbouring cameras, recorded at the same time, with their locations. It is not India,
lasts 85 s, has no one acting out the scene, and does not say who is who across cameras.
