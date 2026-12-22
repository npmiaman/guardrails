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
- **There is no unseen test set.** The second clip was called held-out, but a drop in its score (98.8% to 89.1%) led to the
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
Real fixed cameras without ground calibration, so this tests `tracker.py`. Cars are tracked on movement alone. Before and
after the limit on how far a vehicle may be from where its speed puts it was tightened; same detections (yolo11s):

| Video | IDF1 | MOTA | ID switches |
|---|---|---|---|
| UA-DETRAC, 4 tuning videos | 26.8% -> 37.7% | 20.9% -> 21.6% | 105 -> 57 |
| UA-DETRAC, 4 videos run once at the end | 29.5% -> 42.7% | 24.7% -> 25.1% | 90 -> 91 |
| VNTraffic (Hanoi junction, 17 s), run once | 40.1% -> 60.3% | 45.0% -> 49.3% | 112 -> 49 |

- An ordinary camera ignores vehicles under 64 px tall, which is most of them here: only 27 to 30% of UA-DETRAC's labelled
  vehicle sightings are found (59% in VNTraffic). That caps IDF1.
- Both label sets leave out some vehicles that are visible (two-wheelers and far-away cars), which count as mistakes here. Use
  the numbers to compare versions, not as the true error rate.
- UA-DETRAC is China, VNTraffic Vietnam. We found no openly downloadable Indian fixed-camera video with track labels.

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
- On the UA-DETRAC videos run once, a typed camera tracks at 51.4% IDF1 and 78 ID switches (two-wheelers left out, since they are
  not labelled there) with 55.7% of vehicles found, because it keeps vehicles from 32 px. With the old tracker: 33.8% and 286.
- It adds about 7 ms a frame in batches of 8 on an RTX 3050 (about 34 ms one frame at a time while the card is shared).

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

## Commands
| Command | Notes |
|---|---|
| `python -m pytest -q` | Unit tests. No data, weights or GPU needed. One drives the real page in Chrome, and is skipped without it |
| `python eval/wildtrack_e2e.py [heldout]` | Detections are cached. Add `--fresh` after changing the detector or look model, `--replay` when only `mesh.py` changed |
| `python train/reid.py full 3.5e-4 20` | Trains OSNet-AIN on Market-1501. Then `python eval/market_features.py weights/osnet_ain_market.pt data/market_trained` and `python eval/market_official.py data/market_trained` |
| `python train/reid_vit.py train <PASS MSMT17 weights> 20 <save as>` | Trains the larger model. Carries on if stopped. Then `embed <weights> 256 <folder>` and the official test |
| `python eval/rerank.py <folder> [f\|m]` | Official test after re-ranking. `m`: photo averaged with its mirror image |
| `python eval/market_mesh.py mesh 0.9 [human]` | Uses cached look vectors from `eval/market_features.py` |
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
