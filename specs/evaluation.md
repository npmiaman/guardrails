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
| `python eval/market_mesh.py mesh 0.9 [human]` | Uses cached look vectors from `eval/market_features.py` |
| `python eval/dashboard_e2e.py <dir>` | Clicks through the real page in Chrome. Start `server.py` first. Passed 9 of 9 on 2026-12-21 (Windows, Chrome). The system followed by itself in that run, so "Yes" was not pressed there; `tests/test_server.py` covers it |
| `python eval/handoff_reliability.py` | How far to trust the stated probability. Run `wildtrack_e2e.py` on both clips first |
| `python eval/speed.py` | Detector speed on this machine, and what each speed-up costs |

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
