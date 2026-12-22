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
