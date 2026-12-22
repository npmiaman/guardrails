# Evaluation

## Scores to beat
Measured 2026-12-21. "Right place" means within 2 m of where the person really was.

| Test | What it is | Score |
|---|---|---|
| WILDTRACK tuning clip | Real video, dense crowd, 4 overlapping cameras, 38 people | 82.8% right place, 6.1% wrong place, 11.1% no position. Once they moved over 2 m: 74.1% right, 9.3% wrong |
| WILDTRACK held-out clip | Next 30 s, never used for tuning, 19 people | 98.5% right place, 0.5% wrong place, 1.0% no position. Once they moved over 2 m: 97.6% right, 0.5% wrong. (Before the runner fix: 98.8% right, 0.2% wrong) |
| Market-1501, automatic only | 1,534 cases, 6 real cameras, no ground calibration | 530 handoffs, 97.4% correct; 15.9% of later sightings linked; 0.9% of cases jumped to a stranger |
| Market-1501, simulated perfect operator | Same, with yes/no answers | 61.5% linked; 68.7% of cases fully right; 1.9 photos looked at per case |

How to read these:
- WILDTRACK is four overlapping cameras in one square. It tests crowds, not distance between cameras.
- The two WILDTRACK clips are 30 s each with 38 and 19 people followed. The held-out clip looks
  easier, so do not quote it alone.
- For cameras far apart, Market-1501 is the honest guide: the system rarely picks the wrong person,
  but usually needs the operator.
- Nothing here tests night, rain, Indian streets or a real hit-and-run.

## Commands
| Command | Notes |
|---|---|
| `python -m pytest -q` | Unit tests. |
| `python eval/wildtrack_e2e.py [heldout]` | Detections are cached. Add `--fresh` after changing the detector or look model, `--replay` when only `mesh.py` changed |
| `python eval/market_mesh.py mesh 0.9 [human]` | Uses cached look vectors from `eval/market_features.py` |
| `python eval/dashboard_e2e.py <dir>` | Clicks through the real page in Chrome. Start `server.py` first. **Has not yet passed in full** |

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
