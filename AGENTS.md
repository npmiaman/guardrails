# Guardrails: instructions for coding agents

AI over CCTV cameras linked by location. When someone is marked (by an operator, or by an alert the
operator confirms), keep showing where they are as they move from camera to camera, including through
a crowd. Perfect identity is not the goal; knowing where the person is now is.

Read the spec for the part you are changing before you change it:

| Spec | Covers |
|---|---|
| [specs/system.md](specs/system.md) | Goal, data flow, camera config, HTTP API, what is not built |
| [specs/tracking.md](specs/tracking.md) | The shared ground tracker and the per-camera tracker |
| [specs/mesh.md](specs/mesh.md) | Following a case between cameras, operator decisions |
| [specs/detection.md](specs/detection.md) | Alerts: road rules, hit-and-run, crime clips, number plates |
| [specs/evaluation.md](specs/evaluation.md) | Test sets, commands, the scores to beat |
| [specs/conditions.md](specs/conditions.md) | Tracking in night, rain, blur, low frame rate and heavy compression (made-up, measured only) |
| [specs/footage.md](specs/footage.md) | Checking it on film without labels, and how far that check can be trusted |
| [specs/predict.md](specs/predict.md) | Which cameras to watch after somebody is lost, and how well that works |
| [specs/privacy.md](specs/privacy.md) | What is stored and for how long, who sees it, permitted use |

## Commands

Run from the repo root.

```sh
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q                              # unit tests; no data, weights or GPU needed
.venv/bin/python server.py demo/cameras.json               # dashboard on http://127.0.0.1:8000
.venv/bin/python eval/wildtrack_e2e.py                     # real video, tuning clip
.venv/bin/python eval/wildtrack_e2e.py heldout             # real video, second clip (no longer unseen)
.venv/bin/python eval/market_mesh.py mesh 0.9              # handoff between separate cameras
.venv/bin/python eval/dashboard_e2e.py <screenshot dir>    # real Chrome; server must be running
```

On Windows, use `.venv\Scripts\python` wherever these files say `.venv/bin/python` or just `python`, and
set up with (PowerShell; the second line is the PyTorch build for NVIDIA GPUs, skip it without one;
keep its versions the same as in `requirements.txt`, or the third line replaces it with one that cannot use the GPU):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements-dev.txt
```

The dataset scripts also need `ffmpeg` on the PATH (Windows: `winget install Gyan.FFmpeg`).

Keep the project out of OneDrive and similar synced folders: `.venv/`, `weights/` and `data/` are several GB.

`data/`, `weights/` and videos are not in git. See "Getting data and weights" in
[specs/evaluation.md](specs/evaluation.md).

## Code map

| File | Job |
|---|---|
| `guardrails/engine.py` | Reads cameras, runs each step, owns alerts, crops, state and the audit log |
| `guardrails/vision.py` | Finding people and vehicles; look vectors for matching |
| `guardrails/site.py` | One tracker in metres shared by all ground-calibrated cameras |
| `guardrails/tracker.py` | Tracker for a single camera without ground calibration |
| `guardrails/mesh.py` | Cases, camera graph, handoff between cameras. Pure logic, no video |
| `guardrails/predict.py`, `guardrails/witness.py` | Which cameras to watch next, and a witness's words into fields (sends them to Claude; off by default). **Not used by the server yet** |
| `guardrails/rules.py` | Zone, wrong-way and stopped alerts |
| `guardrails/incidents.py`, `guardrails/plates.py` | Hit-and-run (off by default, see detection.md) and number plates (**not wired into the engine yet**) |
| `guardrails/carmodel.py` | Likely brand and model of a car, a hint for the operator (off by default) |
| `guardrails/calibration.py`, `.json` | Turns similarity into evidence. The engine and the scripts that measure it share this one file |
| `server.py`, `static/index.html` | Local API and the operator page |
| `eval/`, `train/`, `tests/` | Benchmarks and dataset fetchers, classifier training, unit tests |

## Rules

**Behaviour that must not change without the owner saying so**
- A human confirms every alert. The system never accuses anyone; alerts are suggestions.
- No face recognition.
- Follow automatically only at probability 0.9 or more. Below that, ask the operator.
- Vehicles are suggested, never followed automatically, until their calibration is measured.
- Travel times are learned only from sightings a human confirmed.
- Every operator action goes to the audit log.
- The server stays on 127.0.0.1. It has no login, and refuses any other address.

**Tracking changes**
- Measure before and after with the unit tests, both WILDTRACK clips and the Market benchmark. A new
  unit test passing is not enough: a fix for runners once passed its tests and cut the held-out
  score from 98.8% to 89.1%.
- Tune on the tuning clip only. Run `heldout` once, at the end, to check. It has influenced a design choice (`SPRINT`), so it is
  a second look, not proof on unseen data.
- One run of a WILDTRACK clip proves little: moving boxes by a pixel changes the score by several points. Compare before and
  after over the same set of about 10 small variations.
- Report the numbers you got, including the ones that got worse. Update the table in
  `specs/evaluation.md` when they change.

**Code**
- Positions are metres east/north of the first camera. Times are seconds since the engine started.
- `Mesh` and `Site` do no locking. Call them with `engine.lock` held where other threads can reach them.
- `Site` gives one track number to a person across all calibrated cameras; other cameras number their
  own. A track is identified by `(camera, track)` everywhere.
- Text shown on the page goes through `esc`. Camera ids and rule names can contain anything.
- Every fixed bug gets a test that fails without the fix.
- Plain, short code. No new dependency without a reason.

**Data**
- Never commit footage, datasets, weights, crops or `audit.log`.
- Treat downloads as untrusted: read them with `python -I`, never run code that ships with them, and
  load weights as plain tensors (see `eval/convert_osnet.py`).
- The project is non-commercial. YOLO11 (AGPL-3.0) and research-only datasets are fine on that
  basis and must be reviewed if that changes.

**Running things**
- Built and tested on a 16 GB laptop. Run heavy evaluations one at a time.
