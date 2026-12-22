# Guardrails

AI over CCTV cameras that are linked by location. Mark a person on one camera and the system keeps
showing where they are as they move to the next cameras, including through a crowd.

Research prototype, non-commercial. A human confirms every alert. No face recognition.

## Set it up
You need Python 3.12, `git`, `curl`, `ffmpeg`, about 5 GB of free disk and ideally 16 GB of memory. Built
on an Apple Silicon Mac, and also tested on Windows 11 with an NVIDIA GPU: see the Windows notes in
[AGENTS.md](AGENTS.md#commands), and run `get_weights.sh` in Git Bash. Linux is untested.

```sh
git clone https://github.com/npmiaman/guardrails.git && cd guardrails
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./get_weights.sh                              # ready-made models, about 440 MB
.venv/bin/python eval/get_wildtrack.py        # demo videos, about 600 MB
.venv/bin/python server.py demo/cameras.json
```

No `python3.12` command? Install [uv](https://docs.astral.sh/uv/) and use `uv venv --seed --python 3.12 .venv` in its place.

Open http://127.0.0.1:8000 and click a person in any camera view to follow them.

## Use your own cameras
Copy `demo/cameras.json`, set each camera's `source` (a video file or an `rtsp://` address), `lat` and `lon`,
and start the server with that file. The other settings are in [specs/system.md](specs/system.md).
Keep camera passwords out of it: see `${NAME}` there.

## How good is it
**No score covers what this is meant for.** They come from pedestrians in daylight on one Swiss square and one campus. Night,
rain, Indian streets, vehicles and a real hit-and-run are untested, and hit-and-run alerts have only been tried on simulated
tracks, so leave `incidents` off. There is no test on a place the system has never seen.

Scores, how they were measured and what is untested: [specs/evaluation.md](specs/evaluation.md).

Working on the code? Start with [AGENTS.md](AGENTS.md).
