# Guardrails

AI over CCTV cameras that are linked by location. Mark a person on one camera and the system keeps
showing where they are as they move to the next cameras, including through a crowd.

Research prototype, non-commercial. A human confirms every alert. No face recognition.

## Set it up
You need Python 3.12, `git`, `curl`, `ffmpeg`, about 6 GB of free disk (more while installing) and ideally 16 GB of memory.
Built on an Apple Silicon Mac, and also tested on Windows 11 with an NVIDIA GPU. Linux is untested.

On a Mac:

```sh
git clone https://github.com/npmiaman/guardrails.git && cd guardrails
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
./get_weights.sh                              # ready-made models, about 500 MB
.venv/bin/python eval/get_wildtrack.py        # demo videos, about 600 MB
.venv/bin/python server.py demo/cameras.json
```

No `python3.12` command? Install [uv](https://docs.astral.sh/uv/) and use `uv venv --seed --python 3.12 .venv` in its place.

On Windows, in PowerShell, outside OneDrive and similar synced folders. Skip the PyTorch line without an NVIDIA GPU:

```powershell
winget install Gyan.FFmpeg                    # if you have no ffmpeg; then open a new window
git clone https://github.com/npmiaman/guardrails.git
cd guardrails
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.venv\Scripts\python -m pip install -r requirements.txt
# now run ./get_weights.sh in Git Bash, in this folder, then come back here
.venv\Scripts\python eval/get_wildtrack.py
.venv\Scripts\python server.py demo/cameras.json
```

Open http://127.0.0.1:8000 and click a person in any camera view to follow them. The demo videos last 30 seconds, at 2 pictures
a second. After that the cameras show as offline; start the server again to replay them.

## Use your own cameras
Copy `demo/cameras.json`, set each camera's `source` (a video file or an `rtsp://` address), `lat` and `lon`,
and start the server with that file. The other settings are in [specs/system.md](specs/system.md).
Take out what only fits the demo: every `homography` (it would put people in the wrong place; use `ground_points` instead),
`max_link_m` (it links only cameras within 100 m) and, if the map server must not learn where your cameras are, `map_tiles`.
Keep camera passwords out of it: see `${NAME}` there.

**Does it work on your cameras?** You do not need labelled film to find out. Put one video per camera in a folder, recorded at the
same time, and run `python check_footage.py C:/my_videos`. It asks you about 20 people and 10 vehicles and then says what to trust and what to
change. More in [specs/footage.md](specs/footage.md).

Two settings are off unless you turn them on. The names they add are only shown to the operator, never used to match vehicles.
- `"vehicle_types": true` on a camera names Indian vehicle types, such as three-wheeler or tempo-traveller.
- `"car_models": true` for the whole site suggests a car's brand and model, on cameras with `vehicle_types`. It needs a graphics
  card and a file that is **not** in the download: [how to make it](specs/system.md#car-brand-and-model). Without that file the
  server does not start.

## Speed
The aim is about 30 pictures a second over all cameras together. On an RTX 3050 laptop (4 GB), with 4 cameras:

| `image_size` on each camera | Ordinary scene, 8 people in view | Dense crowd | People found in a dense crowd (64 pixels or taller) |
|---|---|---|---|
| 1280 | 26 a second | 13 | 57.5% |
| 960 | 35 a second | 12 | 50.6% |

So `"image_size": 960` reaches the aim in ordinary scenes, but **it finds fewer people**, and it does not help in a dense crowd. The
default stays at 1600, because smaller pictures miss more people; its speed has not been measured with the current code.

`fps` is how often each camera is looked at, 5 times a second unless you change it: 4 cameras need `"fps": 8` to get to about 30.
More in [specs/evaluation.md](specs/evaluation.md#speed).

## How good is it
**No score covers what this is meant for.** The scores for following people come from pedestrians in daylight on one Swiss
square and one campus. Vehicles were scored within one camera only, on traffic video from China and Vietnam, and their types on
photos from Bengaluru cameras. Following people at night, in rain or on Indian streets, following vehicles between cameras, and a
real hit-and-run are untested. Hit-and-run alerts have only been tried on simulated tracks, so leave `incidents` off.
There is no test on a place the system has never seen.

Scores, how they were measured and what is untested: [specs/evaluation.md](specs/evaluation.md).

Working on the code? Start with [AGENTS.md](AGENTS.md).
