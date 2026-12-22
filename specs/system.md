# System

## Goal
A driver hits someone, gets out and runs into a crowd. The operator should see where that person is
now, and keep seeing it as they pass from camera to camera. Losing them and saying so is acceptable.
Silently following the wrong person is not.

## Data flow
```
cameras -> detect people/vehicles -> look vector + ground position
        -> shared tracker (calibrated cameras) or per-camera tracker
        -> alerts (rules) -> operator confirms or marks someone -> case
        -> mesh follows the case across cameras -> dashboard map, shortlist, audit log
```
One process runs everything. "Mesh" means the linked graph of cameras, not software running on each
camera.

Each step takes one picture from every camera. The detector gets them all in one go, and so does the person matcher, which
is much faster than one after another. A person who stands clear of everyone else, where they stood in the last picture, is
looked at twice a second once they have had three looks; anyone else every time. The vehicle matcher runs beside this on the processor, four vehicles at a
time, so a vehicle's look arrives a step or more late.

Live streams use the newest frame and drop the rest. Video files are read in order with nothing
skipped, so they may play slower than real time.

## Camera config
JSON file, see `demo/cameras.json`.

| Key | Meaning |
|---|---|
| `cameras[].id`, `lat`, `lon`, `source` | Required. Source is a file next to the config, a stream URL or a device number. `${NAME}` in it is read from the environment |
| `cameras[].ground_points` | Optional, and the best way to calibrate: at least 4 of `[pixel x, pixel y, lat, lon]` on the ground |
| `cameras[].homography` | Optional instead: 3x3, image pixels to ground metres, in the frame described below |
| `cameras[].delay_s` | Optional, default 0: how many seconds later than the others this camera shows the same moment. See [below](#cameras-that-are-not-in-step) |
| `cameras[].image_size` | Optional, default 1600: long side given to the detector. Smaller is faster and misses more people: in a dense crowd 960 found 50.6% of them, 1280 found 57.5%. See "Speed" in [evaluation.md](evaluation.md) |
| `cameras[].vehicle_types` | `true` names vehicles by Indian type (three-wheeler, two-wheeler, hatchback, tempo-traveller...) with a second model, default off. See [tracking.md](tracking.md) |
| `cameras[].rules` | Optional alert rules, see [detection.md](detection.md) |
| `fps` | Pictures taken from every camera each second, default 5. More follows fast movement better and costs time: 4 cameras at 8 are 32 pictures a second. A machine that cannot keep up takes fewer; `python eval/speed.py` shows what this machine can do |
| `car_models` | `true` adds a likely brand and model, such as "Maruti Suzuki Swift?", to cars in cameras with `vehicle_types`. Default off. Needs a graphics card and `weights/carmodel.npz`, which you make yourself: see [below](#car-brand-and-model) |
| `neighbours` | Links per camera, default 3 |
| `max_link_m` | Longest link, default 800 |
| `links` | `[a, b, metres]`, for when the road is longer than the straight line |
| `incidents` | `true` turns on experimental hit-and-run alerts, default off. Needs ground-calibrated cameras |
| `auto` | Probability needed to follow without asking, default 0.9 |
| `map_tiles` | Street map address, such as `https://tile.openstreetmap.org/{z}/{x}/{y}.png`. Default none, because loading it tells that server where the cameras are |
| `retention` | `crops_minutes` (default 60) and `audit_days` (default: keep everything). See [privacy.md](privacy.md) |

**Camera passwords** do not belong in the config. Write `"rtsp://user:${CAM1_PASSWORD}@10.0.0.5/stream"` and set
`CAM1_PASSWORD` where the server runs; special characters are escaped for you. A missing variable stops the start.

**The ground frame** is metres, with x pointing east and y pointing north, and its origin at the `lat`, `lon` of the *first*
camera in the list. A homography made in any other frame (a site plan, a dataset) still tracks people correctly between
cameras that share it, but puts them in the wrong place on the map. Prefer `ground_points`, which cannot get this wrong. To
turn points into a homography yourself, convert each lat/lon with `to_metres` in `guardrails/site.py` and pass the pairs to
`cv2.findHomography`. On start, a camera whose picture lands more than 50 m from the camera gets a warning on the
dashboard; smaller mistakes are not noticed. The demo's homographies are in WILDTRACK's own frame, so its map is only a sketch.

Ground calibration is what makes crowds work. Calibrate every camera that can be.

### Cameras that are not in step
The shared ground tracker takes the pictures of one step to show one moment. A camera that is 1 s behind puts someone who walks
about 1.4 m from where the others see them. On the one clip we tried, up to 1 s made no measurable difference and 2 s led to more
wrong places: [evaluation.md](evaluation.md#cameras-that-are-not-in-step). So correct 2 s or more, and less where people or
vehicles move fast.

To measure it, find something quick that two cameras both see (a door closing, a foot landing, a phone showing a stopwatch) and
note when each shows it. Give the later camera the difference as `delay_s`. A camera that is early gets a negative number.
- Recordings: the camera's video is read that much further on.
- Live streams: the quicker cameras wait for the slowest, up to 5 s apart. The whole system then runs that much behind, and every
  waiting picture takes memory (about 6 MB at 1920 x 1080).
- The delay is taken as fixed. A camera whose clock drifts, or a stream whose delay changes, has to be measured again.

### Car brand and model
`car_models` needs `weights/carmodel.npz`, which `get_weights.sh` does not download. Without it, or without a graphics card, the
server does not start. To make it, put `IDD_FGVD.tar.gz` (2.8 GB) from [Zenodo](https://zenodo.org/records/7488960) in
`data/carmodels/fgvd/` and run, from the repo root:

```sh
./get_weights.sh car_models                  # 813 MB, in Git Bash on Windows
python -I eval/get_fgvd_crops.py
python -I eval/get_commons_cars.py          # photos from Wikimedia Commons
python eval/carmodel_embed.py fgvd
python eval/carmodel_embed.py commons
python eval/carmodel_embed.py text
python eval/carmodel_eval.py --save
```

It names only hatchbacks, sedans, SUVs and MUVs, and only when sure enough. How often it is right, and which cars it does not
know: [evaluation.md](evaluation.md).

## HTTP API
| Call | Does |
|---|---|
| `GET /state` | Time, cameras, links, all waiting alerts and how many expired, cases (open ones first kept, 30 at most), faults, and each camera's frame rate and health |
| `GET /view/{cam}` | Latest annotated frame |
| `GET /crop/{cam}/{track}` | Best picture of a track |
| `POST /mark/{cam}?x=&y=` | Follow whoever is at, or just beside, that point (0..1). `case` is null if nobody is |
| `POST /alerts/{id}?confirm=` | Confirm and follow, or dismiss |
| `POST /cases/{id}/judge?cam=&track=&same=` | Yes or no to a sighting |
| `POST /cases/{id}/close` | Stop following |
| `POST /errors/acknowledge` | The operator has seen the faults. One that is still happening comes back |

Unknown items return 404; a sighting that can no longer be accepted returns 409. Requests must be
addressed to `127.0.0.1` or `localhost`, and POSTs from another website's page are refused.

## When something fails
A failing camera or model does not stop the others. If the vehicle look model fails, vehicles are still tracked but not
matched between cameras. The dashboard names the part, the error and how often it happened, until the operator presses
"Seen it", and marks a camera as failing. It also shows each camera's frame rate, and says so below 1.8 a second. The
tracker is tested at 2 and up. For a recording the rate is counted in the video's own time.

An alert nobody answers expires after 15 minutes, when its track is forgotten too. At most 200 wait at once. The dashboard
says how many expired, and the audit log has each one.

## Audit log
`audit.log`, next to the config: one JSON object per line. `session` is different for every run; case, alert and track
numbers are only unique together with it. `by` is `operator` or `system`, and `who` stays `unauthenticated` until there is a
login.

| `action` | Meaning |
|---|---|
| `start` | A run began, with its cameras |
| `alert`, `alert_expired` | Raised by the system; nobody answered |
| `confirmed`, `dismissed` | The operator's answer |
| `open`, `close`, `lost` | A case began, was closed, or had no sighting for 600 s |
| `accept` | The case moved to another track. Has `from_cam`, `p`, and the `look` and `fit` that gave it |
| `same_track` | Another calibrated camera sees the same track |
| `reject` | The operator said no. `dropped` is how many sightings that removed |
| `error`, `acknowledge`, `audit_purged` | Faults, and entries removed by age |

An operator action that had no effect is still logged, with `"changed": false`.

## Remote access
Not supported. There is no login, so `server.py` refuses to listen on any address but this machine's own. Do not work
around that with a proxy or tunnel: whoever reaches the port can follow people. It needs per-operator login and roles first.

## Not built
- Login, roles, remote access, encryption of stored data
- Storage: cases and tracks are lost on restart. Only the audit log is on disk
- Running parts on several machines
- Crime clips and number plates in the live engine
