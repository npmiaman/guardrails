"""Runs Guardrails on clips uploaded on the dashboard's camera demo, each clip one camera. Started by `npm run demo`.

The real models and tracker, unchanged. This only adds uploading, play, pause and start over, because Guardrails
itself plays a recording once and stops. It starts with no film: the page asks for clips. It listens on this
computer only: there is no login.
usage: python demo/engine.py <guardrails folder> [port]
"""
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root, port = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8010
sys.path.insert(0, root)
import cv2
import uvicorn
from fastapi import Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field
from guardrails.engine import Engine
from guardrails.mesh import Transit
from guardrails.predict import MODES, Past, Roads, expect
from guardrails.vision import Detector, Embedder
from guardrails.witness import understand
from server import make_app


# Everything that uses the graphics card runs on this one thread. Each new thread costs it several seconds to get going.
worker = ThreadPoolExecutor(1)

# Clips people upload. Outside the OneDrive folder, because films are large. Each upload gets a folder of its own:
# Windows will not delete a film that is still open, so the old one is removed only once it has stopped.
# One folder per engine (by port): starting a second engine, say to test, must not delete the clips the first is playing.
CLIPS = Path(tempfile.gettempdir()) / "guardrails-demo-clips" / str(port)
MAX_CLIPS, MAX_BYTES = 4, 4 * 2 ** 30           # more cameras than this is too slow on a laptop graphics card
KINDS = {"mp4", "mov", "m4v", "avi", "mkv", "webm"}
FFMPEG = shutil.which("ffmpeg")
# What operators did outside a film: trips taught to Next camera, witness words sent, clips uploaded. A film keeps its
# own audit.log beside its clips.
AUDIT = Path(__file__).parent / "audit.log"


def audit(**event):
    with AUDIT.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": time.time(), "by": "operator", "who": "unauthenticated", **event}) + "\n")


def load_models():
    detector, embed = Detector(), Embedder()
    detector.load(), embed.load()
    return detector, embed


class Unmapped(Transit):
    """Nobody knows where the clips were filmed, so nobody knows how long the walk between them takes, and it differs
    from clip to clip. Guardrails' own rule for cameras without a map distance then holds: a few seconds to several
    minutes are all about as likely, and the match rests on how the person looks. A trip the operator confirms
    still teaches it the real time."""

    def _reach(self, a):
        return {b: (share, None) for b, (share, _) in super()._reach(a).items()}


RED, GREEN, FONT = (0, 0, 230), (0, 190, 0), cv2.FONT_HERSHEY_SIMPLEX


def drawn(cam, offences):
    """Camera.picture, with whoever is being followed in a thick red box under a red label that says what they did.
    Everybody else keeps a thin green box. Drawn when somebody looks, as in Guardrails."""
    def picture():
        view = cam.view
        if view is None or view[2]:
            return view and view[2]
        frame, boxes, _ = view
        h, w = frame.shape[:2]
        r = 960 / w
        small = cv2.resize(frame, (960, int(h * r)))
        for tid, ((x1, y1, x2, y2), case, name) in sorted(boxes.items(), key=lambda b: b[1][1] is not None):     # red on top
            x1, y1, x2, y2 = (int(v * r) for v in (x1, y1, x2, y2))
            if not case:
                cv2.rectangle(small, (x1, y1), (x2, y2), GREEN, 2)
                kind = cam.tracks.get(tid, {}).get("kind", "person")
                label = f"{'Person' if kind == 'person' else 'Vehicle'} {tid}" + (f" {name}" if name else "")
                label = label.encode("ascii", "ignore").decode()
                (tw, th), _ = cv2.getTextSize(label, FONT, 0.45, 1)
                top = y1 - th - 6 if y1 - th - 6 >= 0 else y2
                cv2.rectangle(small, (x1 - 1, top), (x1 + tw + 6, top + th + 6), GREEN, -1)
                cv2.putText(small, label, (x1 + 2, top + th + 2), FONT, 0.45, (0, 0, 0), 1)
                continue
            cv2.rectangle(small, (x1, y1), (x2, y2), RED, 4)
            # OpenCV writes ASCII only
            text = f"CASE {case}" + (f": {offences[case]}" if case in offences else "")
            text = text.encode("ascii", "ignore").decode()
            (tw, th), _ = cv2.getTextSize(text, FONT, 0.6, 2)
            top = y1 - th - 10 if y1 - th - 10 >= 0 else y2
            cv2.rectangle(small, (x1 - 2, top), (x1 + tw + 10, top + th + 10), RED, -1)
            cv2.putText(small, text, (x1 + 4, top + th + 4), FONT, 0.6, (255, 255, 255), 2)
        view[2] = cv2.imencode(".jpg", small)[1].tobytes()
        return view[2]
    return picture


class Film(Engine):
    """An engine that waits for Play. The first picture is worked out at once, so there is something to see and to click."""

    def __init__(self, config, models):
        super().__init__(config)
        self.detector, self.embed = models          # loaded once at the start: that takes a while
        for kind in self.transit:                   # in place: the mesh holds this same table
            self.transit[kind] = Unmapped(self.graph, self.graph, kind)
        self.offences = {}                          # case -> what the operator says they did
        for cam in self.cameras.values():
            cam.picture = drawn(cam, self.offences)
        self.go = threading.Event()
        # a camera with delay_s < 0 starts that much later
        self.length = max(c.cap.get(cv2.CAP_PROP_FRAME_COUNT) / c.fps - c.delay for c in self.cameras.values())
        self.background = ThreadPoolExecutor(1)
        super().step()
        self.t += self.step_s

    def step(self):
        self.go.wait()
        if not self.stopping.is_set():
            super().step()

    def stop(self):
        self.stopping.set(), self.go.set()


def play(config):
    film = worker.submit(Film, config, models).result()
    film.ended = worker.submit(film.run)
    return film


class NoFilm:
    """Before any clips are uploaded. Guardrails' web server finds no camera, case or alert in it, and answers 404."""
    cameras, crops = {}, {}

    def state(self):
        return {"t": 0, "session": "none", "cameras": [], "cases": [], "alerts": [], "faults": []}

    def stop(self):
        pass

    def __getattr__(self, name):
        raise KeyError(name)


class Stage:
    """Stands in for the engine in Guardrails' own web server, so that the film can be started over or swapped."""

    def __init__(self):
        self.film, self.config, self.names = NoFilm(), None, {}
        self.pending = None                                         # folder that clips are being uploaded to
        self.change = threading.Lock()

    def __getattr__(self, name):
        return getattr(self.film, name)

    def state(self):
        f = self.film
        film = None if self.config is None else {"playing": f.go.is_set() and not f.ended.done(), "done": f.ended.done(),
                                                  "length": round(f.length, 1), "names": self.names, "offences": f.offences}
        out = {**f.state(), "film": film}
        for c in out["cameras"]:            # what each camera sees right now, for its caption
            cam = f.cameras.get(c["id"])
            kinds = [cam.tracks.get(tid, {}).get("kind") for tid in list(cam.boxes)] if cam else []
            c["people"], c["vehicles"] = kinds.count("person"), kinds.count("vehicle")
        return out

    def restart(self):
        if self.config:
            self.use(self.config, self.names)

    def use(self, config, names):
        """Stop the film and start one on `config`. If that fails, the old film comes back and the error is raised."""
        with self.change:
            old = self.film
            old.stop()
            try:
                self.film = play(config)
                self.config, self.names = config, names
            except Exception:
                self.film = play(self.config) if self.config else NoFilm()
                raise
            finally:
                for c in old.cameras.values():
                    c.cap.release()
            keep = {Path(self.config).parent, self.pending}
            for folder in CLIPS.glob("*"):
                if folder not in keep:
                    shutil.rmtree(folder, ignore_errors=True)


class Clip(BaseModel):
    slot: int = Field(ge=1, le=MAX_CLIPS)
    name: str = Field(default="", max_length=40)
    start: float = Field(default=0, ge=0, le=3600)      # second of the demo at which this clip begins


def prepare(raw, folder, slot):
    """Make an uploaded clip quick for OpenCV to read: upright, at most 1920 pixels a side, 30 pictures a second,
    no sound. Phones film in 4K, at 60 a second, in HEVC and turned on their side; that would play in slow motion.
    Without ffmpeg the clip is used as it is. Returns what the page shows about it."""
    out = folder / f"cam{slot}.mp4"
    if FFMPEG:
        done = subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(raw), "-an",
                               "-vf", "scale=w='min(1920,iw)':h='min(1920,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2",
                               "-fpsmax", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", str(out)],
                              capture_output=True, timeout=900)
        if done.returncode:
            out.unlink(missing_ok=True)
            raw.unlink(missing_ok=True)
            raise HTTPException(422, "This file could not be read as a video.")
        raw.unlink()
    else:
        out = raw.rename(folder / f"cam{slot}{raw.suffix}")
    cap = cv2.VideoCapture(str(out))
    try:
        ok, frame = cap.read()
        fps, frames = cap.get(cv2.CAP_PROP_FPS) or 25, cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if not ok:
        out.unlink(missing_ok=True)
        raise HTTPException(422, "This file could not be read as a video. An .mp4 file works best.")
    return {"slot": slot, "seconds": round(frames / fps, 1), "width": frame.shape[1], "height": frame.shape[0]}


def clip_config(folder, clips):
    """A cameras.json for uploaded clips. Guardrails wants a place for each camera; these are made up, a row of
    cameras in the order given, all linked to each other. Distances are not used: see Unmapped."""
    lat0, lon0, apart = 0.0, 0.0, 30.0
    cameras = []
    for i, c in enumerate(clips):
        source = next(folder.glob(f"cam{c.slot}.*"), None)
        if source is None:
            raise HTTPException(422, f"Clip {c.slot} was not uploaded")
        cameras.append({"id": f"cam{c.slot}", "lat": lat0, "lon": lon0 + i * apart / (111_320 * math.cos(math.radians(lat0))),
                        "source": source.name, "delay_s": -c.start})
    path = folder / "cameras.json"
    path.write_text(json.dumps({"_note": "Uploaded clips. Positions are made up and not used.",
                                "neighbours": max(1, len(cameras) - 1), "max_link_m": apart * len(cameras) + 1, "cameras": cameras},
                               indent=1), encoding="utf-8")
    return path


class Town:
    """The dashboard's own streets and cameras, for "where will they show up again?". Nothing to do with the film."""

    def __init__(self, folder=Path(__file__).parent.parent / "public" / "geo"):
        read = lambda name: json.loads((folder / name).read_text(encoding="utf-8"))
        self.roads = Roads(read("vidyavihar.json")["roads"])
        cameras = [c for c in read("cameras.json") if self.roads.nearest((c["lat"], c["lng"])) is not None]
        self.cameras = {c["id"]: (c["lat"], c["lng"]) for c in cameras}
        self.offline = {c["id"] for c in cameras if c.get("online") is False}
        self.places = {name if kind in name else f"{name} {kind}": (lat, lon) for name, kind, lon, lat in read("vidyavihar.json")["landmarks"]}
        # trips an operator confirmed: way of travelling, from, to, seconds, direction, camera before. No names, dates or pictures.
        self.file, self.change = Path(__file__).parent / "trips.json", threading.Lock()
        self.trips = json.loads(self.file.read_text(encoding="utf-8")) if self.file.exists() else []
        self.past = Past(self.trips)

    def remember(self, trips):
        with self.change:
            self.trips += trips
            new = self.file.with_suffix(".new")
            new.write_text(json.dumps(self.trips), encoding="utf-8")
            os.replace(new, self.file)
            self.past = Past(self.trips)


town = Town()
shutil.rmtree(CLIPS, ignore_errors=True)        # clips from an earlier run
models = worker.submit(load_models).result()    # now, so that the first clips start quickly
stage = Stage()
app = make_app(stage)


@app.get("/next")
def next_cameras(seen: str, waited: float = 0, mode: str = "walk", heading: float | None = None):
    """seen: camera@seconds,camera@seconds, oldest first. waited: seconds since the last one."""
    try:
        trail = [(c, float(t)) for c, t in (s.split("@") for s in seen.split(",")[-20:])]
    except ValueError:
        raise HTTPException(422, "seen must be camera@seconds,...")
    numbers = [waited, *(t for _, t in trail), *([heading] if heading is not None else [])]
    if mode not in MODES or any(c not in town.cameras for c, _ in trail) or not all(math.isfinite(n) and 0 <= n <= 1e6 for n in numbers):
        raise HTTPException(422, "unknown camera, way of travelling or time")
    if any(b < a for (_, a), (_, b) in zip(trail, trail[1:])):
        raise HTTPException(422, "sightings must be in order")
    r = expect(town.roads, town.cameras, trail, waited, mode, heading, town.offline, past=town.past)
    if r is None:
        raise HTTPException(404, "no streets there")
    area, total = [], 0.0       # the smallest patch of street that holds 80%
    for lat, lon, w in r["area"]:
        if total >= .8 or len(area) >= 3000:
            break
        area.append([round(lon, 5), round(lat, 5), round(w, 6)])
        total += w
    return {**r, "cameras": [{**c, "p": round(c["p"], 5)} for c in r["cameras"][:max(6, min(r["watch"], 40))]], "area": area,
            "trail": [[[round(x, 5), round(y, 5)] for y, x in way] for way in r["trail"]]}


@app.post("/next/learn")
def learn(mode: str = Body(), legs: list[tuple[str, str, float, float | None]] = Body(min_length=1, max_length=20)):
    """An operator says that this trip was real. legs: [from, to, seconds, compass degrees they left in or null]."""
    good = lambda a, b, s, h: a in town.cameras and b in town.cameras and 0 < s <= 7200 and (h is None or 0 <= h < 360)
    if mode not in MODES or not all(good(*leg) for leg in legs):
        raise HTTPException(422, "unknown camera, way of travelling, time or direction")
    audit(event="remember_trip", mode=mode, legs=legs)
    town.remember([[mode, *leg, legs[i - 1][0] if i else None] for i, leg in enumerate(legs)])     # and the camera before
    return {"trips": len(town.trips)}


one_at_a_time = threading.Lock()


@app.post("/witness")
def witness(text: str = Body(max_length=600), near: str = Body()):
    """What a witness said -> fields for the operator to check. Sends the words, and only those, to Claude."""
    if near not in town.cameras:
        raise HTTPException(422, "unknown camera")
    if not one_at_a_time.acquire(blocking=False):
        raise HTTPException(429, "still busy with the last one")
    try:
        audit(event="witness_words_sent", to="Claude", characters=len(text))     # not the words
        return understand(text, town.places, town.cameras[near])
    except ValueError as e:
        raise HTTPException(422, str(e))
    except (RuntimeError, OSError) as e:
        raise HTTPException(502, str(e))
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Claude took too long")
    finally:
        one_at_a_time.release()


@app.post("/clips/{slot}")
async def upload(slot: int, kind: str, request: Request):
    """One clip as the raw body, sent one at a time. Clip 1 starts a new set and the others join it.
    The file name is made here, never taken from the request."""
    kind = kind.lower()
    if not 1 <= slot <= MAX_CLIPS or kind not in KINDS:
        raise HTTPException(422, f"Clips 1 to {MAX_CLIPS}, as {', '.join(sorted(KINDS))}")
    if slot == 1:
        stage.pending = CLIPS / secrets.token_hex(6)
        stage.pending.mkdir(parents=True)
    elif stage.pending is None:
        raise HTTPException(409, "Send clip 1 first")
    folder, size = stage.pending, 0
    raw = folder / f"upload{slot}.{kind}"
    with raw.open("wb") as f:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BYTES:
                break
            f.write(chunk)
    if size > MAX_BYTES or size == 0:
        raw.unlink()
        raise HTTPException(413 if size else 422, "A clip can be at most 4 GB" if size else "The clip was empty")
    return await run_in_threadpool(prepare, raw, folder, slot)


@app.post("/cases/{case_id}/offence")
def offence(case_id: int, text: str = Body(max_length=60, embed=True)):
    """What the operator says the person in this case did, shown on the pictures and in the case's story. Empty: nothing."""
    film = stage.film
    if stage.config is None or case_id not in film.mesh.cases:
        raise HTTPException(404, "no such case")
    text = re.sub(r"\s+", " ", text).strip()
    if text:
        film.offences[case_id] = text
    else:
        film.offences.pop(case_id, None)
    for cam in film.cameras.values():          # draw the label now, also while paused
        if cam.view:
            cam.view[2] = None
    audit(event="offence", case=case_id, characters=len(text))      # not the words
    return {}


@app.post("/film/use")
def use_clips(cameras: list[Clip] = Body(min_length=1, max_length=MAX_CLIPS, embed=True)):
    """Play the clips just uploaded, each as one camera, in this order."""
    if stage.pending is None:
        raise HTTPException(409, "Upload the clips first")
    if len({c.slot for c in cameras}) < len(cameras):
        raise HTTPException(422, "The same clip twice")
    path = clip_config(stage.pending, cameras)
    names = {f"cam{c.slot}": re.sub(r"\s+", " ", c.name).strip() or f"Camera {i + 1}" for i, c in enumerate(cameras)}
    try:
        stage.use(str(path), names)
    except (RuntimeError, OSError) as e:
        raise HTTPException(422, f"These clips could not be played: {e}")
    stage.pending = None
    audit(event="own_clips", cameras=len(cameras))
    return {}


@app.post("/film/{action}")
def film(action: str):
    if stage.config is None:
        raise HTTPException(409, "Upload clips first")
    if action == "play":
        stage.film.go.set()
    elif action == "pause":
        stage.film.go.clear()
    elif action == "restart":
        stage.restart()
    else:
        raise HTTPException(404)
    return {}


print(f"Ready. Open the dashboard and choose Camera demo. (Engine: http://127.0.0.1:{port})", flush=True)
uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
stage.film.stop()
