"""Reads every camera, tracks inside each one, and feeds finished evidence to the mesh."""
import json
import math
import os
import re
import secrets
import threading
import time
import traceback
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

from . import calibration
from .incidents import Incidents
from .mesh import Mesh, Transit, build_graph
from .rules import Rules
from .site import Ground, Site, to_metres
from .tracker import Tracker
from .vision import Detector, Embedder

CAR_TYPES = {"Hatchback", "Sedan", "SUV", "MUV"}       # types that carmodel.py was trained on
CALIBRATION = calibration.load()        # (slope, offset) per kind: similarity -> log likelihood ratio
MIN_OBS = 3            # looks needed before a track may be matched
OFFLINE_AFTER = 10.0   # s without a frame
FORGET = 900.0         # s, how long a track that left, or an alert nobody answered, is kept
FADE = 0.9             # weight of a track's earlier looks at each new one: a swapped track recovers instead of staying mixed
LOOK_AGAIN = 0.5       # s between looks at a person who stands clear of everyone else. 1 s put more people in the wrong place
MAX_ALERTS = 200       # waiting at once. Beyond that the oldest expire, and that is logged and shown
MIN_FPS = 1.8          # the tracker is tested at 2 frames a second and up; leaves room for uneven timing
LATE = 5.0             # s, most that live cameras may be apart: pictures of the quick ones wait in memory for the slowest
FAR = 50.0             # m. A camera whose picture lands further than this from the camera is set up wrong


def with_secrets(source):
    """Fill in ${NAME} from the environment, so that camera passwords stay out of the config file.
    Inside an address the value is escaped; a variable that holds the whole address is used as it is."""
    def fill(m):
        if m[1] not in os.environ:
            raise RuntimeError(f"camera source needs the environment variable {m[1]}, which is not set")
        return os.environ[m[1]] if m[0] == source else quote(os.environ[m[1]], safe="")
    return re.sub(r"\$\{(\w+)\}", fill, source) if isinstance(source, str) else source


def _overlap(a, b):
    """Shared area over total area, for every box of a with every box of b."""
    a, b = a[:, None], b[None]
    w = np.clip(np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]), 0, None).prod(-1)
    return w / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - w)


def big_enough(box, px=64):
    """Smaller than 64 px tall cannot be recognised again. Vehicles are still followed down to vehicle_px."""
    return box[3] - box[1] >= px and box[2] - box[0] >= px * 3 // 8


def vehicle_px(height):
    """Smallest vehicle followed, in pixels: 32 in pictures up to 1080 high, more in taller ones, where 32 px is far off and
    vehicles that small mostly stand in car parks. At 64 only 27-30% of UA-DETRAC's vehicles were followed (eval/traffic_tracking.py)."""
    return round(32 * max(1, height / 1080))


def one_box_each(raw):
    """The detector may find one vehicle as both car and truck, which made two boxes and two numbers. Keep the surer box
    where two vehicle boxes overlap by half, or one lies 85% inside the other and is not much smaller (a motorbike in front
    of a bus stays). People are left alone. raw: [(kind, confidence, box, ...)]"""
    cars = sorted((r for r in raw if r[0] == "vehicle"), key=lambda r: -r[1])
    kept = []
    for r in cars:
        b = np.array(r[2], float)
        if kept:
            k = np.array([x[2] for x in kept], float)
            w = np.clip(np.minimum(b[2:], k[:, 2:]) - np.maximum(b[:2], k[:, :2]), 0, None).prod(1)
            a, ka = (b[2:] - b[:2]).prod(), (k[:, 2:] - k[:, :2]).prod(1)
            small = np.maximum(np.minimum(a, ka), 1)
            if np.any((w / np.maximum(a + ka - w, 1) > 0.5) | ((w / small > 0.85) & (small >= 0.3 * np.maximum(a, ka)))):
                continue
        kept.append(r)
    return [r for r in raw if r[0] != "vehicle"] + kept


class Camera:
    def __init__(self, cfg, root, origin):
        self.id, self.cfg, self.src = cfg["id"], cfg, with_secrets(cfg["source"])
        self.live = isinstance(self.src, int) or "://" in self.src
        if not self.live:
            self.src = str(root / self.src)
        self.cap = cv2.VideoCapture(self.src)
        if not self.live and not self.cap.isOpened():
            raise RuntimeError(f"{self.id}: cannot open {cfg['source']}")     # never the filled-in address
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.delay, self.hold, self.waiting = float(cfg.get("delay_s", 0)), 0.0, deque()     # hold: s a live picture waits, see Engine
        self.ground, self.tracker, self.rules = Ground(cfg, origin), Tracker(CALIBRATION), Rules(cfg.get("rules"))
        self.tracks, self.boxes, self.view = {}, {}, None      # view: [frame, {track: (box, case, type)}, jpeg once drawn]
        self.latest, self.pos, self.done, self.last_ok = None, 0, False, time.time()
        self.times, self.failed = deque(maxlen=1000), -math.inf       # when frames were processed; when work on one last failed
        self.warning = self._misplaced(origin)
        if self.live:
            threading.Thread(target=self._grab, daemon=True).start()

    def _misplaced(self, origin):
        """A homography in another frame than metres east/north of the first camera puts people in the wrong
        place on the map without any error. This catches gross mistakes, not small ones."""
        w, h = self.cap.get(cv2.CAP_PROP_FRAME_WIDTH), self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if "homography" not in self.cfg or not (w and h):
            return None
        away = math.dist(self.ground._map(w / 2, h - 1), to_metres((self.cfg["lat"], self.cfg["lon"]), origin))
        return None if away <= FAR else (f"map position is probably wrong: the ground in front of this camera comes out {away:.0f} m "
                                         "from it. See homography in specs/system.md")

    def picture(self):
        """Latest picture with boxes, as a jpeg. Drawn when somebody looks at it, because that is a good part of the work."""
        view = self.view
        if view is None or view[2]:
            return view and view[2]
        frame, boxes, _ = view
        h, w = frame.shape[:2]
        r = 960 / w
        small = cv2.resize(frame, (960, int(h * r)))
        for (x1, y1, x2, y2), case, name in boxes.values():
            x1, y1, x2, y2 = (int(v * r) for v in (x1, y1, x2, y2))
            colour = (0, 0, 255) if case else (0, 200, 0)
            cv2.rectangle(small, (x1, y1), (x2, y2), colour, 4 if case else 2)
            text = " ".join(filter(None, [case and f"CASE {case}", name]))
            if text:
                cv2.putText(small, text, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 if case else 0.5, colour, 2 if case else 1)
        view[2] = cv2.imencode(".jpg", small)[1].tobytes()
        return view[2]

    def rate(self, t):
        """Frames a second reaching the tracker over the last 10 s, or None before that is known."""
        times = [x for x in list(self.times) if t - x <= 10]
        return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 2 and times[-1] - times[0] >= 2 else None

    def _grab(self):
        """Keep only the newest frame so a slow model never falls behind; reconnect on failure."""
        while True:
            ok, frame = self.cap.read()
            if ok:
                self.latest, self.last_ok = frame, time.time()
            else:
                time.sleep(2)
                self.cap.release()
                self.cap = cv2.VideoCapture(self.src)

    @property
    def offline(self):
        return self.done or (self.live and time.time() - self.last_ok > OFFLINE_AFTER)

    def read(self, t):
        if self.live:
            frame, self.latest = self.latest, None
            if frame is not None:
                self.waiting.append((t, frame))
            frame = None
            while self.waiting and self.waiting[0][0] <= t - self.hold + 1e-6:
                frame = self.waiting.popleft()[1]
            return frame
        t += self.delay                     # a late recording shows this moment further on
        if t < 0 or self.done or self.pos > t * self.fps + 1e-6:   # next frame is not due yet
            return None
        while self.pos < round(t * self.fps) and self.cap.grab():
            self.pos += 1
        ok, frame = self.cap.read()
        self.pos += 1
        self.done = not ok
        return frame if ok else None


class Engine:
    def __init__(self, config_path, step_s=None, realtime=True):
        path = Path(config_path).resolve()
        cfg = json.loads(path.read_text(encoding="utf-8"))
        origin = cfg["cameras"][0]["lat"], cfg["cameras"][0]["lon"]
        self.cameras = {c["id"]: Camera(c, path.parent, origin) for c in cfg["cameras"]}
        live = [c for c in self.cameras.values() if c.live]
        for c in live:          # everyone waits for the slowest camera, so that one step shows one moment
            c.hold = max(o.delay for o in live) - c.delay
            if c.hold > LATE:
                raise RuntimeError(f"{c.id}: delay_s is {c.hold:g} s apart from another camera, at most {LATE:g} can be bridged")
        self.detector = Detector()
        self.graph = build_graph(cfg["cameras"], cfg.get("neighbours", 3), cfg.get("max_link_m", 800), cfg.get("links", []))
        self.transit = {k: Transit(self.graph, self.graph, k) for k in CALIBRATION}
        self.mesh = Mesh(self.transit, CALIBRATION, auto=cfg.get("auto", 0.9),
                         site=[c.id for c in self.cameras.values() if c.ground.H is not None])
        self.site = Site(CALIBRATION)
        self.incidents = Incidents() if cfg.get("incidents") else None      # experimental, see specs/detection.md
        self.embed = Embedder()
        self.car_models = None          # brand and model as a hint; needs a GPU, 0.2 GB, and "vehicle_types" on the camera
        if cfg.get("car_models"):
            from .carmodel import CarModel
            self.car_models = CarModel()
        self.crops, self.crop_t = OrderedDict(), {}     # (cam, track) -> jpeg, newest 5000; -> when last seen
        self.votes = OrderedDict()      # track (see _key) -> {"type": {name: weight}, "model": {...}}, newest 20000
        self.alerts, self.next_alert, self.expired = [], 1, 0        # waiting for the operator; how many nobody answered
        self.audit, self.session = path.parent / "audit.log", secrets.token_hex(6)
        self.map_tiles = cfg.get("map_tiles")           # none unless asked for: tiles tell their server where the cameras are
        keep = cfg.get("retention", {})
        self.crop_s, self.audit_days = 60 * keep.get("crops_minutes", 60), keep.get("audit_days")
        self.step_s, self.realtime, self.t = step_s or 1 / cfg.get("fps", 5), realtime, 0.0
        self.readers = ThreadPoolExecutor(min(len(self.cameras), 8))
        self.background, self.looking = None, None      # run() looks at vehicles on the side: (job, [(cam, track)])
        self.lock, self.took, self.tidied, self.stopping = threading.Lock(), None, -math.inf, threading.Event()
        self.faults, self.fault_lock = {}, threading.Lock()          # part that failed -> what and how often, until acknowledged

    def log(self, by="system", **event):
        """One line per event. `session` differs for every run; with it, case, track and alert numbers are unique.
        `who` stays "unauthenticated" until there is a login."""
        with self.audit.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"at": time.time(), "session": self.session, "t": round(self.t, 1), "by": by,
                                **({"who": "unauthenticated"} if by == "operator" else {}), **event}) + "\n")

    def _flush(self):
        """Write what happened to cases since last time. Hold the lock."""
        events, self.mesh.events = self.mesh.events, []
        for e in events:
            self.log(**e)

    def _fault(self, part, e, cam=None):
        """Something failed: keep the rest going, and keep saying so until the operator has seen it."""
        text = f"{type(e).__name__}: {e}"
        if cam:
            cam.failed = self.t
        with self.fault_lock:
            f = self.faults.get(part)
            if f is None or f["error"] != text:         # the first time only: it may repeat on every frame
                traceback.print_exception(type(e), e, e.__traceback__)
                self.log(action="error", part=part, error=text)
            self.faults[part] = {"part": part, "error": text, "count": f["count"] + 1 if f else 1,
                                 "first": f["first"] if f else round(self.t, 1), "last": round(self.t, 1)}

    def acknowledge(self):
        """The operator has seen the errors. One that is still happening comes straight back."""
        with self.fault_lock:
            seen, self.faults = self.faults, {}
        with self.lock:
            self.log("operator", action="acknowledge", errors=list(seen.values()), **({} if seen else {"changed": False}))

    def step(self):
        offline = {c.id for c in self.cameras.values() if c.offline}
        with self.lock:
            for tr in self.transit.values():
                tr.set_offline(offline)
        self._collect_looks()
        frames = []
        for cam, job in [(c, self.readers.submit(c.read, self.t)) for c in self.cameras.values()]:
            try:        # one camera failing must not stop the others
                frame = job.result()
                if frame is not None:
                    frames.append((cam, frame))
                elif cam.offline:
                    cam.boxes = {}
            except Exception as e:
                self._fault(cam.id, e, cam)
        seen = self._look(self._find(frames))
        shared = {cam.id: found for cam, _, found in seen if cam.ground.H is not None}
        if shared:
            try:
                self.site.update(self.t, shared)
            except Exception as e:
                self._fault("shared tracker", e)
        for cam, frame, found in seen:
            try:
                if cam.id not in shared:
                    for d, tid in zip(found, cam.tracker.update(self.t, found)):
                        d["id"] = tid
                self._process(cam, frame, [d for d in found if d.get("id") is not None])
                cam.times.append(self.t)
            except Exception as e:
                self._fault(cam.id, e, cam)
        self._look_on_the_side(seen)
        with self.lock:
            if self.incidents:
                try:
                    self._hit_and_run([(cam.id, d) for cam, _, found in seen if cam.id in shared for d in found])
                except Exception as e:
                    self._fault("hit-and-run alerts", e)
            self.mesh.tick(self.t)
            self._flush()
            self._tidy()

    def _tidy(self):
        """Drop alerts nobody answered and pictures older than the limits. Hold the lock."""
        old = [a for i, a in enumerate(self.alerts) if self.t - a["t"] > FORGET or i < len(self.alerts) - MAX_ALERTS]
        if old:
            gone = {a["id"] for a in old}
            self.alerts = [a for a in self.alerts if a["id"] not in gone]
        for a in old:
            self.log(action="alert_expired", alert=a["id"], cam=a["cam"], track=a["track"], rule=a["rule"])
        self.expired += len(old)
        if self.t - self.tidied < 60:
            return
        self.tidied = self.t
        needed = self.mesh.claimed | {(a["cam"], a["track"]) for a in self.alerts}
        for key in [k for k, t in self.crop_t.items() if self.t - t > self.crop_s and k not in needed]:
            self.crops.pop(key, None), self.crop_t.pop(key)
        for cam in self.cameras.values():       # a camera that went offline is not processed, so it cannot tidy up itself
            self._forget(cam)
            if cam.times and self.t - cam.times[-1] > self.crop_s:
                cam.view = None
        used = {self._key(*k) for k in needed} | {self._key(c.id, tid) for c in self.cameras.values() for tid in c.tracks}
        for key in [k for k in self.votes if k not in used]:
            del self.votes[key]

    def _forget(self, cam):
        for tid in [k for k, v in cam.tracks.items() if self.t - v["last"] > FORGET]:
            del cam.tracks[tid]
            cam.rules.forget(tid)

    def purge_audit(self):
        """Delete audit entries older than retention.audit_days. Without that setting everything is kept."""
        if self.audit_days is None or not self.audit.exists():
            return
        with self.lock:
            lines, limit = self.audit.read_text(encoding="utf-8").splitlines(), time.time() - 86400 * self.audit_days
            keep = [x for x in lines if json.loads(x)["at"] >= limit]
            if len(keep) < len(lines):
                new = self.audit.with_suffix(".new")
                new.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
                os.replace(new, self.audit)
                self.log(action="audit_purged", entries=len(lines) - len(keep), older_than_days=self.audit_days)

    def _hit_and_run(self, found):
        """Collisions and people leaving vehicles, from the shared ground positions of calibrated cameras."""
        best = {}                       # shared id -> its biggest view: one entry per person or vehicle
        for cam, d in found:
            tid, (x1, y1, x2, y2) = d.get("id"), d["box"]
            w = self.site.where(tid) if tid is not None and d["ground"] else None
            if w and (tid not in best or (x2 - x1) * (y2 - y1) > best[tid][0]):
                best[tid] = (x2 - x1) * (y2 - y1), {"id": tid, "kind": d["kind"], "x": w[0], "y": w[1], "sd": w[2], "box": d["box"]}
        for e in self.incidents.update(self.t, [d for _, d in best.values()]):
            if e["rule"] == "running":  # too common to bother the operator with
                continue
            who = {r["role"]: r["id"] for r in e["tracks"]}
            tid = who.get("possible_driver", who.get("vehicle"))
            views = [c for c in self.cameras.values() if c.ground.H is not None and tid in c.tracks]
            if views:
                self._alert(max(views, key=lambda c: c.tracks[tid]["last"]), tid, e["rule"], e["reason"])

    def _alert(self, cam, tid, rule, reason=""):
        tr, number = cam.tracks[tid], self.next_alert
        self.next_alert += 1
        self.log(action="alert", alert=number, cam=cam.id, track=tid, rule=rule, reason=reason)
        self.alerts.append({"id": number, "cam": cam.id, "track": tid, "t": round(self.t, 1), "rule": rule,
                            "reason": reason, "kind": tr["kind"], "status": "pending", "seen": tr})

    def _find(self, frames):
        """[(cam, frame, what is in it)]. Cameras go through the detector together, which is much faster. If that
        fails, one by one, so that a camera with a bad picture does not take the others with it."""
        found, groups = {}, defaultdict(list)
        for cam, frame in frames:
            groups[cam.cfg.get("image_size")].append((cam, frame))
        for size, group in groups.items():
            option = {} if size is None else {"size": size}
            if hasattr(self.detector, "batch"):
                try:
                    found.update((cam.id, raw) for (cam, _), raw in zip(group, self.detector.batch([f for _, f in group], **option)))
                    continue
                except Exception as e:
                    self._fault("detector", e)
            for cam, frame in group:
                try:
                    found[cam.id] = self.detector(frame, **option)
                except Exception as e:
                    self._fault(cam.id, e, cam)
        typed = [(cam, frame) for cam, frame in frames if cam.id in found and cam.cfg.get("vehicle_types")]
        if typed:
            try:        # vehicles from the traffic model instead, with their type; people stay with the ordinary detector
                for (cam, _), cars in zip(typed, self.detector.vehicles([f for _, f in typed])):
                    found[cam.id] = cars + [d for d in found[cam.id] if d[0] == "person"]
            except Exception as e:      # untyped vehicles are better than none
                self._fault("vehicle types", e)
        out = []
        for cam, frame in frames:
            if cam.id in found:
                try:
                    out.append((cam, frame, self._place(cam, frame, found[cam.id])))
                except Exception as e:
                    self._fault(cam.id, e, cam)
        return out

    def _look(self, seen):
        """Work out what people look like, all cameras together. This is the slowest part in a crowd."""
        people = [d for cam, _, found in seen for d in self._unsure(cam, found)]
        try:
            for d, e in zip(people, self.embed("person", [d["crop"] for d in people])):
                d["emb"] = e
        except Exception as e:          # they can still be followed by where they are
            self._fault("person look model", e)
        return seen

    def _unsure(self, cam, found):
        """People whose look is needed to know who they are. Not those who stand clear of everyone else, where one person
        stood in the last picture: position settles that. They are looked at again every LOOK_AGAIN seconds, once they
        have the MIN_OBS looks it takes to be matched: nobody may be followed on the strength of one picture."""
        people = [d for d in found if d["kind"] == "person"]
        before = [(tid, b["box"]) for tid, b in cam.boxes.items() if tid in cam.tracks and cam.tracks[tid]["kind"] == "person"]
        if not people or not before or not cam.times or self.t - cam.times[-1] > LOOK_AGAIN:
            return people
        now, then = np.array([d["box"] for d in people], float), np.array([b for _, b in before], float)
        apart, same, unsure = _overlap(now, now) - np.eye(len(now)), _overlap(now, then), []
        for i, d in enumerate(people):
            j = same[i].argmax()
            tr = cam.tracks[before[j][0]]
            clear = same[i, j] > 0.5 and np.sum(same[i] > 0.1) == 1 and np.sum(same[:, j] > 0.1) == 1 and apart[i].max() < 0.1
            if clear and tr.get("looks", 0) >= MIN_OBS and self.t - tr.get("looked", -math.inf) < LOOK_AGAIN - 1e-6:
                continue
            unsure.append(d)
        return unsure

    def _look_on_the_side(self, seen):
        """Start on the next few vehicles, from any camera: first those in a case, then those with the fewest looks, then
        those that have waited longest. After three looks, one every 2 s is enough."""
        if self.background is None or self.looking is not None:
            return
        waiting = []
        for cam, _, found in seen:
            for d in found:
                tr = cam.tracks.get(d.get("id"))
                if tr and d["kind"] == "vehicle" and big_enough(d["box"]) and (tr.get("looks", 0) < 3 or self.t - tr["looked"] >= 2):
                    order = (cam.id, d["id"]) not in self.mesh.claimed, tr.get("looks", 0), tr.get("looked", tr["first"])
                    waiting.append((order, len(waiting), cam, d, tr))
        waiting = sorted(waiting, key=lambda w: w[:2])[:4]
        for *_, tr in waiting:
            tr["looks"], tr["looked"] = tr.get("looks", 0) + 1, self.t
        if waiting:
            job = self.background.submit(self.embed, "vehicle", [w[3]["crop"].copy() for w in waiting])
            self.looking = job, [(w[2].id, w[3]["id"]) for w in waiting]

    def _collect_looks(self):
        """Vehicle looks that were worked out on the side since the last step. The vehicle may have left by now, so its
        case, or the search for one, hears about it here and not only when it is seen again."""
        if self.looking is None or not self.looking[0].done():
            return
        (job, keys), self.looking = self.looking, None
        try:
            looks = job.result()
        except Exception as e:
            return self._fault("vehicle look model", e)
        with self.lock:
            for (cam, tid), e in zip(keys, looks):
                tr = self.cameras[cam].tracks.get(tid)
                if tr:
                    tr["sum"] = FADE * tr["sum"] + e
                    tr["emb"] = tr["sum"] / np.linalg.norm(tr["sum"])
                    if tr["clear"] >= MIN_OBS or (cam, tid) in self.mesh.claimed:
                        self.mesh.observe(cam, tid, tr["kind"], tr["first"], tr["last"], tr["emb"], tr["path"])

    def _place(self, cam, frame, raw):
        h, w = frame.shape[:2]
        found, small = [], vehicle_px(h)
        for kind, conf, (x1, y1, x2, y2), *name in one_box_each(raw):
            box = x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
            if big_enough(box, small if kind == "vehicle" else 64):
                found.append({"kind": kind, "conf": conf, "box": box, "crop": frame[y1:y2, x1:x2], "emb": None,
                              "ground": None, "type": name[0] if name else None})
        people = [d for d in found if d["kind"] == "person"]
        if cam.ground.H is not None:
            cam.ground.learn([d["box"] for d in people if d["conf"] > 0.6], h)
            for d in found:
                d["ground"] = cam.ground.locate(d["box"], h, d["kind"] == "person")
        return found

    def _process(self, cam, frame, found):
        h, w = frame.shape[:2]
        # the vehicle model is heavy: a few looks per track are enough
        seen = lambda d: cam.tracks.get(d["id"], {"n": 0})["n"]
        cars = [d for d in found if d["kind"] == "vehicle" and seen(d) % 10 < 3 and big_enough(d["box"])]
        try:
            if self.background is None:
                for d, e in zip(cars, self.embed("vehicle", [d["crop"] for d in cars])):
                    d["emb"] = e
        except Exception as e:      # vehicles then go without a look, and are not matched between cameras; people are unaffected
            self._fault("vehicle look model", e)
        try:
            named = [d for d in cars if d.get("type") in CAR_TYPES and self.describe([(cam.id, d["id"])])["type"] in CAR_TYPES | {None}] if self.car_models else []
            for d, look in zip(named, self.car_models.look([d["crop"] for d in named]) if named else []):
                d["look"] = look
        except Exception as e:
            self._fault("car model names", e)
        owners, boxes = {}, {}
        with self.lock:
            for d in found:
                tid, kind, box, crop = d["id"], d["kind"], d["box"], d["crop"]
                tr = cam.tracks.setdefault(tid, {"sum": 0, "n": 0, "first": self.t, "area": 0, "kind": kind, "path": {}, "clear": 0})
                tr["n"], tr["last"], tr["clear"] = tr["n"] + 1, self.t, tr["clear"] + big_enough(box)
                if d["emb"] is not None:
                    skipped = tr["n"] - tr.get("look_n", tr["n"] - 1) if kind == "person" else 1    # one look stands for these too
                    tr["sum"] = FADE ** skipped * tr["sum"] + (1 - FADE ** skipped) / (1 - FADE) * d["emb"]
                    tr["looked"], tr["look_n"] = self.t, tr["n"]
                    tr["looks"] = tr.get("looks", 0) + 1
                if d["ground"]:
                    tr["path"][round(self.t, 2)] = self.site.where(tid)     # all cameras' evidence combined
                    if len(tr["path"]) > 100:
                        del tr["path"][min(tr["path"])]
                tr["emb"] = tr["sum"] / np.linalg.norm(tr["sum"]) if np.any(tr["sum"]) else None
                self.crop_t[cam.id, tid] = self.t
                if crop.shape[0] * crop.shape[1] > tr["area"]:
                    tr["area"] = crop.shape[0] * crop.shape[1]
                    self.crops.pop((cam.id, tid), None)
                    self.crops[cam.id, tid] = cv2.imencode(".jpg", crop)[1].tobytes()
                    if len(self.crops) > 5000:
                        old = next(k for k in self.crops if k not in self.mesh.claimed)
                        del self.crops[old]
                boxes[tid] = {"box": box, "size": (w, h)}
                if tr["clear"] >= MIN_OBS or kind == "vehicle" and (cam.id, tid) in self.mesh.claimed:
                    owners[tid] = self.mesh.observe(cam.id, tid, tr["kind"], tr["first"], self.t, tr["emb"], tr["path"])
                if d.get("type"):
                    self.vote(cam.id, tid, "type", d["type"], d["conf"])
                if d.get("look"):
                    self.name_car(cam.id, tid, d["look"])
                x1, y1, x2, y2 = box
                for rule in cam.rules.check(self.t, tid, kind, ((x1 + x2) / 2 / w, y2 / h)):
                    self._alert(cam, tid, rule)
            self._forget(cam)
            cam.boxes = boxes
            names = {tid: self.describe([(cam.id, tid)]) for tid in boxes}
        cam.view = [frame, {tid: (d["box"], owners.get(tid), names[tid]["model"] or names[tid]["type"]) for tid, d in boxes.items()}, None]

    def _key(self, cam_id, tid):
        """Calibrated cameras share track numbers, so they vote together."""
        return None if self.cameras[cam_id].ground.H is not None else cam_id, tid

    def vote(self, cam_id, tid, field, name, weight):
        """One frame's opinion of what a track is: field "type" (from the detector) or "model" (make and model, for a
        recogniser to add). Single frames flicker, so the total decides. Hold engine.lock. Never used for matching."""
        key = self._key(cam_id, tid)
        v = self.votes.setdefault(key, {}).setdefault(field, {})
        v[name] = v.get(name, 0) + weight
        self.votes.move_to_end(key)
        if len(self.votes) > 20000:
            self.votes.popitem(last=False)

    def name_car(self, cam_id, tid, look):
        """Judge brand and model on all views of a track together. One sure view does not decide, and an unsure track has no
        name, so this replaces the "model" vote instead of adding to it. Hold engine.lock. Never used for matching."""
        v = self.votes.setdefault(self._key(cam_id, tid), {})
        views = v.setdefault("views", self.car_models.vote())
        views.add(look)
        guess = views.result()
        v["model"] = {str(guess): guess.conf} if guess else {}

    def describe(self, sightings):
        """Winning type and model over one vehicle's [(cam, track)] sightings; None where nothing voted."""
        out = {}
        for field in ("type", "model"):
            total = Counter()
            for key in {self._key(*s) for s in sightings}:
                total.update(self.votes.get(key, {}).get(field, {}))
            out[field] = max(total, key=total.get) if total else None
        if self.car_models and out["type"] not in CAR_TYPES:
            out["model"] = None         # single frames flicker: a bus taken for a car once or twice is still a bus
        return out

    def _open(self, cam_id, tid, reason, tr=None):
        tr = tr or self.cameras[cam_id].tracks[tid]
        case = self.mesh.open_case(cam_id, tid, tr["kind"], tr["first"], tr["last"], tr["emb"], reason, tr["path"])
        self._flush()
        return case

    def mark(self, cam_id, x, y, reason="operator mark"):
        """Operator clicked a camera view at normalised (x, y): follow the smallest box there, or else
        the closest one nearby, because people move between seeing the picture and clicking it."""
        with self.lock:
            best = None
            for tid, d in self.cameras[cam_id].boxes.items():
                (x1, y1, x2, y2), (w, h) = d["box"], d["size"]
                px, py = x * w, y * h
                miss = math.hypot(max(x1 - px, px - x2, 0), max(y1 - py, py - y2, 0))
                if miss <= 0.05 * w and (best is None or (miss, (x2 - x1) * (y2 - y1)) < best[:2]):
                    best = miss, (x2 - x1) * (y2 - y1), tid
            tid = best and best[2]
            return self._open(cam_id, tid, reason) if tid is not None else None

    def resolve_alert(self, alert_id, confirm):
        with self.lock:
            a = next((a for a in self.alerts if a["id"] == alert_id), None)
            if a is None:
                raise KeyError(alert_id)
            if a["status"] == "pending":
                a["status"] = "confirmed" if confirm else "dismissed"
                self.alerts = [x for x in self.alerts if x is not a]
                self.log("operator", action=a["status"], alert=a["id"], cam=a["cam"], track=a["track"], rule=a["rule"])
                if confirm:
                    self._open(a["cam"], a["track"], a["rule"], a["seen"])     # still works if the track is gone

    def judge(self, case_id, cam, track, same):
        """Operator says whether a suggested or already-followed sighting is the target."""
        with self.lock:
            if same:
                self.mesh.accept(case_id, cam, track, human=True)
            else:
                self.mesh.reject(case_id, cam, track)
            self._flush()

    def close(self, case_id):
        with self.lock:
            self.mesh.close(case_id)
            self._flush()

    def state(self):
        def hop(cam, track, c):
            return {"cam": cam, "track": track, "first": round(c["first"], 1), "last": round(c["last"], 1), "p": round(c["p"], 2),
                    **self.describe([(cam, track)])}
        def camera(c):
            fps = c.rate(self.t)
            return {"id": c.id, "lat": c.cfg["lat"], "lon": c.cfg["lon"], "offline": c.offline, "warning": c.warning,
                    "fps": fps and round(fps, 1), "slow": fps is not None and fps < MIN_FPS and not c.done,
                    "failing": self.t - c.failed < OFFLINE_AFTER}
        with self.fault_lock:
            faults = list(self.faults.values())
        with self.lock:
            return {
                "t": round(self.t, 1),
                "session": self.session, "map_tiles": self.map_tiles, "step_ms": self.took,
                "cameras": [camera(c) for c in self.cameras.values()],
                "links": [[a, b, round(d)] for a, n in self.graph.items() for b, d in n.items() if a < b],
                "alerts": [{**{k: v for k, v in a.items() if k != "seen"}, **self.describe([(a["cam"], a["track"])])} for a in self.alerts],
                "alerts_expired": self.expired,
                "faults": faults,
                "cases": [{"id": c.id, "kind": c.kind, "reason": c.reason, "status": c.status,
                           **self.describe([(h["cam"], h["track"]) for h in c.trail]),
                           "where": self._latlon(c.where()),
                           "watch": {b: [round(x) for x in win] for b, win in self.mesh.watching(c).items()},
                           "trail": [hop(h["cam"], h["track"], h) for h in c.trail],
                           "maybe": [hop(*s) for s in self.mesh.suggestions(c)] if c.status == "tracking" else []}
                          for c in sorted(self.mesh.cases.values(), key=lambda c: (c.status == "tracking", c.id))[-30:]],
            }

    def _latlon(self, w):
        """Ground position back to map coordinates, for the dashboard."""
        if w is None:
            return None
        t, x, y, sd = w
        first = next(iter(self.cameras.values())).cfg
        k = 6_371_000 * math.pi / 180
        return {"t": round(t, 1), "lat": first["lat"] + y / k, "lon": first["lon"] + x / k / math.cos(math.radians(first["lat"])), "sd": round(sd, 1)}

    def run(self):
        start, live = time.time(), any(c.live for c in self.cameras.values())
        self.log(action="start", cameras=list(self.cameras), auto=self.mesh.auto)
        purged, self.background = -math.inf, ThreadPoolExecutor(1)
        while not self.stopping.is_set() and (live or not all(c.done for c in self.cameras.values())):
            began = time.time()
            if live:
                self.t = began - start
            try:
                if began - purged > 3600:
                    purged = began
                    self.purge_audit()
                self.step()
            except Exception as e:      # one bad frame must not silently stop the tracking
                self._fault("engine", e)
            self.took = round(1000 * (time.time() - began))
            if not live:
                self.t += self.step_s
            if self.realtime:
                self.stopping.wait(max(0, self.step_s - (time.time() - began)))
        self.background.shutdown()
