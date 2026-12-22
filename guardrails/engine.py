"""Reads every camera, tracks inside each one, and feeds finished evidence to the mesh."""
import json
import math
import os
import re
import secrets
import threading
import time
import traceback
from collections import OrderedDict, deque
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

CALIBRATION = calibration.load()        # (slope, offset) per kind: similarity -> log likelihood ratio
MIN_OBS = 3            # looks needed before a track may be matched
OFFLINE_AFTER = 10.0   # s without a frame
FORGET = 900.0         # s, how long a track that left, or an alert nobody answered, is kept
FADE = 0.9             # weight of a track's earlier looks at each new one: a swapped track recovers instead of staying mixed
MAX_ALERTS = 200       # waiting at once. Beyond that the oldest expire, and that is logged and shown
MIN_FPS = 1.8          # the tracker is tested at 2 frames a second and up; leaves room for uneven timing
FAR = 50.0             # m. A camera whose picture lands further than this from the camera is set up wrong


def with_secrets(source):
    """Fill in ${NAME} from the environment, so that camera passwords stay out of the config file.
    Inside an address the value is escaped; a variable that holds the whole address is used as it is."""
    def fill(m):
        if m[1] not in os.environ:
            raise RuntimeError(f"camera source needs the environment variable {m[1]}, which is not set")
        return os.environ[m[1]] if m[0] == source else quote(os.environ[m[1]], safe="")
    return re.sub(r"\$\{(\w+)\}", fill, source) if isinstance(source, str) else source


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
        self.ground, self.tracker, self.rules = Ground(cfg, origin), Tracker(CALIBRATION), Rules(cfg.get("rules"))
        self.tracks, self.boxes, self.jpeg = {}, {}, None
        self.latest, self.pos, self.done, self.last_ok = None, 0, False, time.time()
        self.times, self.failed = deque(maxlen=50), -math.inf       # when frames were processed; when work on one last failed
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
            return frame
        if self.done or self.pos > t * self.fps + 1e-6:   # next frame is not due yet
            return None
        while self.pos < round(t * self.fps) and self.cap.grab():
            self.pos += 1
        ok, frame = self.cap.read()
        self.pos += 1
        self.done = not ok
        return frame if ok else None


class Engine:
    def __init__(self, config_path, step_s=0.2, realtime=True):
        path = Path(config_path).resolve()
        cfg = json.loads(path.read_text(encoding="utf-8"))
        origin = cfg["cameras"][0]["lat"], cfg["cameras"][0]["lon"]
        self.cameras = {c["id"]: Camera(c, path.parent, origin) for c in cfg["cameras"]}
        self.detector = Detector()
        self.graph = build_graph(cfg["cameras"], cfg.get("neighbours", 3), cfg.get("max_link_m", 800), cfg.get("links", []))
        self.transit = {k: Transit(self.graph, self.graph, k) for k in CALIBRATION}
        self.mesh = Mesh(self.transit, CALIBRATION, auto=cfg.get("auto", 0.9),
                         site=[c.id for c in self.cameras.values() if c.ground.H is not None])
        self.site = Site(CALIBRATION)
        self.incidents = Incidents() if cfg.get("incidents") else None      # experimental, see specs/detection.md
        self.embed = Embedder()
        self.crops, self.crop_t = OrderedDict(), {}     # (cam, track) -> jpeg, newest 5000; -> when last seen
        self.alerts, self.next_alert, self.expired = [], 1, 0        # waiting for the operator; how many nobody answered
        self.audit, self.session = path.parent / "audit.log", secrets.token_hex(6)
        self.map_tiles = cfg.get("map_tiles")           # none unless asked for: tiles tell their server where the cameras are
        keep = cfg.get("retention", {})
        self.crop_s, self.audit_days = 60 * keep.get("crops_minutes", 60), keep.get("audit_days")
        self.step_s, self.realtime, self.t = step_s, realtime, 0.0
        self.lock, self.took, self.tidied = threading.Lock(), None, -math.inf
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
        seen = []
        for cam in self.cameras.values():
            try:        # one camera failing must not stop the others
                frame = cam.read(self.t)
                if frame is not None:
                    seen.append((cam, frame, self._detect(cam, frame)))
                elif cam.offline:
                    cam.boxes = {}
            except Exception as e:
                self._fault(cam.id, e, cam)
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

    def _detect(self, cam, frame):
        h, w = frame.shape[:2]
        found = []
        for kind, conf, (x1, y1, x2, y2) in self.detector(frame, **({"size": cam.cfg["image_size"]} if "image_size" in cam.cfg else {})):
            box = x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
            if y2 - y1 >= 64 and x2 - x1 >= 24:      # smaller than this cannot be identified
                found.append({"kind": kind, "conf": conf, "box": box, "crop": frame[y1:y2, x1:x2], "emb": None,
                              "ground": None})
        people = [d for d in found if d["kind"] == "person"]
        if cam.ground.H is not None:
            cam.ground.learn([d["box"] for d in people if d["conf"] > 0.6], h)
            for d in found:
                d["ground"] = cam.ground.locate(d["box"], h, d["kind"] == "person")
        for d, e in zip(people, self.embed("person", [d["crop"] for d in people])):
            d["emb"] = e
        return found

    def _process(self, cam, frame, found):
        h, w = frame.shape[:2]
        # the vehicle model is heavy: a few looks per track are enough
        cars = [d for d in found if d["kind"] == "vehicle" and cam.tracks.get(d["id"], {"n": 0})["n"] % 10 < 3]
        try:
            for d, e in zip(cars, self.embed("vehicle", [d["crop"] for d in cars])):
                d["emb"] = e
        except Exception as e:      # vehicles then go without a look, and are not matched between cameras; people are unaffected
            self._fault("vehicle look model", e)
        owners, boxes = {}, {}
        with self.lock:
            for d in found:
                tid, kind, box, crop = d["id"], d["kind"], d["box"], d["crop"]
                tr = cam.tracks.setdefault(tid, {"sum": 0, "n": 0, "first": self.t, "area": 0, "kind": kind, "path": {}})
                tr["n"], tr["last"] = tr["n"] + 1, self.t
                if d["emb"] is not None:
                    tr["sum"] = FADE * tr["sum"] + d["emb"]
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
                if tr["n"] >= MIN_OBS:
                    owners[tid] = self.mesh.observe(cam.id, tid, tr["kind"], tr["first"], self.t, tr["emb"], tr["path"])
                x1, y1, x2, y2 = box
                for rule in cam.rules.check(self.t, tid, kind, ((x1 + x2) / 2 / w, y2 / h)):
                    self._alert(cam, tid, rule)
            for tid in [k for k, v in cam.tracks.items() if self.t - v["last"] > FORGET]:
                del cam.tracks[tid]
                cam.rules.forget(tid)
            cam.boxes = boxes
        view = frame.copy()
        for tid, d in boxes.items():
            x1, y1, x2, y2 = d["box"]
            case = owners.get(tid)
            colour = (0, 0, 255) if case else (0, 200, 0)
            cv2.rectangle(view, (x1, y1), (x2, y2), colour, 7 if case else 3)     # drawn at full size, shown at half or less
            if case:
                cv2.putText(view, f"CASE {case}", (x1, max(y1 - 8, 24)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 3)
        cam.jpeg = cv2.imencode(".jpg", cv2.resize(view, (960, int(960 * h / w))))[1].tobytes()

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
            return {"cam": cam, "track": track, "first": round(c["first"], 1), "last": round(c["last"], 1), "p": round(c["p"], 2)}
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
                "alerts": [{k: v for k, v in a.items() if k != "seen"} for a in self.alerts],
                "alerts_expired": self.expired,
                "faults": faults,
                "cases": [{"id": c.id, "kind": c.kind, "reason": c.reason, "status": c.status,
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
        purged = -math.inf
        while live or not all(c.done for c in self.cameras.values()):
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
                time.sleep(max(0, self.step_s - (time.time() - began)))
