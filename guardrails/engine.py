"""Reads every camera, tracks inside each one, and feeds finished evidence to the mesh."""
import json
import math
import threading
import time
import traceback
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

from .incidents import Incidents
from .mesh import Mesh, Transit, build_graph
from .rules import Rules
from .site import Ground, Site
from .tracker import Tracker
from .vision import Detector, Embedder

# (slope, offset): similarity -> log likelihood ratio.
# person: fitted on Market-1501 (eval/market_mesh.py). vehicle: PROVISIONAL GUESS, only used to sort
# suggestions, never to follow automatically.
CALIBRATION = {"person": (24.9, -15.85), "vehicle": (12.0, -7.0)}
MIN_OBS = 3            # looks needed before a track may be matched
OFFLINE_AFTER = 10.0   # s without a frame


class Camera:
    def __init__(self, cfg, root, origin):
        self.id, self.cfg, self.src = cfg["id"], cfg, cfg["source"]
        self.live = isinstance(self.src, int) or "://" in self.src
        if not self.live:
            self.src = str(root / self.src)
        self.cap = cv2.VideoCapture(self.src)
        if not self.live and not self.cap.isOpened():
            raise RuntimeError(f"{self.id}: cannot open {self.src}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.ground, self.tracker, self.rules = Ground(cfg, origin), Tracker(CALIBRATION), Rules(cfg.get("rules"))
        self.tracks, self.boxes, self.jpeg = {}, {}, None
        self.latest, self.pos, self.done, self.last_ok = None, 0, False, time.time()
        if self.live:
            threading.Thread(target=self._grab, daemon=True).start()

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
        self.crops = OrderedDict()      # (cam, track) -> jpeg, newest 5000
        self.alerts, self.audit = [], path.parent / "audit.log"
        self.step_s, self.realtime, self.t = step_s, realtime, 0.0
        self.lock, self.error = threading.Lock(), None

    def log(self, **event):
        with self.audit.open("a") as f:
            f.write(json.dumps({"at": time.time(), "t": round(self.t, 1), **event}) + "\n")

    def step(self):
        offline = {c.id for c in self.cameras.values() if c.offline}
        with self.lock:
            for tr in self.transit.values():
                tr.set_offline(offline)
        seen = []
        for cam in self.cameras.values():
            frame = cam.read(self.t)
            if frame is not None:
                seen.append((cam, frame, self._detect(cam, frame)))
            elif cam.offline:
                cam.boxes = {}
        shared = {cam.id: found for cam, _, found in seen if cam.ground.H is not None}
        if shared:
            self.site.update(self.t, shared)
        for cam, frame, found in seen:
            if cam.id not in shared:
                for d, tid in zip(found, cam.tracker.update(self.t, found)):
                    d["id"] = tid
            self._process(cam, frame, [d for d in found if d.get("id") is not None])
        with self.lock:
            if self.incidents:
                self._hit_and_run([(cam.id, d) for cam, _, found in seen if cam.id in shared for d in found])
            self.mesh.tick(self.t)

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
        tr = cam.tracks[tid]
        self.alerts.append({"id": len(self.alerts) + 1, "cam": cam.id, "track": tid, "t": round(self.t, 1), "rule": rule,
                            "reason": reason, "kind": tr["kind"], "status": "pending", "seen": tr})

    def _detect(self, cam, frame):
        h, w = frame.shape[:2]
        found = []
        for kind, conf, (x1, y1, x2, y2) in self.detector(frame):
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
        for d, e in zip(cars, self.embed("vehicle", [d["crop"] for d in cars])):
            d["emb"] = e
        owners, boxes = {}, {}
        with self.lock:
            for d in found:
                tid, kind, box, crop = d["id"], d["kind"], d["box"], d["crop"]
                tr = cam.tracks.setdefault(tid, {"sum": 0, "n": 0, "first": self.t, "area": 0, "kind": kind, "path": {}})
                tr["n"], tr["last"] = tr["n"] + 1, self.t
                if d["emb"] is not None:
                    tr["sum"] = tr["sum"] + d["emb"]
                if d["ground"]:
                    tr["path"][round(self.t, 2)] = self.site.where(tid)     # all cameras' evidence combined
                    if len(tr["path"]) > 100:
                        del tr["path"][min(tr["path"])]
                tr["emb"] = tr["sum"] / np.linalg.norm(tr["sum"])
                if crop.shape[0] * crop.shape[1] > tr["area"]:
                    tr["area"] = crop.shape[0] * crop.shape[1]
                    self.crops.pop((cam.id, tid), None)
                    self.crops[cam.id, tid] = cv2.imencode(".jpg", crop)[1].tobytes()
                    if len(self.crops) > 5000:
                        del self.crops[next(k for k in self.crops if k not in self.mesh.claimed)]
                boxes[tid] = {"box": box, "size": (w, h)}
                if tr["n"] >= MIN_OBS:
                    owners[tid] = self.mesh.observe(cam.id, tid, tr["kind"], tr["first"], self.t, tr["emb"], tr["path"])
                x1, y1, x2, y2 = box
                for rule in cam.rules.check(self.t, tid, kind, ((x1 + x2) / 2 / w, y2 / h)):
                    self._alert(cam, tid, rule)
            for tid in [k for k, v in cam.tracks.items() if self.t - v["last"] > 900]:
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
        self.log(action="open", case=case.id, cam=cam_id, track=tid, reason=reason)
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
                self.log(action=a["status"], alert=a["id"], cam=a["cam"], rule=a["rule"])
                if confirm:
                    self._open(a["cam"], a["track"], a["rule"], a["seen"])     # still works if the track is gone

    def judge(self, case_id, cam, track, same):
        """Operator says whether a suggested or already-followed sighting is the target."""
        with self.lock:
            if same:
                self.mesh.accept(case_id, cam, track, human=True)
            else:
                self.mesh.reject(case_id, cam, track)
            self.log(action="accept" if same else "reject", case=case_id, cam=cam, track=track)

    def close(self, case_id):
        with self.lock:
            self.mesh.close(case_id)
            self.log(action="close", case=case_id)

    def state(self):
        def hop(cam, track, c):
            return {"cam": cam, "track": track, "first": round(c["first"], 1), "last": round(c["last"], 1), "p": round(c["p"], 2)}
        with self.lock:
            return {
                "t": round(self.t, 1),
                "cameras": [{"id": c.id, "lat": c.cfg["lat"], "lon": c.cfg["lon"], "offline": c.offline}
                            for c in self.cameras.values()],
                "links": [[a, b, round(d)] for a, n in self.graph.items() for b, d in n.items() if a < b],
                "alerts": [{k: v for k, v in a.items() if k != "seen"} for a in self.alerts if a["status"] == "pending"][-50:],
                "error": self.error,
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
        while live or not all(c.done for c in self.cameras.values()):
            began = time.time()
            if live:
                self.t = began - start
            try:
                self.step()
                self.error = None
            except Exception as e:      # one bad frame must not silently stop the tracking
                self.error = f"{type(e).__name__}: {e}"
                traceback.print_exc()
            if not live:
                self.t += self.step_s
            if self.realtime:
                time.sleep(max(0, self.step_s - (time.time() - began)))
