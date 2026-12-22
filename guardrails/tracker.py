"""Tracker for a camera with no ground calibration (calibrated cameras share site.py instead).

Judges movement in approximate metres, not box overlap, so it survives running and low frame rates."""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

LOST_AFTER = 3.0                                  # s unseen before a track ends
TOP_SPEED = {"person": 8.0, "vehicle": 40.0}      # m/s
HEIGHT = {"person": 1.7, "vehicle": 1.6}          # m, used for scale when a camera is not calibrated


class Tracker:
    def __init__(self, calibration):
        self.calibration, self.tracks, self.next_id = calibration, {}, 1

    def update(self, t, dets):
        """dets: [{kind, conf, box, emb|None, ground|None}] -> track id (or None) for each."""
        self.tracks = {i: k for i, k in self.tracks.items() if t - k["t"] <= LOST_AFTER}
        ids = list(self.tracks)
        cost = np.full((len(ids), len(dets)), 1e3)
        for a, i in enumerate(ids):
            for b, d in enumerate(dets):
                cost[a, b] = self._cost(self.tracks[i], d, t)
        out = [None] * len(dets)
        for a, b in zip(*linear_sum_assignment(cost)) if ids and dets else ():
            if cost[a, b] < 1e3:
                out[b] = ids[a]
        for b, d in enumerate(dets):
            if out[b] is None:
                if d["conf"] < 0.4:               # weak detections may continue a track, not start one
                    continue
                out[b], self.next_id = self.next_id, self.next_id + 1
                self.tracks[out[b]] = {"kind": d["kind"], "vel": np.zeros(2), "emb": d["emb"], "t": t, "pos": None, "n": 0}
            k = self.tracks[out[b]]
            pos, scale = self._pos(d)
            if k["pos"] is not None and t > k["t"]:
                k["vel"] = 0.5 * k["vel"] + 0.5 * (pos - k["pos"]) / (t - k["t"])
            if d["emb"] is not None and k["emb"] is not None:
                e = 0.8 * k["emb"] + 0.2 * d["emb"]
                k["emb"] = e / np.linalg.norm(e)
            k.update(pos=pos, scale=scale, t=t, box=d["box"], n=k["n"] + 1)
        return out

    @staticmethod
    def _pos(d):
        """Foot point in pixels, and metres per pixel judged from the object's own height."""
        x1, y1, x2, y2 = d["box"]
        return np.array([(x1 + x2) / 2, y2], float), HEIGHT[d["kind"]] / max(y2 - y1, 1)

    def _cost(self, k, d, t):
        if k["kind"] != d["kind"]:
            return 1e3
        dt = max(t - k["t"], 1e-3)
        pos, scale = self._pos(d)
        m = (scale + k["scale"]) / 2
        if np.linalg.norm(pos - k["pos"]) * m > 0.7 + TOP_SPEED[k["kind"]] * dt:
            return 1e3
        ratio = scale / k["scale"]
        off = np.linalg.norm(pos - k["pos"] - k["vel"] * dt) * m
        # A vehicle may already be fast when first seen, but then it cannot dodge as a person can. Loose limits here
        # made cars in a queue swap numbers (eval/traffic_tracking.py).
        sd = 0.3 + 0.8 * dt * (1 if k["kind"] == "person" else 4 if k["n"] == 1 else 0.5)
        cost = 0.5 * (off / sd) ** 2 + 2 * abs(math.log(ratio))
        if d["emb"] is not None and k["emb"] is not None:
            slope, offset = self.calibration[k["kind"]]
            cost -= np.clip(slope * float(k["emb"] @ d["emb"]) + offset, -8, 5)
        return cost if cost < 8 else 1e3
