"""Tracker for a camera with no ground calibration (calibrated cameras share site.py instead).

Judges movement in approximate metres, not box overlap, so it survives running and low frame rates. People and vehicles are
followed in separate ways (`_people` and `_things`)."""
import math

import numpy as np
from scipy.optimize import linear_sum_assignment

LOST_AFTER = 3.0                                  # s unseen before a track ends
TOP_SPEED = {"person": 8.0, "vehicle": 40.0}      # m/s
HEIGHT = {"person": 1.7, "vehicle": 1.6}          # m, used for scale when a camera is not calibrated
# People, chosen on the WILDTRACK tuning clip without its map (see specs/tracking.md):
WALK = 0.25, 0.2, 0.6       # m: how far from where their speed puts them a person may be (sd), plus this per second, plus this
                            # per second while their speed is not known yet (seen once)
DEEP = 0.6                  # up and down the picture (towards or away from the camera) moves less than across it
GROW = 0.3                  # sd of the change in log height, plus as much per second
CROWD = 0.1                 # how common someone not tracked yet is, per m^2. 0.4 was best on WILDTRACK but lost people whose look
                            # says little (test_people_who_look_alike_keep_their_numbers): 0.1 costs some there
LOOKS = 0.7, -5, 7          # weight of the look's evidence, and its limits
STEADY = 0.2, 3.0           # share of a new step that goes into a person's speed; most m/s believed
LEARN = 0.4                 # share of each new look in a person's look
HOLD = 5.0                  # s a person survives unseen (seen once: 1 s)

SETTLED = 0.5          # s. A vehicle's place is not less sure after a longer gap: a car does not swerve further for being unseen
OVERLAP = 6.0          # how much a vehicle box lying where its track was heading counts (cost per unit of overlap)


def _overlap(a, b):
    """Shared area over total area of two boxes."""
    w = max(min(a[2], b[2]) - max(a[0], b[0]), 0) * max(min(a[3], b[3]) - max(a[1], b[1]), 0)
    return w / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w, 1e-9)


class Tracker:
    def __init__(self, calibration):
        self.calibration, self.tracks, self.next_id = calibration, {}, 1

    def update(self, t, dets):
        """dets: [{kind, conf, box, emb|None, ground|None}] -> track id (or None) for each."""
        out, who = [None] * len(dets), [d["kind"] == "person" for d in dets]
        for part, f in ((True, self._people), (False, self._things)):
            n = [i for i, p in enumerate(who) if p == part]
            for i, tid in zip(n, f(t, [dets[i] for i in n])):
                out[i] = tid
        return out

    def _people(self, t, dets):
        """All at once, by the log odds that each box is each person rather than somebody not tracked yet: where their speed puts
        them, measured in their own heights, how tall they look, and their look."""
        self.tracks = {i: k for i, k in self.tracks.items() if k["kind"] != "person" or t - k["t"] <= (HOLD if k["n"] > 1 else 1.0)}
        out = [None] * len(dets)
        if not dets:
            return out
        B = np.array([d["box"] for d in dets], float)
        X, tall = np.c_[(B[:, 0] + B[:, 2]) / 2, B[:, 3]], np.maximum(B[:, 3] - B[:, 1], 1)
        ids = [i for i, k in self.tracks.items() if k["kind"] == "person"]
        if ids:
            K = [self.tracks[i] for i in ids]
            dt = np.array([t - k["t"] for k in K])[:, None]
            h = np.array([k["h"] for k in K])[:, None]
            off = (X[None] - np.stack([k["x"] + k["v"] * (t - k["t"]) for k in K])[:, None]) * (HEIGHT["person"] / np.sqrt(h * tall))[..., None]
            sx = WALK[0] + (WALK[1] + WALK[2] * np.array([k["n"] == 1 for k in K])[:, None]) * dt
            sy, sh = sx * DEEP, GROW * (1 + dt)
            gain = -0.5 * ((off[..., 0] / sx) ** 2 + (off[..., 1] / sy) ** 2 + np.minimum((np.log(tall / h) / sh) ** 2, 9)) \
                - np.log(2 * math.pi * sx * sy * CROWD)
            slope, offset = self.calibration["person"]
            rows = [a for a, k in enumerate(K) if k["emb"] is not None]
            cols = [b for b, d in enumerate(dets) if d["emb"] is not None]
            if rows and cols:
                sim = np.stack([K[a]["emb"] for a in rows]) @ np.stack([dets[b]["emb"] for b in cols]).T
                gain[np.ix_(rows, cols)] += LOOKS[0] * np.clip(slope * sim + offset, *LOOKS[1:])
            gain[np.hypot(off[..., 0], off[..., 1]) > 0.7 + TOP_SPEED["person"] * dt] = -1e3
            for a, b in zip(*linear_sum_assignment(-np.maximum(gain, 0))):
                if gain[a, b] > 0:
                    out[b] = ids[a]
        for b, d in enumerate(dets):
            if out[b] is None:
                if d["conf"] < 0.4:               # weak detections may continue a track, not start one
                    continue
                out[b], self.next_id = self.next_id, self.next_id + 1
                self.tracks[out[b]] = {"kind": "person", "x": X[b], "v": np.zeros(2), "h": tall[b], "emb": d["emb"], "t": t, "n": 1}
                continue
            k = self.tracks[out[b]]
            k["v"] = STEADY[0] * (X[b] - k["x"]) / (t - k["t"]) + (1 - STEADY[0]) * k["v"] if t > k["t"] else k["v"]
            fast = np.hypot(*k["v"]) * HEIGHT["person"] / tall[b]
            if fast > STEADY[1]:
                k["v"] *= STEADY[1] / fast
            if d["emb"] is not None:
                e = d["emb"] if k["emb"] is None else (1 - LEARN) * k["emb"] + LEARN * d["emb"]
                k["emb"] = e / np.linalg.norm(e)
            k.update(x=X[b], h=tall[b], t=t, n=k["n"] + 1, box=d["box"])
        return out

    def _things(self, t, dets):
        self.tracks = {i: k for i, k in self.tracks.items() if k["kind"] == "person" or t - k["t"] <= LOST_AFTER}
        ids = [i for i, k in self.tracks.items() if k["kind"] != "person"]
        cost = np.full((len(ids), len(dets)), 1e3)
        if ids and dets:        # too far for TOP_SPEED, for all pairs at once: in dense traffic most pairs are far apart. The only
                                # place this limit is applied, so no pair is judged by two sums that could round apart
            k = [self.tracks[i] for i in ids]
            p, s = zip(*map(self._pos, dets))
            far = (np.linalg.norm(np.array(p)[None] - np.array([x["pos"] for x in k])[:, None], axis=2)
                   * (np.array(s)[None] + np.array([x["scale"] for x in k])[:, None]) / 2
                   > 0.7 + np.array([TOP_SPEED[x["kind"]] * max(t - x["t"], 1e-3) for x in k])[:, None])
            for a, b in zip(*np.nonzero(~far)):
                cost[a, b] = self._cost(k[a], dets[b], t)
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
        """Cost of a vehicle box continuing a vehicle track; pairs too far apart are left out before this (_things)."""
        if k["kind"] != d["kind"]:
            return 1e3
        dt = max(t - k["t"], 1e-3)
        pos, scale = self._pos(d)
        m = (scale + k["scale"]) / 2
        ratio = scale / k["scale"]
        off = np.linalg.norm(pos - k["pos"] - k["vel"] * dt) * m
        # A vehicle may already be fast when first seen, but then it cannot dodge as a person can. Loose limits here
        # made cars in a queue swap numbers (eval/traffic_tracking.py). Without the 0.5 s limit, IDF1 on the UA-DETRAC
        # tuning videos was 1 to 2 points lower.
        sd = 0.3 + 0.8 * min(dt, SETTLED) * (4 if k["n"] == 1 else 0.5)
        cost = 0.5 * (off / sd) ** 2 + 2 * abs(math.log(ratio))
        if k["kind"] == "vehicle":     # cars in a queue are close in metres, but a box rarely overlaps the wrong one's
            dx, dy = float(k["vel"][0]) * dt, float(k["vel"][1]) * dt
            x1, y1, x2, y2 = k["box"]
            cost -= OVERLAP * _overlap((x1 + dx, y1 + dy, x2 + dx, y2 + dy), d["box"])
        if d["emb"] is not None and k["emb"] is not None:
            slope, offset = self.calibration[k["kind"]]
            cost -= np.clip(slope * float(k["emb"] @ d["emb"]) + offset, -8, 5)
        return cost if cost < 8 else 1e3
