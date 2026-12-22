"""The tuned WILDTRACK entry: all cameras' boxes joined per frame on the ground, then one online tracker.

Same data, protocol and output as eval/wildtrack_official.py. Separate from guardrails/: it relies on WILDTRACK's exact
calibration and 1.85 m box convention. Online: every position is written using that moment and earlier ones only.

usage: wildtrack_tuned.py detect <weights.pt> <split> <out.pkl> [size]   needs the GPU
       wildtrack_tuned.py track <dets.pkl> <out.csv> [trained] [key=value ...]    jitter=<px> seed=<n> shakes the boxes first
       wildtrack_tuned.py tune <dets.pkl> <tries> [seed] [trained] [key=value ...]    random search; refuses test frames; needs motmetrics
"""
import math, pickle, sys, time
import numpy as np
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, "eval")
import wildtrack_official as wt

W, H, TALL = 1920, 1080, 1.85
# Both chosen on the validation frames 1600..1795 only. SET is for the unchanged detector, TRAINED for the fine-tuned one.
SET = dict(conf=0.2,        # weakest detection used
           px=0.04,         # pixel noise of a box edge, as a share of box height
           floor=0.1,       # m, calibration and labelling noise
           join=14,         # largest squared distance (in standard deviations) between detections of one person
           far=1.2,         # m, and never further apart than this
           miss=3,          # penalty for a camera that should see the spot but does not
           gain=1,          # weight of the detector's own confidence
           bias=0,          # added per camera: how much a detection of any strength counts
           new=1.5,         # score needed to start a track
           keep=0.5,        # score needed to continue one
           gate=1,          # m between prediction and detection
           near=0.5,        # m, two people cannot be closer than this
           vel=0.3,         # how much of the last movement is believed
           hold=5,          # frames a track survives unseen
           show=2)          # frames after the last sighting that a guessed position is still written
TRAINED = {**SET, "conf": 0.05, "px": 0.03, "join": 9, "miss": 2, "bias": 2, "keep": 0}


def detect(weights, frames, size):
    import cv2
    from ultralytics import YOLO
    m, out, t0 = YOLO(weights), {}, time.time()
    for f in frames:
        ims = [(c, cv2.imread(str(wt.DIR / f"images/{c}_{f:08d}.jpg"))) for c in wt.CAMS]
        out[f] = {}
        for c, im in ims:
            if im is None: continue
            b = m.predict(im, classes=[0], conf=.05, iou=.75, imgsz=size, device=0, verbose=False, max_det=200)[0].boxes
            out[f][c] = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()]
    print(f"{(time.time() - t0) / len(out):.2f} s per frame of 7 cameras"); return out


def inv(M):
    """2 x 2 symmetric matrix kept as (a, b, d): plain numbers are several times faster than numpy here."""
    a, b, d = M; k = a * d - b * b; return d / k, -b / k, a / k


class Cam:
    def __init__(self, name):
        P = wt.projection(name); self.P = P
        self.plane = {z: np.linalg.inv(np.c_[P[:, 0], P[:, 1], P[:, 2] * z + P[:, 3]]) for z in (0, TALL)}

    def spot(self, u, v, z, s):
        """Pixel -> ground position and its covariance for pixel noise s."""
        M = self.plane[z]; q = M @ (u, v, 1.0); p = q[:2] / q[2]
        J = (M[:2, :2] - np.outer(p, M[2, :2])) / q[2]
        return p, J @ J.T * s * s

    def place(self, box, o):
        x1, y1, x2, y2 = box; u, h = (x1 + x2) / 2, y2 - y1; parts = []
        if x1 < 3 or x2 > W - 3: h = max(h, (x2 - x1) * 2)
        if y2 < H - 4: parts.append(self.spot(u, y2, 0, o["px"] * h))
        if y1 > 4: parts.append(self.spot(u, y1, TALL, o["px"] * max(h, 1.0)))
        if not parts: return None
        A, B = [0, 0, 0], [0, 0]
        for (px, py), C in parts:
            a, b, d = inv((C[0, 0] + 1e-6, C[0, 1], C[1, 1] + 1e-6)); A[0] += a; A[1] += b; A[2] += d; B[0] += a * px + b * py; B[1] += b * px + d * py
        a, b, d = inv(A); p = a * B[0] + b * B[1], b * B[0] + d * B[1]
        k = 9 if x1 < 3 or x2 > W - 3 else 1        # cut off at the side: the middle is a guess
        return p, (a * k + o["floor"] ** 2, b * k, d * k + o["floor"] ** 2)

    def expects(self, x, y):
        """Box a person at x, y would have, if it is well inside the picture."""
        a, b = self.P @ (x, y, 0, 1), self.P @ (x, y, TALL, 1)
        if a[2] <= 0 or b[2] <= 0: return None
        (u, v1), v0 = b[:2] / b[2], a[1] / a[2]; w = .3 * (v0 - v1)
        return (u - w / 2, v1, u + w / 2, v0, a[2]) if 0 < u < W and 0 < v1 and v0 < H else None


CAM = None
def cams():
    global CAM
    CAM = CAM or {c: Cam(c) for c in wt.CAMS}; return CAM


def fuse(views, o):
    """One frame's detections -> [(x, y, score)]: groups with at most one box per camera."""
    pts = []
    for c, d in views.items():
        for *box, conf in d:
            if conf >= o["conf"] and (q := cams()[c].place(box, o)) is not None and wt.X0 - 1 < q[0][0] < wt.X0 + wt.W + 1 and wt.Y0 - 1 < q[0][1] < wt.Y0 + wt.H + 1:
                pts.append((c, q[0], q[1], float(conf), box))
    pts.sort(key=lambda p: -p[3] / (p[2][0] * p[2][2] - p[2][1] ** 2) ** .25)
    groups = []                                 # each: information matrix, weighted position, members by camera
    for c, p, C, conf, box in pts:
        best = None
        for g in groups:
            if c in g["m"]: continue
            ex, ey = p[0] - g["x"][0], p[1] - g["x"][1]
            if ex * ex + ey * ey > o["far"] ** 2: continue
            G = g["C"]; a, b, d = inv((C[0] + G[0], C[1] + G[1], C[2] + G[2])); d2 = a * ex * ex + 2 * b * ex * ey + d * ey * ey
            if d2 < o["join"] and (best is None or d2 < best[0]): best = d2, g
        a, b, d = inv(C)
        if best: g = best[1]; g["m"][c] = conf, box
        else: g = {"A": [0, 0, 0], "b": [0, 0], "m": {c: (conf, box)}}; groups.append(g)
        A, B = g["A"], g["b"]; A[0] += a; A[1] += b; A[2] += d; B[0] += a * p[0] + b * p[1]; B[1] += b * p[0] + d * p[1]
        a, b, d = g["C"] = inv(A); g["x"] = a * B[0] + b * B[1], b * B[0] + d * B[1]
    out, near = [], {c: d.tolist() for c, d in views.items()}
    for g in groups:
        x, y = g["x"]; s = sum(o["gain"] * math.log(k / (1 - min(k, .97))) + o["bias"] for k, _ in g["m"].values())
        for c, cam in cams().items():
            if c in g["m"] or c not in views or (b := cam.expects(x, y)) is None: continue
            # hidden behind a detected person who stands nearer (their feet are lower in the picture)?
            cover = 0
            for *k, conf in near[c]:
                if conf > .3 and k[3] > b[3] + 5:
                    cover = max(cover, max(0, min(b[2], k[2]) - max(b[0], k[0])) * max(0, min(b[3], k[3]) - max(b[1], k[1])) / ((b[2] - b[0]) * (b[3] - b[1])))
            s -= o["miss"] * max(0, 1 - 1.5 * cover)
        out.append((x, y, s))
    out.sort(key=lambda r: -r[2]); keep = []
    for r in out:
        if all(math.hypot(r[0] - k[0], r[1] - k[1]) >= o["near"] for k in keep): keep.append(r)
    return keep


def follow(spots, o):
    """spots: {frame: [(x, y, score)]} -> rows (frame, id, x, y)."""
    tracks, nxt, rows = [], 1, []
    for f in sorted(spots):
        det = [d for d in spots[f] if d[2] >= o["keep"]]
        for t in tracks: t["p"] = t["x"] + t["v"] * (t["lost"] + 1)
        used = set()
        # sure detections first, then the doubtful ones for whoever is left (as in ByteTrack)
        for lo, hi in ((o["new"], 1e9), (o["keep"], o["new"])):
            ds = [j for j, d in enumerate(det) if lo <= d[2] < hi]; ts = [t for t in tracks if not t.get("hit")]
            if not ds or not ts: continue
            D = np.array([[math.hypot(det[j][0] - t["p"][0], det[j][1] - t["p"][1]) for j in ds] for t in ts])
            G = np.array([[o["gate"] * (1 + .35 * t["lost"])] * len(ds) for t in ts])
            for a, b in zip(*linear_sum_assignment(np.where(D < G, D, 1e3))):
                if D[a, b] < G[a, b]:
                    t, d = ts[a], np.array(det[ds[b]][:2]); v = (d - t["x"]) / (t["lost"] + 1)
                    t["v"] = o["vel"] * v + (1 - o["vel"]) * t["v"] if t["n"] > 1 else v * .8
                    t.update(x=d, hit=True, lost=0, n=t["n"] + 1); used.add(ds[b])
        for j, d in enumerate(det):
            if j not in used and d[2] >= o["new"]:
                tracks.append({"id": nxt, "x": np.array(d[:2]), "v": np.zeros(2), "n": 1, "lost": 0, "hit": True}); nxt += 1
        for t in tracks:
            if t.pop("hit", False): pos = t["x"]
            else:
                t["lost"] += 1; pos = t["p"] if t["lost"] <= o["show"] and t["n"] > 2 else None
            if pos is not None and wt.inside(*pos): rows.append((f, t["id"], *pos))
        tracks = [t for t in tracks if t["lost"] <= (o["hold"] if t["n"] > 1 else 1) and wt.X0 - 1 < t["x"][0] < wt.X0 + wt.W + 1 and wt.Y0 - 1 < t["x"][1] < wt.Y0 + wt.H + 1]
    return rows


def options(words):
    return {**(TRAINED if "trained" in words else SET), **{k: float(v) for k, v in (x.split("=") for x in words if "=" in x)}}


def load(path):
    """Detections cached by detect here, or by wildtrack_official.py look (the unchanged detector)."""
    d = pickle.load(open(path, "rb"))
    return {f: {c: np.array([(*b["box"], b["conf"]) for b in v], float).reshape(-1, 5) if isinstance(v, list) else v for c, v in views.items()} for f, views in d.items()}


def shake(dets, px, seed):
    rng = np.random.default_rng(int(seed))
    return {f: {c: d + np.c_[rng.normal(0, px, (len(d), 4)), np.zeros(len(d))] for c, d in v.items()} for f, v in dets.items()}


def track(dets, o): return follow({f: fuse(v, o) for f, v in dets.items()}, o)


def tune(dets, tries, seed, start):
    assert max(dets) < 1800, "never tune on the test split"
    gt = wt.truth(sorted(dets)); copies = [dets] + [shake(dets, 1.5, k) for k in (101, 102, 103)]; rng = np.random.default_rng(seed); best = None
    space = dict(conf=(.05, .07, .1, .15, .2, .3, .4), gain=(.7, 1, 1.5, 2), px=(.02, .03, .04, .06), floor=(.07, .1, .15, .2), join=(6, 9, 14, 25), far=(.6, .9, 1.2),
                 miss=(0, .3, .6, .9, 1.3, 2, 3, 4), bias=(-1, -.5, 0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 5), new=(0, .8, 1.5, 2.5, 3.5, 5, 7), keep=(-2, -1, -.3, .5, 1.5, 3), gate=(.8, 1, 1.3, 1.6, 2), near=(.3, .4, .5, .6),
                 vel=(.15, .3, .5, .7, .9), hold=(1, 2, 3, 5, 8), show=(0, 1, 2))
    for k in range(tries):
        o = dict(best[1] if best else start)
        if k:
            for key in rng.choice(list(space), rng.integers(1, 4), replace=False): o[key] = space[key][rng.integers(len(space[key]))]
        if o["keep"] > o["new"]: continue
        got = []
        for d in copies:
            pred = {}
            for f, *r in track(d, o): pred.setdefault(f, []).append(r)
            got.append(wt.score(gt, pred))
        r = {k: float(np.mean([g[k] for g in got])) for k in got[0]}; v = r["IDF1"] + r["MOTA"] + .5 * r["MODA"]
        if best is None or v > best[0]: best = v, o; wt.show(f"try {k}", r); print(f"{v:.1f}", *(f"{a}={b}" for a, b in o.items()), flush=True)


if __name__ == "__main__":
    m, a = sys.argv[1], sys.argv[2:]
    if m == "detect": pickle.dump(detect(a[0], wt.split(a[1]), int(a[3]) if len(a) > 3 else 1280), open(a[2], "wb"))
    elif m == "tune": tune(load(a[0]), int(a[1]), int(a[2]) if len(a) > 2 else 0, options(a[3:]))
    else:
        o = options(a[2:])
        d = load(a[0]); d = shake(d, o["jitter"], o.get("seed", 0)) if o.get("jitter") else d
        np.savetxt(a[1], np.array(track(d, o)), "%.4f", delimiter=",")
