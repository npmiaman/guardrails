"""Whole pipeline on real video (WILDTRACK: 4 cameras, dense crowd): detect, track, embed, hand off.

Marks every person visible in the first 5 s, each in their own case, then asks at every later moment
"where are they now?" and compares with the surveyed position. Detections are cached, so reruns take
seconds; pass --fresh after changing the detector or embedder. usage: [heldout] [--fresh]
"""
import hashlib, json, math, os, sys, time
from collections import Counter, defaultdict
import numpy as np
sys.path[:0] = [".", "eval"]
import cache
from guardrails.engine import CALIBRATION, Engine
from guardrails.mesh import Mesh, Transit

HELD = "heldout" in sys.argv
DIR, NEAR = "data/wildtrack/heldout" if HELD else "data/wildtrack", 2.0
CACHE, CONFIG = f"{DIR}/dets.npz", f"{DIR}/cameras.json" if HELD else "demo/cameras.json"
truth = json.load(open(f"{DIR}/positions.json"))
cached = cache.load_looks(CACHE) if os.path.exists(CACHE) and "--fresh" not in sys.argv else None
dets, embs = cached or ([], {})


def build_log():
    eng = Engine(CONFIG, step_s=0.5, realtime=False)
    detect, embed, calls, log = eng.detector, eng.embed, iter(list(dets)), []
    def det(frame):
        if cached: return next(calls)
        dets.append(detect(frame)); return dets[-1]
    def emb(kind, crops):
        keys = [(kind, c.shape, hashlib.md5(c.tobytes()).digest()) for c in crops]
        new = [i for i, k in enumerate(keys) if k not in embs]
        if new: embs.update(zip([keys[i] for i in new], embed(kind, [crops[i] for i in new])))
        return [embs[k] for k in keys]
    eng.detector, eng.embed = det, emb
    eng.mesh.observe = lambda *a: log.append((*a[:6], dict(a[6])))
    t0 = time.time()
    for _ in truth:
        eng.step(); eng.t += eng.step_s
    if not cached:
        print(f"{(time.time() - t0) / len(dets) * 1000:.0f} ms per camera frame")
        cache.save_looks(CACHE, dets, embs)
    return log, eng.graph, eng.mesh.site


def nearest(path, t):
    i = round(t / 0.5)
    if t not in path or i >= len(truth) or not truth[i]: return None
    d, p = min((math.dist(path[t][:2], xy), p) for p, xy in truth[i].items())
    return p if d <= 0.7 else None


def score(log, graph, site, auto):
    steps, marks, count, moved, errs, links = defaultdict(list), {}, Counter(), Counter(), [], Counter()
    for a in log:
        steps[round(a[4], 2)].append(a)
        if a[4] <= 5 and a[2] == "person" and (p := nearest(a[6], round(a[4], 2))): marks.setdefault(p, a)
    for p, a in marks.items():
        m = Mesh({k: Transit(graph, graph, k) for k in CALIBRATION}, CALIBRATION, auto=auto, site=site)
        case = None
        for t in sorted(steps):
            for x in steps[t]:
                if x is a: case = m.open_case(*x[:6], "eval", x[6])
                else: m.observe(*x)
            i = round(t / 0.5)
            if case is None or t <= a[4] or p not in truth[i]: continue
            w = case.where()
            if w is None or t - w[0] > 1:
                count["lost"] += 1; i0 = round(a[4] / 0.5)
                moved["lost"] += p in truth[i0] and math.dist(truth[i0][p], truth[i][p]) > NEAR
                continue
            errs.append(math.dist(w[1:3], truth[i][p]))
            count["right" if errs[-1] <= NEAR else "wrong"] += 1
            i0 = round(a[4] / 0.5)
            if p in truth[i0] and math.dist(truth[i0][p], truth[i][p]) > NEAR:    # has really moved away
                moved["right" if errs[-1] <= NEAR else "wrong"] += 1
        for h in case.trail[1:]:
            v = [math.dist(q[:2], truth[round(t / 0.5)][p]) for t, q in h["path"].items() if p in truth[round(t / 0.5)]]
            links["unknown" if not v else "right" if np.median(v) <= NEAR else "wrong"] += 1
    n, k = sum(count.values()), max(sum(moved.values()), 1)
    return (f"{len(marks)} people | right place (<{NEAR:.0f} m) {count['right'] / n:.1%}, wrong place {count['wrong'] / n:.1%}, "
            f"no fresh position {count['lost'] / n:.1%} | once they moved >2 m from the mark ({k / n:.0%} of moments): right {moved['right'] / k:.1%}, wrong {moved['wrong'] / k:.1%}, none {moved['lost'] / k:.1%} | median error {np.median(errs):.2f} m | camera links {dict(links)}")


if __name__ == "__main__":
    logfile = f"{DIR}/log.npz"          # --replay: skip straight to scoring (after changing only mesh.py)
    if "--replay" in sys.argv:
        log, graph, site = cache.load_log(logfile)
    else:
        log, graph, site = build_log()
        cache.save_log(logfile, log, graph, site)
    for name, auto in (("tracker, no mesh", 1.1), ("mesh auto>=0.8", 0.8), ("mesh auto>=0.9", 0.9), ("mesh auto>=0.97", 0.97)):
        print(f"{name:16}", score(log, graph, site, auto))
