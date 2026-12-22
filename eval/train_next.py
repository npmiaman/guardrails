"""Learns how much each signal of guardrails/predict.py counts, and tests it. See specs/predict.md.

usage: train_next.py collect <tune|heldout> [cameras per km2]    the signals at every loss, once with earlier trips of others and once
                                                                  without any, as on the first day (journeys: eval/get_journeys.py)
       train_next.py fit [cameras per km2 ...]   learns from the tuning people (at 10 and 3 per km2), writes guardrails/next_camera.json, and says how it does on people left out
       train_next.py test <heldout> [cameras per km2]
"""
import json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
sys.path[:0] = [".", str(Path(__file__).parent)]
from guardrails.predict import WEIGHTS, Past, ranked, signals
from next_camera import DIR, MODE, losses, site

PULL, GOAL = 3.0, .92        # how strongly the weights are held back; how often the watch list should hold the right camera
SURE = 200, .8               # draws of the tuning people, and how high an answer of them the watch list keeps
file = lambda half, n: DIR / f"signals_{half}_{float(n):g}.npz"


def collect(job):
    half, per_km2, seed, kind = job
    roads, cams = site(per_km2, seed)
    all_ = sorted(losses(half, cams, kind, None), key=lambda x: x[8])
    out = []
    for user, _, a, b, _, _, heading, earlier, when in random.Random(1).sample(all_, min(150, len(all_))):
        past = Past((MODE[kind], x[2], x[3], x[4], x[6], x[7] and x[7][0]) for x in all_ if x[0] != user and x[8] < when - 3600)
        for p in (past, Past()):
            got = signals(roads, cams, a, earlier and earlier[0], MODE[kind], heading, p)
            if got: out.append((int(user), kind, p is past, len(p.trips.get((MODE[kind], a), ())), got[1], np.array([c == b for c in got[0]])))
    return out


def load(half, n):
    d = np.load(file(half, n), allow_pickle=False)
    cut = np.cumsum(d["sizes"])[:-1]
    return d["user"], d["kind"], d["past"], d["trips"], np.split(d["rows"], cut), np.split(d["right"], cut)


def fit(rows, right):
    """Weights under which the camera that was really next gets the highest chance (a conditional logit)."""
    X = np.concatenate(rows); mean, spread = X.mean(0).round(5), X.std(0).round(5); spread[spread < 1e-3] = 1; X = (X - mean) / spread         # a signal that never changes says nothing
    sizes = [len(r) for r in rows]; start = np.r_[0, np.cumsum(sizes)[:-1]]; of = np.repeat(np.arange(len(rows)), sizes); t = np.concatenate(right).astype(float)
    known = np.add.reduceat(t, start)[of]
    w0 = np.zeros(X.shape[1]); w0[0] = spread[0]        # to begin with, the map and the trips in the same direction

    def loss(w):
        s = X @ w; e = np.exp(s - np.maximum.reduceat(s, start)[of]); p = e / np.add.reduceat(e, start)[of]
        return -(np.log(p + 1e-300) * t).sum() + PULL * ((w - w0) @ (w - w0)), X.T @ ((p - t) * known) + 2 * PULL * (w - w0)
    w = minimize(loss, w0, jac=True, method="L-BFGS-B", options={"maxiter": 300}).x
    return {"mean": mean.round(5).tolist(), "spread": spread.round(5).tolist(), "weights": w.round(5).tolist()}


def judge(rows, right, w):
    """[(place of the right camera, chance of all cameras before it)]"""
    out = []
    for x, y in zip(rows, right):
        p = ranked(x, w); assert np.isfinite(p).all(); before = p > p[y][0] if y.any() else np.ones(len(p), bool)
        out.append((before.sum() if y.any() else 999, p[before].sum() if y.any() else 9.0, np.sort(p)[::-1]))
    return out


def enough(before, users):
    """The share of the chances a watch list needs to hold the right camera in GOAL of the cases. A few people move in their
    own way, so this is worked out again on people drawn again at random from the tuning ones, and a high one of the answers
    is kept: lists come out a little longer, but they still hold the camera for people who were not among the tuning ones."""
    rng, who = np.random.default_rng(0), np.unique(users)
    rows = {u: np.flatnonzero(users == u) for u in who}
    again = [np.quantile(before[np.concatenate([rows[u] for u in rng.choice(who, len(who))])], GOAL) for _ in range(SURE[0])]
    return float(np.quantile(again, SURE[1]))


def show(past, trips, judged, w):
    for name, sel in (("first day, no trips yet", ~past), ("with earlier trips of others", past)):
        v = [j for j, s in zip(judged, sel) if s]; k = np.array([j[0] for j in v])
        size = np.array([min(np.searchsorted(np.cumsum(j[2]), w["enough" if t else "enough_without_trips"]) + 1, len(j[2])) for j, t in zip(v, trips[sel])])
        print(f"  {name:30} n {len(v)}  " + "  ".join(f"first {n}: {np.mean(k < n):.0%}" for n in (1, 3, 5, 8, 10, 15)) + f"  | watch list holds it {np.mean(k < size):.0%}, usually {np.median(size):.0f} cameras, 9 in 10 lists up to {np.percentile(size, 90):.0f}")


if __name__ == "__main__":
    what, n = sys.argv[1], sys.argv[3] if len(sys.argv) > 3 else 10
    if what == "collect":
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", 10))) as pool: all_ = [x for v in pool.map(collect, [(sys.argv[2], float(n), s, k) for k in ("car", "bus", "person", "bike") for s in (0, 1, 2)]) for x in v]
        u, k, p, t, r, y = zip(*all_)
        np.savez_compressed(file(sys.argv[2], n), user=u, kind=k, past=p, trips=t, rows=np.concatenate(r), right=np.concatenate(y), sizes=[len(x) for x in r]); print(len(u), "rows of signals")
    elif what == "fit":
        got = [load("tune", n) for n in (sys.argv[2:] or ("10", "3"))]          # the tuning people, among dense and sparse cameras
        user, kind, past, trips = (np.concatenate([g[i] for g in got]) for i in range(4)); rows, right = [r for g in got for r in g[4]], [y for g in got for y in g[5]]; mode = np.array([MODE[k] for k in kind]); pick = lambda v, sel: [v[i] for i in np.flatnonzero(sel)]
        made, judged = {}, [None] * len(user); fold = {u: i % 5 for i, u in enumerate(np.random.default_rng(0).permutation(np.unique(user)))}; fold = np.array([fold[u] for u in user])
        for m in dict.fromkeys(MODE.values()):
            made[m] = fit(pick(rows, mode == m), pick(right, mode == m))
            for f in range(5):          # people the weights have not seen
                w, te = fit(pick(rows, (mode == m) & (fold != f)), pick(right, (mode == m) & (fold != f))), (mode == m) & (fold == f)
                for i, j in zip(np.flatnonzero(te), judge(pick(rows, te), pick(right, te), w)): judged[i] = j
            # the share of the chances that a watch list needs, so that it holds the right camera in GOAL of the cases
            for name, sel in (("enough", trips > 0), ("enough_without_trips", trips == 0)):
                made[m][name] = round(min(enough(np.array([j[1] for j, s in zip(judged, (mode == m) & sel) if s]), user[(mode == m) & sel]) + .001, .999), 3)
            print(m, made[m]["enough"], made[m]["enough_without_trips"])
        WEIGHTS.write_text(json.dumps({"_note": "Made by eval/train_next.py from GeoLife journeys (research use only). How much each signal in predict.py counts.", "modes": made}, indent=0), encoding="utf-8", newline="\n")
        for k in MODE: print(k, "(tuning people, each judged by weights learned without them)"); s = kind == k; show(past[s], trips[s], pick(judged, s), made[MODE[k]])
    else:
        user, kind, past, trips, rows, right = load(sys.argv[2], n); made = json.loads(WEIGHTS.read_text(encoding="utf-8"))
        for k in MODE:
            s = kind == k; print(f"{k}: {len(set(user[s]))} people"); w = made["modes"][MODE[k]]; show(past[s], trips[s], judge([rows[i] for i in np.flatnonzero(s)], [right[i] for i in np.flatnonzero(s)], w), w)
