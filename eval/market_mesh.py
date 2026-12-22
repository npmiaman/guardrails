"""Replay real pedestrians across 6 real cameras (Market-1501) through the production Mesh.

Learns appearance calibration and travel times on the 751 training people, scores on 750 others.
usage: market_mesh.py [mesh|nomesh] [auto_threshold] [human] [write]
human = an operator who confirms the right person when it is in the shortlist of 3
write = make the calibration fitted here the one the engine uses
"""
import re, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, ".")
from guardrails import calibration
from guardrails.mesh import HORIZON, Mesh, Transit

FPS, CAMS = 25, range(1, 7)
def tracklets(*splits):
    groups = defaultdict(list)
    for s in splits:
        d = np.load(f"data/market_{s}.npz")
        for f, n in zip(d["f"], d["n"]):
            pid, cam, seq, fr = map(int, re.match(r"(-?\d+)_c(\d)s(\d)_(\d+)", n).groups())
            if pid != -1: groups[seq, cam, pid].append((fr / FPS, f))
    out = defaultdict(list)
    for (seq, cam, pid), obs in groups.items():
        obs.sort(key=lambda o: o[0]); run = [obs[0]]
        for o in obs[1:] + [None]:
            if o is None or pid == 0 or o[0] - run[-1][0] > 10:
                e = np.mean([r[1] for r in run], 0)
                out[seq].append(dict(pid=pid, cam=cam, first=run[0][0], last=run[-1][0], emb=e / np.linalg.norm(e))); run = []
            if o: run.append(o)
    for s in out:
        out[s].sort(key=lambda x: x["first"])
        for i, x in enumerate(out[s]): x["id"] = i
    return out

mode, auto, human = sys.argv[1], float(sys.argv[2]), "human" in sys.argv
train, test = tracklets("bounding_box_train"), tracklets("bounding_box_test", "query")
same, diff, trips = [], [], []
rng = np.random.default_rng(0)
for tl in train.values():
    by = defaultdict(list)
    for x in tl: by[x["pid"]].append(x)
    for xs in by.values():
        for a, b in zip(xs, xs[1:]):
            if 0 <= b["first"] - a["last"] + 5 <= HORIZON: trips.append((a["cam"], b["cam"], b["first"] - a["last"]))
        same += [float(a["emb"] @ b["emb"]) for i, a in enumerate(xs) for b in xs[i+1:] if a["cam"] != b["cam"]]
    for _ in range(20000):
        a, b = rng.choice(len(tl), 2)
        if tl[a]["pid"] != tl[b]["pid"] and tl[a]["cam"] != tl[b]["cam"]: diff.append(float(tl[a]["emb"] @ tl[b]["emb"]))
# class-balanced logistic fit: its logit is the log likelihood ratio
x = np.r_[same, diff]; y = np.r_[np.ones(len(same)), np.zeros(len(diff))]
wt = np.where(y == 1, .5 / len(same), .5 / len(diff)); X = np.c_[x, np.ones_like(x)]; w = np.zeros(2)
for _ in range(50):
    p = 1 / (1 + np.exp(-X @ w)); w += np.linalg.solve((X * (wt * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (wt * (y - p)))
print(f"look calibration: slope {w[0]:.2f}, offset {w[1]:.2f}; the engine uses", calibration.load()["person"])
if "write" in sys.argv: calibration.save("person", *w, "Market-1501, the 751 training people (eval/market_mesh.py)")

def transit():
    tr = Transit(CAMS)
    if mode == "mesh":
        for t in trips: tr.learn(*t)
    else:                       # any camera, any time within the horizon: appearance decides alone
        tr.density = lambda a, b, dt: 1 / 6 / HORIZON if dt <= HORIZON else 0.0
    return tr
tr = transit()
good = bad = sightings = cases = hijacked = clean = refer_hit = stops = asked = picked = 0
for seq, tl in test.items():
    by = defaultdict(list)
    for x in tl:
        if x["pid"] > 0: by[x["pid"]].append(x)
    firsts = np.array([x["first"] for x in tl])
    for pid, xs in by.items():
        truth = [xs[0]]
        for x in xs[1:]:
            if x["first"] - truth[-1]["last"] > HORIZON: break
            truth.append(x)
        m = Mesh({"person": tr}, {"person": tuple(w)}, auto=auto)
        s = xs[0]
        # traffic level comes from what the cameras saw in the 10 minutes before the mark
        m.start = max(tl[0]["first"], s["first"] - HORIZON)
        for x in tl[np.searchsorted(firsts, m.start):s["id"]]: m.arrivals[x["cam"], "person"][x["id"]] = x["first"]
        case = m.open_case(s["cam"], s["id"], "person", s["first"], s["last"], s["emb"], "eval")
        cases += 1; sightings += len(truth) - 1; wrong = False; shown = set()
        for x in tl[s["id"] + 1:]:
            held = case.candidates      # ending a case clears them
            m.tick(x["first"])
            if case.status != "tracking": break
            n = len(case.trail)
            m.observe(x["cam"], x["id"], "person", x["first"], x["last"], x["emb"])
            if len(case.trail) > n:
                if x["pid"] == pid: good += 1
                else: bad += 1; wrong = True; break
            elif human:
                new = [k for k, _, in [((c, t), 0) for c, t, _ in m.suggestions(case)] if k not in shown]
                asked += len(new); shown |= set(new)
                for c, t in new:
                    if tl[t]["pid"] == pid: m.accept(case.id, c, t); picked += 1; break
        if case.status == "tracking": held = case.candidates
        hijacked += wrong
        got = {h["track"] for h in case.trail}
        left = [x for x in truth if x["id"] not in got]
        clean += not wrong and not left
        if left and not wrong:
            stops += 1; ids = {x["id"] for x in left}
            refer_hit += any(k[1] in ids for k, _ in sorted(held.items(), key=lambda kv: -kv[1]["w"])[:3])
print(f"{mode:7} auto>={auto}: cases {cases} | auto handoffs {good+bad}, correct {good/max(good+bad,1):.1%} | "
      f"sightings linked {(good+picked)/sightings:.1%} of {sightings} | cases that jumped to a stranger {hijacked/cases:.1%} | "
      f"fully right end to end {clean/cases:.1%} | when it held back, true person in top 3: {refer_hit}/{stops}"
      + (f" | operator shown {asked/cases:.1f} photos per case" if human else ""))
