"""Which camera sees them next? Real journeys (eval/get_journeys.py), pretend cameras at random street points.

A camera sees whoever comes within SEES metres. Each time somebody leaves one camera and later reaches another, the methods
have to name it. People are split in two halves by number: even for tuning, odd held out. What others did is learned only from
other people's trips at an earlier time. usage: next_camera.py tune|heldout [cameras per km2]
"""
import json, math, random, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, ".")
from guardrails.mesh import SPEED, Transit, build_graph
from guardrails.predict import MODES, Past, Roads, bearing, expect, metres, predict

SEES, LONGEST, AREA = 25.0, 1800.0, 45.0
DIR = Path("data/journeys")


def losses(half, cams, only, limit=150):
    """[(kind, camera, next camera, seconds between, metres a second in view, heading in view, (the camera
    before, seconds earlier) or None, time)], at most `limit` a kind."""
    d = np.load(DIR / "journeys.npz", allow_pickle=False)
    meta, points = json.loads(str(d["meta"])), d["points"]
    names, xy = list(cams), np.array([cams[c] for c in cams])
    k, m = 111_195.0, 111_195.0 * math.cos(math.radians(39.99))
    out, at = defaultdict(list), 0
    for user, kind, n in meta:
        p, at = points[at:at + n], at + n
        if kind != only or (int(user) % 2 == 0) != (half == "tune"): continue
        far = np.hypot((p[:, 1, None] - xy[:, 0]) * k, (p[:, 2, None] - xy[:, 1]) * m)
        near = far.argmin(1); seen = np.where(far[np.arange(n), near] < SEES, near, -1)
        visits = []                                                         # [camera, first point, last point]
        for i in np.flatnonzero(seen >= 0):
            if visits and visits[-1][0] == seen[i] and p[i, 0] - p[visits[-1][2], 0] < 30: visits[-1][2] = i
            else: visits.append([seen[i], i, i])
        for n_, (a, b) in enumerate(zip(visits, visits[1:])):
            c = visits[n_ - 1] if n_ else None
            earlier = (names[c[0]], p[a[2], 0] - p[c[2], 0]) if c and p[a[2], 0] - p[c[2], 0] <= LONGEST else None
            gap = p[b[1], 0] - p[a[2], 0]
            if not 2 <= gap <= LONGEST: continue
            i = max(a[2] - 1, 0) if a[1] == a[2] else a[1]                  # what the camera could measure while they were in view
            i = max(i, a[2] - 6); t = p[a[2], 0] - p[i, 0]; went = metres(p[i, 1:], p[a[2], 1:])
            out[kind].append((user, kind, names[a[0]], names[b[0]], gap, went / t if t > 0 and went > 5 else None, bearing(p[i, 1:], p[a[2], 1:]) if went > 5 else None, earlier, p[a[2], 0]))
    rng = random.Random(0)
    return [x for v in out.values() for x in rng.sample(v, min(limit, len(v)))] if limit else [x for v in out.values() for x in v]


def site(per_km2, seed):
    roads = Roads(**json.loads((DIR / "roads.json").read_text()))
    spots, rng, cams = sorted(n for n in roads.main if roads.size[n] or seed < 0), random.Random(seed), {}
    while len(cams) < per_km2 * AREA:
        p = roads.at[rng.choice(spots)]
        if all(metres(p, q) > 60 for q in cams.values()): cams[f"c{len(cams)}"] = p
    return roads, cams


def run(job):
    half, per_km2, seed, only, options = job
    roads, cams = site(per_km2, seed); graph = build_graph([{"id": c, "lat": p[0], "lon": p[1]} for c, p in cams.items()])
    old = {k: Transit(cams, graph, k) for k in SPEED}; rows = []; before = defaultdict(list)
    for x in losses(half, cams, only, None): before[x[2]].append(x)
    for user, kind, a, b, gap, speed, heading, earlier, when in losses(half, cams, only):
        k = "person" if kind == "person" else "vehicle"
        usual = SPEED[k] if kind != "bike" else (4.0, .45)
        mu, sd = usual
        near = sorted(cams, key=lambda c: metres(cams[a], cams[c]))
        lists = {"nearest": [(c, None, None) for c in near[1:6]] , "today": [(c, math.exp(m - 2 * s) - 2, math.exp(m + 2 * s) - 2) for c, (_, m, s) in sorted(old[k].edges(a).items(), key=lambda e: -e[1][0])]}
        for name, o in options.items():
            if o:           # settings to try
                v = math.exp((1 - o["blend"]) * math.log(mu) + o["blend"] * math.log(min(max(speed, .3), 30))) if speed else mu
                r = predict(roads, cams, a, 0, v, sd, heading, area=False, driving=MODES[MODE[kind]][4], **{x: y for x, y in o.items() if x != "blend"})
            else:
                seen = [(earlier[0], 0), (a, earlier[1])] if earlier and name != SHIPPED[0] else [(a, 0)]
                past = Past((MODE[kind], x[2], x[3], x[4], x[6]) for x in before[a] if x[0] != user and x[8] < when - 3600) if name in SHIPPED[4:] else None
                r = expect(roads, cams, seen, gap / 2 if name == SHIPPED[3] else 0, MODE[kind], heading if name in SHIPPED[2:5] else None, past=past, area=False)
            lists[name] = [(c["id"], c["from"], c["to"], c["p"] / max(1 - r["gone"], 1e-9)) for c in r["cameras"]]
        for name, v in lists.items():
            place = next((i for i, x in enumerate(v) if x[0] == b), 999)
            intime = place < 999 and v[place][1] is not None and v[place][1] <= gap <= v[place][2]
            sure = v[0][3] if v and len(v[0]) > 3 else -1
            rows.append((kind, name, place < 1, place < 3, place < 5, intime, user, sure))
    return rows


MODE = {"person": "walk", "bike": "bicycle", "car": "vehicle", "bus": "vehicle"}
SHIPPED = ["from one sighting", "from the last two sightings", "and the direction they left in", "and half of the gap has passed", "direction and earlier trips of others", "earlier trips, direction not known"]


def table(half, per_km2, options=dict.fromkeys(SHIPPED), seeds=(0, 1, 2)):
    with ProcessPoolExecutor(12) as pool: rows = [r for v in pool.map(run, [(half, per_km2, s, k, options) for k in MODE for s in seeds]) for r in v]
    for kind in MODE:
        mine = [r for r in rows if r[0] == kind]
        if not mine: continue
        print(f"\n{kind}: {sum(r[1] == 'nearest' for r in mine)} losses of {len({r[6] for r in mine})} people, {per_km2:g} cameras per km2")
        for name in dict.fromkeys(r[1] for r in mine):
            v = np.array([r[2:6] for r in mine if r[1] == name], float).mean(0)
            print(f"  {name:36} first {v[0]:4.0%}  top 3 {v[1]:4.0%}  top 5 {v[2]:4.0%}  in the stated time {v[3]:4.0%}")
    print("\nHow often the first guess is right, by the chance it was given (among those seen again):")
    for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
        v = [(r[7], r[2]) for r in rows if r[1] == SHIPPED[2] and lo <= r[7] < hi]
        if v: print(f"  said {np.mean([x[0] for x in v]):4.0%}: right {np.mean([x[1] for x in v]):4.0%} of {len(v)}")


if __name__ == "__main__":
    table(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 10)
