"""When the mesh says it is 90% sure, is it right 90% of the time? Real video, tracks from wildtrack_e2e.py.

Follows everyone visible in the first 5 s, lets the mesh decide from 50% up, and compares the probability it
gave each handoff with how often it was right: within 2 m of that person, over the time both were seen.
usage: handoff_reliability.py [log.npz ...]     default: both WILDTRACK clips. Run wildtrack_e2e.py on them first
"""
import json, math, os, sys
from collections import defaultdict
import numpy as np
sys.path[:0] = [".", "eval"]
import cache
from guardrails.engine import CALIBRATION
from guardrails.mesh import Mesh, Transit

NEAR, BUCKETS = 2.0, (.5, .6, .7, .8, .9, .95, .99, 1.0001)


def handoffs(log, graph, site, truth, auto):
    """[(probability, right or wrong or None if the person's position is not known then)]"""
    steps, marks, out = defaultdict(list), {}, []
    for a in log:
        t = round(a[4], 2); steps[t].append(a); i = round(t / .5)
        if a[4] <= 5 and a[2] == "person" and t in a[6] and i < len(truth) and truth[i]:
            d, p = min((math.dist(a[6][t][:2], xy), p) for p, xy in truth[i].items())
            if d <= .7: marks.setdefault(p, a)
    for p, a in marks.items():
        m, case = Mesh({k: Transit(graph, graph, k) for k in CALIBRATION}, CALIBRATION, auto=auto, site=site), None
        for t in sorted(steps):
            for x in steps[t]:
                if x is a: case = m.open_case(*x[:6], "eval", x[6])
                else: m.observe(*x)
        hops = {(h["cam"], h["track"]): h for h in case.trail}
        for e in m.events:
            if e["action"] != "accept": continue
            v = [math.dist(q[:2], truth[i][p]) for t, q in hops[e["cam"], e["track"]]["path"].items()
                 if (i := round(t / .5)) < len(truth) and p in truth[i]]
            out.append((e["p"], None if not v else float(np.median(v)) <= NEAR))
    return out


def table(pairs):
    known = [(p, ok) for p, ok in pairs if ok is not None]
    print(f"  {len(known)} handoffs, {len(pairs) - len(known)} more where the true position is unknown")
    gap = 0
    for lo, hi in zip(BUCKETS, BUCKETS[1:]):
        b = [(p, ok) for p, ok in known if lo <= p < hi]
        if b:
            said, was = (float(np.mean(x)) for x in zip(*b)); gap += len(b) / len(known) * abs(said - was)
            print(f"  said {lo:.0%}-{min(hi, 1):.0%}: {len(b):4d} handoffs, mean {said:.1%}, right {was:.1%}")
    if known: print(f"  calibration error (mean gap between said and right): {gap:.1%}")


if __name__ == "__main__":
    files = sys.argv[1:] or ["data/wildtrack/log.npz", "data/wildtrack/heldout/log.npz"]
    for auto in (.5, .9):
        every = []
        for f in files:
            truth = json.load(open(os.path.join("data/wildtrack/heldout" if "heldout" in f else "data/wildtrack", "positions.json")))
            every += handoffs(*cache.load_log(f), truth, auto)
        print(f"deciding from {auto:.0%} up:"); table(every)
