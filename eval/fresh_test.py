"""eval/train_next.py collect and test, unchanged, on the fresh people of eval/fresh_journeys.py (data/journeys_fresh) instead of
data/journeys. The weights are only read. Earlier trips are those of other fresh people with the same guessed way of travelling.

usage: fresh_test.py collect|test [cameras per km2]       WORKERS processes (default 3)
"""
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path[:0] = [".", str(Path(__file__).parent)]
import next_camera, train_next
next_camera.DIR = train_next.DIR = Path("data/journeys_fresh")       # also in the worker processes, which run this part again
KINDS = "person", "bike", "car"                                      # car here is any vehicle: car and bus are not told apart

if __name__ == "__main__":
    what, n = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "10"
    if what == "collect":                                            # the ids are all odd, so half "heldout" keeps everybody
        with ProcessPoolExecutor(int(os.environ.get("WORKERS", 3))) as pool:
            all_ = [x for v in pool.map(train_next.collect, [("heldout", float(n), s, k) for k in KINDS for s in (0, 1, 2)]) for x in v]
        u, k, p, t, r, y = zip(*all_)
        np.savez_compressed(train_next.file("fresh", n), user=u, kind=k, past=p, trips=t, rows=np.concatenate(r), right=np.concatenate(y), sizes=[len(x) for x in r]); print(len(u), "rows of signals")
    else:
        user, kind, past, trips, rows, right = train_next.load("fresh", n); made = json.loads(train_next.WEIGHTS.read_text(encoding="utf-8"))
        for k in KINDS:
            s = kind == k
            if not s.any(): continue
            print(f"{k}: {len(set(user[s]))} people, {int((s & past).sum())} losses"); w = made["modes"][next_camera.MODE[k]]
            train_next.show(past[s], trips[s], train_next.judge([rows[i] for i in np.flatnonzero(s)], [right[i] for i in np.flatnonzero(s)], w), w)
