"""A fresh test set for the next-camera predictor: GeoLife people who never wrote down how they travelled, so neither the tuning
nor the held-out half (eval/get_journeys.py uses only people with labels.txt). Same box, same 15 s cut, same 20 points at least.

The way of travelling is guessed from speed by a rule fixed before any result was seen:
  speed between points (metres / seconds, at most 30 s apart), then the median over 31 points around each point;
  walk under 2 m/s, bicycle 2 to 6, vehicle above 8, between 6 and 8 nobody is sure and it is dropped.
  The piece is cut where the guess changes; a run is kept if it has 20 points or more and its 95th percentile speed fits the guess
  (walk under 3 m/s, bicycle under 8 m/s), else it is dropped. Car and bus cannot be told apart: both are "vehicle" (kind "car").
User ids are written as 1001 + 2 * n (n = 0, 1, ... in GeoLife order), always odd, so next_camera.losses keeps them all with half
"heldout"; the real GeoLife ids are in "geolife".

usage: python -I eval/fresh_journeys.py geolife.zip            makes data/journeys_fresh/journeys.npz (copies data/journeys/roads.json)
       python -I eval/fresh_journeys.py geolife.zip check      how often the rule agrees with the labels of the labelled people
"""
import json, re, shutil, sys, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from get_journeys import BOX, KIND, one

out = Path("data/journeys_fresh")


def speeds(p):
    """Median speed around each point, metres a second."""
    k, m = 111_195.0, 111_195.0 * np.cos(np.radians(p[:, 1]))
    d = np.hypot(np.diff(p[:, 1]) * k, np.diff(p[:, 2]) * m[1:]); t = np.diff(p[:, 0])
    v = np.where((t > 0) & (t <= 30), d / np.maximum(t, 1e-9), np.nan); v = np.r_[v[:1], v]
    pad = np.pad(v, 15, mode="edge"); w = np.lib.stride_tricks.sliding_window_view(pad, 31)
    return np.nanmedian(w, 1), v


def guess(piece):
    """[(kind, run)] of one piece by the rule above."""
    med, v = speeds(piece)
    label = np.select([med < 2, (med >= 2) & (med <= 6), med > 8], [0, 1, 2], 3)
    found = []
    for run, lab, raw in zip(np.split(piece, np.flatnonzero(np.diff(label)) + 1), np.split(label, np.flatnonzero(np.diff(label)) + 1), np.split(v, np.flatnonzero(np.diff(label)) + 1)):
        if lab[0] == 3 or len(run) < 20: continue
        top = np.nanpercentile(raw, 95) if np.isfinite(raw).any() else np.inf
        if (lab[0] == 0 and top >= 3) or (lab[0] == 1 and top >= 8): continue
        found.append((("person", "bike", "car")[lab[0]], run))
    return found


def unlabelled(job):
    file, user = job
    found = []
    with zipfile.ZipFile(file) as z:
        for n in z.namelist():
            if f"/Data/{user}/" not in n or not n.endswith(".plt"): continue
            v = [r.split(",") for r in z.read(n).decode().splitlines()[6:]]
            p = np.array([[float(r[4]) * 86400, float(r[0]), float(r[1])] for r in v if len(r) == 7])
            if not len(p): continue
            p = p[(p[:, 1] > BOX[0]) & (p[:, 1] < BOX[2]) & (p[:, 2] > BOX[1]) & (p[:, 2] < BOX[3])]
            if len(p) < 20: continue
            p = p[np.argsort(p[:, 0], kind="stable")]
            for piece in np.split(p, np.where(np.diff(p[:, 0]) > 15)[0] + 1):
                if len(piece) >= 20: found += guess(piece)
    return user, found


if __name__ == "__main__":
    file = Path(sys.argv[1])
    with zipfile.ZipFile(file) as z:
        names = z.namelist()
    users = sorted({m[1] for n in names if (m := re.search(r"/Data/(\d+)/Trajectory/", n))})
    labelled = {m[1] for n in names if (m := re.search(r"/Data/(\d+)/labels\.txt$", n))}
    if sys.argv[2:] == ["check"]:          # the rule on the labelled people's labelled pieces
        agree = {}
        with ProcessPoolExecutor(3) as pool:
            for _, found in pool.map(one, [(file, u) for u in sorted(labelled)]):
                for kind, piece in found:
                    for g, run in guess(piece): agree.setdefault(kind, {}).setdefault(g, 0); agree[kind][g] += len(run)
        for kind, v in agree.items(): print(kind, "points guessed as", v)
        sys.exit()
    fresh = [u for u in users if u not in labelled]
    data, meta, ids = [], [], []
    with ProcessPoolExecutor(3) as pool:
        for i, (user, found) in enumerate(pool.map(unlabelled, [(file, u) for u in fresh])):
            for kind, piece in found: meta.append([str(1001 + 2 * i), kind, len(piece)]); ids.append(user); data.append(piece)
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path("data/journeys/roads.json"), out / "roads.json")
    np.savez_compressed(out / "journeys.npz", points=np.concatenate(data), meta=np.array(json.dumps(meta)), geolife=np.array(ids))
    print(len(fresh), "people without labels,", len({m[0] for m in meta}), "with pieces in the box;", {k: (sum(m[1] == k for m in meta), len({m[0] for m in meta if m[1] == k})) for k in ("person", "bike", "car")}, "(pieces, people)")
