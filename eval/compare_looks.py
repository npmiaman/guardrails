"""Would another person look model do better in the real system? Both WILDTRACK clips, many slightly moved boxes.

Everything slow is done once and kept in OUT; after that the whole engine is replayed without a graphics card.
GUARDRAILS_DATA: folder with data/, demo/ and weights/, if not this one. LOOKS_OUT: where everything is written.
usage (in this order):
  compare_looks.py frames                       decode the pictures that are used (about 3 GB)
  compare_looks.py looks NAME=weights.pt ...    detections, then looks of every model. Stops after 45 s: repeat until "all done"
  compare_looks.py fit NAME ...                 calibration from the tuning clip only
  compare_looks.py run LABEL NAME slope offset [clip ...]     one line of scores for each variation
  compare_looks.py table LABEL ...              means, and differences to the first label with their standard errors
Variation 0 is the boxes as found; in the others every edge is moved by about 1.5 pixels at random.
"""
import json, math, os, re, sys, time
from collections import defaultdict
from pathlib import Path
START = time.time()
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
import numpy as np

DATA, OUT = Path(os.environ.get("GUARDRAILS_DATA", ROOT)), Path(os.environ.get("LOOKS_OUT", "compare_looks_out")).resolve()
CLIPS = {"tuning": ("demo/cameras.json", "data/wildtrack/positions.json"),
         "second": ("data/wildtrack/heldout/cameras.json", "data/wildtrack/heldout/positions.json")}
SEEDS, STEP = 11, 0.5
os.chdir(DATA)


def truth(clip):
    return json.load(open(CLIPS[clip][1]))


def engine(clip):
    from guardrails.engine import Engine
    eng = Engine(CLIPS[clip][0], step_s=STEP, realtime=False)
    eng.audit = OUT / "audit.log"       # not next to the videos
    return eng


def frames():
    for clip in CLIPS:
        eng, n, a = engine(clip), len(truth(clip)), None
        for i in range(n):
            for c, cam in enumerate(eng.cameras.values()):
                f = cam.read(i * STEP)
                if a is None:
                    a = np.lib.format.open_memmap(OUT / f"{clip}.part.npy", "w+", np.uint8, (n, len(eng.cameras), *f.shape))
                    ok = np.zeros(a.shape[:2], bool)
                if f is not None:
                    a[i, c], ok[i, c] = f, True
        a.flush(); shape = a.shape; del a
        np.save(OUT / f"{clip}_ok.npy", ok)
        os.replace(OUT / f"{clip}.part.npy", OUT / f"{clip}.npy")
        print(clip, shape, "pictures missing:", int((~ok).sum()), f"{time.time() - START:.0f}s", flush=True)


def moved(clip, seed, shape):
    """dets[step][camera] with boxes moved and cut to the picture, as Engine._place does."""
    rng, (h, w) = np.random.default_rng(seed), shape
    def move(b):
        x1, y1, x2, y2 = (int(v) for v in (np.round(np.array(b) + rng.normal(0, 1.5, 4)) if seed else b))
        return max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    return [[[(k, c, move(b)) for k, c, b in cam] for cam in step] for step in json.load(open(OUT / f"{clip}_dets.json"))]


def people(dets):
    from guardrails.engine import big_enough
    return [(i, c, b) for i, step in enumerate(dets) for c, cam in enumerate(step) for k, _, b in cam if k == "person" and big_enough(b)]


def looks(models):
    import torch
    import cv2
    from concurrent.futures import ThreadPoolExecutor
    from guardrails import vision
    from guardrails.osnet_ain import osnet_ain_x1_0
    assert torch.cuda.is_available()
    vision.WEIGHTS = DATA / "weights"
    pics = {clip: np.load(OUT / f"{clip}.npy", mmap_mode="r") for clip in CLIPS}
    if any(not (OUT / f"{clip}_dets.json").exists() for clip in CLIPS):
        find = vision.Detector()
        for clip, p in pics.items():
            if (OUT / f"{clip}_dets.json").exists(): continue
            if time.time() - START > 30: return print("not finished, run again", flush=True)
            ok, out = np.load(OUT / f"{clip}_ok.npy"), []
            for i in range(len(p)):
                got = iter(find.batch([np.array(p[i, c]) for c in range(p.shape[1]) if ok[i, c]]))
                out.append([next(got) if ok[i, c] else [] for c in range(p.shape[1])])
            (OUT / f"{clip}_dets.json").write_text(json.dumps(out))
            print(clip, "found", sum(len(c) for s in out for c in s), f"{time.time() - START:.0f}s", flush=True)
        del find; torch.cuda.empty_cache()
    nets = {}
    for name, file in models.items():
        net, state = osnet_ain_x1_0(num_classes=1, pretrained=False), torch.load(file, weights_only=True)
        got = net.load_state_dict({k: v for k, v in state.items() if not k.startswith("classifier")}, strict=False)
        assert all("classifier" in k for k in got.missing_keys) and not got.unexpected_keys, got
        nets[name] = vision.Embedder(); nets[name].person = net.eval().cuda()
    with ThreadPoolExecutor(4) as pool:
        for seed in range(SEEDS):
            for clip, p in pics.items():
                if all((OUT / f"{clip}_{seed}_{m}.npy").exists() for m in nets): continue
                t0 = time.time()
                if t0 - START > 45: return print("not finished, run again", flush=True)
                who = people(moved(clip, seed, p.shape[2:4])); out = {m: [] for m in nets}
                part = lambda q: [cv2.resize(p[i, c, y1:y2, x1:x2], (128, 256)) for i, c, (x1, y1, x2, y2) in q]
                for crops in pool.map(part, [who[n:n + 64] for n in range(0, len(who), 64)]):
                    for m, e in nets.items(): out[m].append(np.stack(e.people(crops)))
                for m, v in out.items(): np.save(OUT / f"{clip}_{seed}_{m}.npy", np.concatenate(v))
                print(clip, seed, len(who), "people", f"{time.time() - t0:.1f}s", flush=True)
    print("all done", flush=True)


def replay(clip, seed, model):
    """The real engine on saved detections and looks. The pictures are empty: only sizes and positions are read from them."""
    eng, ok, n = engine(clip), np.load(OUT / f"{clip}_ok.npy"), len(truth(clip))
    shape = np.load(OUT / f"{clip}.npy", mmap_mode="r").shape[2:]
    dets = moved(clip, seed, shape[:2])
    vecs = dict(zip(people(dets), np.load(OUT / f"{clip}_{seed}_{model}.npy")))
    blank, log, now = [np.zeros(shape, np.uint8) for _ in eng.cameras], [], [0]
    start = [b.ctypes.data for b in blank]
    def where(crop):                    # which camera and box this piece of a blank picture is
        a = crop.ctypes.data
        c = next(c for c, s in enumerate(start) if s <= a < s + blank[c].nbytes)
        y, x = divmod((a - start[c]) // 3, shape[1])
        return now[0], c, (x, y, x + crop.shape[1], y + crop.shape[0])
    class Saved:
        def batch(self, frames): return [dets[now[0]][next(c for c, b in enumerate(blank) if b is f)] for f in frames]
    for c, cam in enumerate(eng.cameras.values()):
        cam.read = lambda t, c=c: blank[c] if ok[now[0], c] else None
    eng.detector = Saved()
    eng.embed = lambda kind, crops: [vecs[where(c)] if kind == "person" else np.zeros(8, np.float32) for c in crops]
    eng.mesh.observe = lambda *a: log.append((*a[:6], dict(a[6])))
    for now[0] in range(n):
        eng.step(); eng.t += STEP
    assert not eng.faults, eng.faults
    return log, eng.graph, eng.mesh.site


def marked(log, e2e):
    """The people wildtrack_e2e.score marks, in its order."""
    return list(dict.fromkeys(p for a in log if a[4] <= 5 and a[2] == "person" and (p := e2e.nearest(a[6], round(a[4], 2)))))


def follows(meshes, who, truth):
    """[(probability, right, wrong or unknown)] of each automatic handoff, judged as in handoff_reliability.py."""
    out = []
    assert len(meshes) == len(who)
    for m, p in zip(meshes, who):
        hops = {(h["cam"], h["track"]): h for h in next(iter(m.cases.values())).trail}
        for e in m.events:
            if e["action"] != "accept": continue
            v = [math.dist(q[:2], truth[i][p]) for t, q in hops[e["cam"], e["track"]]["path"].items()
                 if (i := round(t / STEP)) < len(truth) and p in truth[i]]
            out.append((e["p"], None if not v else bool(np.median(v) <= 2)))
    return out


def run(label, model, slope, offset, clips):
    from guardrails.engine import CALIBRATION
    path = sys.path[:]          # it puts the current folder first, which may hold another version of the code
    import cache
    import wildtrack_e2e as e2e
    sys.path[:] = path
    assert all(ROOT in Path(sys.modules[m].__file__).resolve().parents for m in ("wildtrack_e2e", "guardrails.engine", "cache"))
    used, Mesh = [], e2e.Mesh
    e2e.Mesh = lambda *a, **k: used.append(Mesh(*a, **k)) or used[-1]
    CALIBRATION["person"] = slope, offset       # the engine, both trackers and the mesh all read this one
    for seed in range(SEEDS):
        for clip in clips:
            file = OUT / f"score_{label}_{clip}_{seed}.json"
            if file.exists() or not (OUT / f"{clip}_{seed}_{model}.npy").exists(): continue
            t0 = time.time(); e2e.truth = truth(clip); used.clear()
            made = replay(clip, seed, model)
            t1 = time.time(); text = e2e.score(*made, 0.9)
            num = [float(v) for v in re.findall(r"([\d.]+)%", text)]
            links = eval(text.split("camera links ")[1], {"__builtins__": {}})
            h = follows(used, marked(made[0], e2e), e2e.truth)
            file.write_text(json.dumps({"right": num[0], "wrong": num[1], "none": num[2], "moved_right": num[4], "moved_wrong": num[5],
                                        "links_right": links.get("right", 0), "links_wrong": links.get("wrong", 0),
                                        "auto": sum(ok is not None for _, ok in h), "auto_wrong": sum(ok is False for _, ok in h),
                                        "said": [[p, ok] for p, ok in h], "model": model, "slope": slope, "offset": offset}))
            print(label, clip, seed, text.split(" | ")[1], links, "follows", [(round(p, 3), ok) for p, ok in h], f"engine {t1 - t0:.0f}s, score {time.time() - t1:.0f}s", flush=True)


def logistic(same, diff):
    """Class-balanced, as in market_mesh.py: its logit is the log likelihood ratio."""
    x = np.r_[same, diff]; y = np.r_[np.ones(len(same)), np.zeros(len(diff))]
    wt = np.where(y == 1, .5 / len(same), .5 / len(diff)); X = np.c_[x, np.ones_like(x)]; w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w)); w += np.linalg.solve((X * (wt * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (wt * (y - p)))
    return w


def fit(model):
    """People of the tuning clip, whoever stands within 0.7 m of a surveyed position: one average look per camera,
    against the others' in the other cameras."""
    from guardrails.engine import CALIBRATION
    log, _, _ = replay("tuning", 0, model)
    where, last = truth("tuning"), {}
    for cam, track, kind, first, t, emb, path in log:
        if kind == "person" and emb is not None: last[cam, track] = emb, path
    ids = {}
    for key, (emb, path) in last.items():
        votes = defaultdict(int)
        for t, q in path.items():
            i = round(t / STEP)
            if i < len(where) and where[i]:
                d, p = min((math.dist(q[:2], xy), p) for p, xy in where[i].items())
                votes[p if d <= .7 else None] += 1
        if votes and sum(votes.values()) >= 4:
            p = max(votes, key=votes.get)
            if p is not None and votes[p] >= .8 * sum(votes.values()): ids[key] = p, emb
    keys = list(ids); same, diff = [], []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if a[0] != b[0]: (same if ids[a][0] == ids[b][0] else diff).append(float(ids[a][1] @ ids[b][1]))
    w = logistic(same, diff); slope, offset = CALIBRATION["person"]
    q = lambda v: " ".join(f"{x:.2f}" for x in np.quantile(v, (.05, .5, .95)))
    print(f"{model}: {len(same)} same, {len(diff)} different pairs | similarity 5/50/95%: same {q(same)}, different {q(diff)} | "
          f"fitted slope {w[0]:.2f} offset {w[1]:.2f} | strangers over even odds: now {np.mean(slope * np.array(diff) + offset > 0):.1%}, "
          f"fitted {np.mean(w[0] * np.array(diff) + w[1] > 0):.1%}", flush=True)


def table(labels):
    for clip in CLIPS:
        got = {l: {s: json.load(open(f)) for s in range(SEEDS) if (f := OUT / f"score_{l}_{clip}_{s}.json").exists()} for l in labels}
        print(clip)
        for l, runs in got.items():
            if not runs: continue
            mean = lambda k: np.mean([r[k] for r in runs.values()])
            line = f"  {l:14} n={len(runs):2} right {mean('right'):.1f} ({min(r['right'] for r in runs.values()):.0f}-{max(r['right'] for r in runs.values()):.0f})"
            line += "".join(f", {k} {mean(k):.1f}" for k in ("wrong", "none", "moved_right", "moved_wrong"))
            line += "".join(f", {k} {sum(r[k] for r in runs.values())}" for k in ("links_right", "links_wrong", "auto", "auto_wrong"))
            both = sorted(set(runs) & set(got[labels[0]]))
            if l != labels[0] and len(both) > 1:
                for k in ("right", "wrong", "none"):
                    d = np.array([runs[s][k] - got[labels[0]][s][k] for s in both])
                    line += f" | {k} {d.mean():+.1f} ({d.std(ddof=1) / len(d) ** .5:.1f})"
            print(line)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    what, *rest = sys.argv[1:]
    sys.argv = sys.argv[:1]             # wildtrack_e2e reads it too
    if what == "frames": frames()
    elif what == "looks": looks(dict(a.split("=", 1) for a in rest))
    elif what == "fit": [fit(m) for m in rest]
    elif what == "run": run(rest[0], rest[1], float(rest[2]), float(rest[3]), rest[4:] or list(CLIPS))
    elif what == "table": table(rest)
