"""WILDTRACK under the published protocol, so scores can be compared with papers.

Protocol, read from TrackTacular (github.com/tteepe/TrackTacular: datasets/pedestrian_dataset.py, evaluation/) and
MVDet (github.com/hou-yz/MVDet: evaluation/pyeval/CLEAR_MOD_HUN.py):
- 7 cameras, 400 annotated frames at 2 per second. Test = the last 40 (frames 1800..1995). Nothing here may be
  tuned or trained on those. Validation = 1600..1795.
- 480 x 1440 cells of 2.5 cm (12 x 36 m). Every annotated person counts.
- Tracking (IDF1, MOTA, MOTP): py-motmetrics, a match is under 1 m. MOTP is 100 * (1 - mean distance in metres).
- Detection (MODA, MODP, precision, recall): Hungarian per frame, a match is under 0.5 m.
Cameras use the calibration files that come with the dataset, not eval/get_ground.py.

usage (from the repo root):
  wildtrack_official.py fetch                  test, validation and sampled training frames (about 3 GB)
  wildtrack_official.py run <split> <out.csv>  the unchanged production detector, look model and tracker
  wildtrack_official.py look <split> <out.pkl> [boxes]   only the part of run that needs the GPU; boxes = no look model
  wildtrack_official.py vary <run.pkl> <stem> <px> <n>   n reruns with the boxes shaken by px pixels -> <stem>_<k>.csv
  wildtrack_official.py score <split> <csv>... needs motmetrics; mean and spread for three files or more
  wildtrack_official.py selftest               the scorer on perfect, shuffled and shifted answers; needs motmetrics
split = test | val | train, or first-last. csv rows: frame, id, x, y in metres.
"""
import json, pickle, shutil, struct, subprocess, sys, time, zlib
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np

DIR = Path("data/wildtrack/official")
CAMS = [f"C{i}" for i in range(1, 8)]
NAMES = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
SPLITS = {"train": range(0, 1600, 5), "val": range(1600, 1800, 5), "test": range(1800, 2000, 5)}
X0, Y0, W, H = -3.0, -9.0, 12.0, 36.0           # annotated area, metres


def split(name):
    if name in SPLITS: return SPLITS[name]
    a, b = map(int, name.split("-")); return range(a, b + 1, 5)


def people(f): return json.load(open(DIR / f"annotations/{f:08d}.json"))
def ground(p): return X0 + .025 * (p["positionID"] % 480), Y0 + .025 * (p["positionID"] // 480)
def truth(frames): return {f: {p["personID"]: ground(p) for p in people(f)} for f in frames}      # metres
def inside(x, y): return X0 <= x < X0 + W and Y0 <= y < Y0 + H


def projection(cam):
    """3x4 matrix, world metres -> pixels, from the dataset's own calibration (images are already undistorted)."""
    n = NAMES[int(cam[1]) - 1]
    fs = cv2.FileStorage(str(DIR / f"calibrations/intrinsic_zero/intr_{n}.xml"), cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat(); fs.release()
    e = ET.parse(DIR / f"calibrations/extrinsic/extr_{n}.xml").getroot()
    r, t = (np.array(e.find(k).text.split(), float) for k in ("rvec", "tvec"))
    return K @ np.c_[cv2.Rodrigues(r)[0], t / 100]          # centimetres in the file


def homography(cam): return np.linalg.inv(projection(cam)[:, [0, 1, 3]])     # pixel -> ground metres


def fetch():
    URL, SIZE = "https://huggingface.co/datasets/sein123/wildtrack/resolve/main/Wildtrack_dataset_full.zip", 6807496358
    def get(a, b):                              # same as eval/get_wildtrack.py
        d = b""
        for _ in range(40):
            d += subprocess.run(["curl", "-sfL", "--connect-timeout", "20", "--speed-limit", "1000", "--speed-time", "30",
                                 "-r", f"{a + len(d)}-{b}", URL], capture_output=True).stdout
            if len(d) == b - a + 1: return d
            time.sleep(2)
        raise RuntimeError(f"download failed at bytes {a}-{b}")
    b, files, i, prev, wrap = get(SIZE - 2_000_000, SIZE - 1), {}, 0, 0, 0
    while (i := b.find(b"PK\x01\x02", i)) >= 0:
        h = struct.unpack("<4s6H3I5H2I", b[i:i+46])
        if h[16] < prev: wrap += 1 << 32
        prev = h[16]
        files[b[i+46:i+46+h[10]].decode("utf8", "replace")] = (h[16] + wrap, h[8], h[4]); i += 46
    def read(name):
        off, size, method = files["Wildtrack_dataset/" + name]
        d = get(off, off + size + 400); s = 30 + sum(struct.unpack("<2H", d[26:30]))
        return zlib.decompress(d[s:s+size], -15) if method == 8 else d[s:s+size]
    for k in ("annotations", "images", "calibrations/extrinsic", "calibrations/intrinsic_zero"):
        (DIR / k).mkdir(parents=True, exist_ok=True)
    def small(job):
        src, dst = job
        if not (DIR / dst).exists(): (DIR / dst).write_bytes(read(src))
    def image(job):
        c, f = job; p = DIR / f"images/{c}_{f:08d}.jpg"
        for old in (Path("data/wildtrack") / p.name, Path("data/wildtrack/heldout") / p.name):
            if not p.exists() and old.exists(): shutil.copy(old, p)          # eval/get_wildtrack.py already has it
        if not p.exists():
            im = cv2.imdecode(np.frombuffer(read(f"Image_subsets/{c}/{f:08d}.png"), np.uint8), 1)
            t = p.with_name("tmp_" + p.name); cv2.imwrite(str(t), im, [cv2.IMWRITE_JPEG_QUALITY, 95]); t.replace(p)
    early, later = range(0, 600, 5), range(600, 1600, 15)
    jobs = [(c, f) for f in (*SPLITS["test"], *SPLITS["val"], *later) for c in CAMS]
    jobs += [(c, f) for f in early for c in CAMS if c in ("C1", "C3", "C4", "C6") or f % 10 == 0]
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(small, [(f"calibrations/{d}/{p}_{n}.xml",) * 2 for d, p in (("extrinsic", "extr"), ("intrinsic_zero", "intr")) for n in NAMES]
                    + [(f"annotations_positions/{f:08d}.json", f"annotations/{f:08d}.json") for f in range(0, 2000, 5)]))
        list(ex.map(image, jobs))
    print("have", len(list((DIR / "images").glob("C?_*.jpg"))), "images")


def look(frames, looks=True):
    """Current detector and appearance model, unchanged: {frame: {camera: [detection]}}."""
    sys.path.insert(0, ".")
    from guardrails.vision import Detector, Embedder
    detect, embed, seen, t0 = Detector(), Embedder() if looks else None, {}, time.time()
    for f in frames:
        seen[f] = {}
        for c in CAMS:
            im = cv2.imread(str(DIR / f"images/{c}_{f:08d}.jpg")); h, w = im.shape[:2]; found = []
            for kind, conf, (x1, y1, x2, y2) in detect(im):
                x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
                if kind == "person" and y2 - y1 >= 64 and x2 - x1 >= 24: found.append({"kind": kind, "conf": conf, "box": (x1, y1, x2, y2)})
            crops = looks and [im[d["box"][1]:d["box"][3], d["box"][0]:d["box"][2]] for d in found]
            for d, e in zip(found, embed("person", crops) if looks else ()): d["emb"] = e
            seen[f][c] = found
    print(f"{(time.time() - t0) / len(seen):.2f} s per frame of 7 cameras"); return seen


def replay(seen, jitter=0, seed=0):
    """The engine's own path for calibrated cameras (Engine._detect, then Site.update), one step per annotated frame."""
    sys.path.insert(0, ".")
    from guardrails.engine import CALIBRATION
    from guardrails.site import Ground, Site
    site, rng, rows, h = Site(CALIBRATION), np.random.default_rng(seed), [], 1080
    spots = {c: Ground({"homography": homography(c).tolist()}, None) for c in CAMS}
    for k, f in enumerate(sorted(seen)):
        views = {}
        for c in CAMS:
            found = [dict(d) for d in seen[f][c]]
            if jitter:
                for d in found: d["box"] = tuple(float(v) for v in np.array(d["box"]) + rng.normal(0, jitter, 4))
            spots[c].learn([d["box"] for d in found if d["conf"] > 0.6], h)
            for d in found: d["ground"] = spots[c].locate(d["box"], h)
            views[c] = found
        site.update(k * 0.5, views)
        # shown to the operator from the third look on (engine.MIN_OBS), and only while somebody sees them
        rows += [(f, i, *t["x"][:2]) for i, t in site.tracks.items() if t["t"] == k * 0.5 and t["n"] >= 3 and inside(*t["x"][:2])]
    return rows


def run(frames, out):
    seen = look(frames); pickle.dump(seen, open(Path(out).with_suffix(".pkl"), "wb"))
    rows = replay(seen); print(len(rows), "positions"); np.savetxt(out, np.array(rows), "%.4f", delimiter=",")


def detection(gt, pred):
    """MODA, MODP, precision, recall and what went wrong, 0.5 m matches (CLEAR_MOD_HUN)."""
    from scipy.optimize import linear_sum_assignment
    n = c = p = 0; d = []
    for f, g in gt.items():
        g, q = np.array(list(g.values())).reshape(-1, 2), np.array([r[1:] for r in pred.get(f, [])]).reshape(-1, 2)
        D = np.linalg.norm(g[:, None] - q[None], axis=2); D[D > .5] = 1e6
        a, b = linear_sum_assignment(D); ok = D[a, b] < .5
        n += len(g); p += len(q); c += ok.sum(); d += D[a, b][ok].tolist()
    return dict(MODA=100 * (1 - (n - c + p - c) / n), MODP=100 * float(np.mean(1 - np.array(d) / .5)) if d else 0.0,
                precision=100 * c / max(p, 1), recall=100 * c / n, missed=int(n - c), extra=int(p - c), people=n)


def score(gt, pred):
    """pred: {frame: [(id, x, y)]}"""
    import motmetrics as mm
    acc = mm.MOTAccumulator()
    for f, g in gt.items():
        q = pred.get(f, [])
        C = np.sqrt(mm.distances.norm2squared_matrix(np.array(list(g.values())).reshape(-1, 2),
                                                     np.array([r[1:] for r in q]).reshape(-1, 2), max_d2=1))
        acc.update([int(i) for i in g], [int(r[0]) for r in q], C, frameid=f)
    s = mm.metrics.create().compute(acc, metrics=mm.metrics.motchallenge_metrics).iloc[0]
    return dict(IDF1=100 * s.idf1, MOTA=100 * s.mota, MOTP=100 * (1 - s.motp), switches=int(s.num_switches), fragments=int(s.num_fragmentations),
                mostly_tracked=int(s.mostly_tracked), of=int(s.num_unique_objects),
                missed_1m=int(s.num_misses), extra_1m=int(s.num_false_positives), **detection(gt, pred))


def load(path):
    out = {}
    for f, i, x, y in np.loadtxt(path, delimiter=",").reshape(-1, 4): out.setdefault(int(f), []).append((int(i), x, y))
    return out


def show(name, r): print(f"{name:28}", " ".join(f"{k} {v:.1f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()), flush=True)


def selftest():
    gt = truth(SPLITS["test"]); perfect = {f: [(i, *p) for i, p in g.items()] for f, g in gt.items()}
    r = score(gt, perfect); show("truth", r); assert min(r[k] for k in ("IDF1", "MOTA", "MOTP", "MODA", "MODP", "precision", "recall")) > 99.999
    rng = np.random.default_rng(0)
    mixed = {f: [(i, *p[1:]) for i, p in zip(rng.permutation([p[0] for p in q]), q)] for f, q in perfect.items()}
    r = score(gt, mixed); show("ids shuffled every frame", r); assert r["MODA"] > 99.999 and r["IDF1"] < 40 and r["switches"] > 100
    show("moved 0.6 m", score(gt, {f: [(i, x + .6, y) for i, x, y in q] for f, q in perfect.items()}))
    show("moved 30 m", score(gt, {f: [(i, x + 30, y) for i, x, y in q] for f, q in perfect.items()}))
    for c in CAMS:                              # the dataset's boxes must land on the labelled spot (frames before the test split)
        Hc, e = homography(c), []
        for f in range(0, 1800, 25):
            for p in people(f):
                v = p["views"][int(c[1]) - 1]
                if v["xmin"] > 0 and v["ymax"] < 1075 and v["xmax"] < 1915:
                    q = Hc @ ((v["xmin"] + v["xmax"]) / 2, v["ymax"], 1); e.append(np.hypot(*(q[:2] / q[2] - ground(p))))
        print(c, len(e), "boxes, foot to label in metres, median / 90%:", np.percentile(e, [50, 90]).round(2))


if __name__ == "__main__":
    m, a = sys.argv[1], sys.argv[2:]
    if m == "fetch": fetch()
    elif m == "run": run(split(a[0]), a[1])
    elif m == "score":
        got = [score(truth(split(a[0])), load(p)) for p in a[1:]]
        for p, r in zip(a[1:], got): show(Path(p).stem, r)
        if len(got) > 2:
            for k in ("IDF1", "MOTA", "MOTP", "MODA", "switches"):
                v = [r[k] for r in got]; print(f"{k}: mean {np.mean(v):.1f}, sd {np.std(v, ddof=1):.1f}, range {min(v):.1f} to {max(v):.1f}, {len(v)} runs")
    elif m == "look": pickle.dump(look(split(a[0]), "boxes" not in a), open(a[1], "wb"))
    elif m == "vary":
        seen = pickle.load(open(a[0], "rb"))
        for k in range(int(a[3])): np.savetxt(f"{a[1]}_{k}.csv", np.array(replay(seen, float(a[2]), k + 1)), "%.4f", delimiter=",")
    elif m == "selftest": selftest()
