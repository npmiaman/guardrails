"""Vehicle tracking on real fixed-camera traffic video with track labels: IDF1, MOTA and ID switches (eval/get_traffic.py).

Runs the uncalibrated camera tracker, as the engine does, on saved detections. usage:
  traffic_tracking.py detect <detections.pkl>            needs the videos and the models
  traffic_tracking.py <detections.pkl> <tune|heldout|mixed> [coco|uvh]     coco = an ordinary camera, uvh = one with vehicle_types
"""
import csv, glob, os, pickle, sys
from collections import defaultdict
sys.path[:0] = [os.path.dirname(__file__), os.path.dirname(os.path.dirname(__file__))]
import cv2, numpy as np
from guardrails.engine import CALIBRATION
from guardrails.tracker import Tracker
from motmetrics_small import counts, summary


PX = {"coco": 64, "uvh": 32}      # smallest height the engine keeps


def truth(name):
    out = defaultdict(lambda: ([], []))
    if name == "vn":
        for r in csv.reader(open("data/traffic/vn/VNTraffic_GroundTruth.txt")):
            f, i, x, y, w, h = map(float, r[:6]); out[int(f)][0].append(int(i)); out[int(f)][1].append([x, y, x + w, y + h])
    else:
        for r in csv.DictReader(open(f"data/traffic/detrac/{name}/annotations.csv")):
            f = int(os.path.basename(r["filename"])[3:8])
            out[f][0].append(int(float(r["target_id"]))); out[f][1].append([float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")])
    return out


def pictures(name):
    if name == "vn":
        video = cv2.VideoCapture("data/traffic/vn/VNTraffic_Original-video.mp4")
        for i in range(500):
            ok, frame = video.read()
            if ok and i % 6 == 0: yield i, frame
    else:
        for f in sorted(glob.glob(f"data/traffic/detrac/{name}/*.jpg")): yield int(os.path.basename(f)[3:8]), cv2.imread(f)


def detect(out):
    from guardrails.vision import TYPES, Detector
    d, res = Detector(), {}
    for split, name in [*(l.split() for l in open("data/traffic/detrac/split.txt")), ("mixed", "vn")]:
        rows = lambda found, number: np.array([[*b[2], b[1], number(b)] for b in found], float).reshape(-1, 6)
        res[name] = {"split": split, "frames": [{"i": i, "coco": rows(d(f), lambda b: 0 if b[0] == "person" else 2), "uvh": rows(d.vehicles([f])[0], lambda b: TYPES.index(b[3]))}
                                                for i, f in pictures(name)]}
        print(name, len(res[name]["frames"]), flush=True)
    pickle.dump(res, open(out, "wb"))


def run(name, frames, model, keep=None, make=lambda: Tracker(CALIBRATION)):
    t0, fps, gt, tr, out = frames[0]["i"], 30 if name == "vn" else 25, truth(name), make(), []
    keep = keep or (lambda b: b[3] - b[1] >= PX[model] and b[2] - b[0] >= PX[model] * 3 // 8)
    for f in frames:
        d = f[model]; d = d[(d[:, 4] >= .15) & (d[:, 5] != 0 if model == "coco" else True)]
        ds = [{"kind": "vehicle", "conf": r[4], "box": [int(v) for v in r[:4]], "emb": None, "ground": None} for r in d]
        ds = [x for x in ds if keep(x["box"])]
        ids = tr.update((f["i"] - t0) / fps, ds); got = [(i, x["box"]) for i, x in zip(ids, ds) if i is not None]
        out.append((*gt[f["i"]], [i for i, _ in got], [b for _, b in got]))
    return counts(out)


if __name__ == "__main__":
    if sys.argv[1] == "detect": sys.exit(detect(sys.argv[2]))
    dets, split = pickle.load(open(sys.argv[1], "rb")), sys.argv[2]
    for model in sys.argv[3:] or ("coco", "uvh"):
        each = {n: run(n, r["frames"], model) for n, r in dets.items() if r["split"] == split}
        for n, c in [*each.items(), ("ALL " + split, None)]:
            s = summary([c] if c else list(each.values())); print(f"{model:5}{n:28}" + "  ".join(f"{k} {v:.1%}" if isinstance(v, float) else f"{k} {v}" for k, v in s.items()))
