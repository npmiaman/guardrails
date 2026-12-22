"""Score vehicle detectors on UVH-26 validation images (eval/get_uvh26.py): mAP50 and mAP50-95 for each vehicle type.

usage: uvh26_val.py <weights> <image size> <results.json> [GPU lock folder]
Weights whose classes are COCO's are also scored on the types that both name, joined into car, two-wheeler, bus, truck, bicycle.
"""
import json, os, sys, time
from pathlib import Path
import numpy as np, torch
from ultralytics import YOLO
from ultralytics.utils import LOGGER

LOGGER.setLevel(40)
THR = np.arange(.5, 1, .05)
JOIN = {"Hatchback": "Car", "Sedan": "Car", "SUV": "Car", "MUV": "Car", "Van": "Car", "Truck": "Truck", "LCV": "Truck", "Bus": "Bus", "Mini-bus": "Bus",
        "Tempo-traveller": "Bus", "Two-wheeler": "Two-wheeler", "Bicycle": "Bicycle", "Three-wheeler": "Three-wheeler", "Others": "Others",
        "car": "Car", "truck": "Truck", "bus": "Bus", "motorcycle": "Two-wheeler", "bicycle": "Bicycle"}


def iou(a, b):
    wh = np.clip(np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2]), 0, None); inter = wh.prod(2)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def ap(pred, true):
    """pred {image: rows of x1 y1 x2 y2 confidence}, true {image: boxes} -> average precision at each IoU in THR (COCO's rule)."""
    n, rows = sum(len(b) for b in true.values()), []
    for i, p in pred.items():
        p = p[np.argsort(-p[:, 4])]; b = true.get(i, np.zeros((0, 4))); o, hit = iou(p[:, :4], b), np.zeros((len(p), len(THR)), bool)
        for k, thr in enumerate(THR):
            free = np.ones(len(b), bool)
            for r in range(len(p) if len(b) else 0):
                j = np.argmax(np.where(free, o[r], -1))
                if free[j] and o[r, j] >= thr: free[j], hit[r, k] = False, True
        rows.append(np.c_[p[:, 4], hit])
    if not n or not rows: return np.zeros(len(THR)) if n else np.full(len(THR), np.nan)
    r = np.concatenate(rows); r = r[np.argsort(-r[:, 0], kind="stable")][:, 1:]; tp = r.cumsum(0); rec, pre = tp / n, tp / np.arange(1, len(r) + 1)[:, None]
    pre = np.maximum.accumulate(pre[::-1])[::-1]; out = []
    for k in range(len(THR)):
        at = np.searchsorted(rec[:, k], np.linspace(0, 1, 101)); out.append(np.where(at < len(r), pre[np.minimum(at, len(r) - 1), k], 0).mean())
    return np.array(out)


def table(pred, true, names):
    """pred, true: {image: rows}, whose last column is the type's name number."""
    res = {}
    for k, name in enumerate(names):
        a = ap({i: p[p[:, 5] == k][:, :5] for i, p in pred.items() if (p[:, 5] == k).any()}, {i: b[b[:, 4] == k][:, :4] for i, b in true.items()})
        res[name] = {"boxes": int(sum((b[:, 4] == k).sum() for b in true.values())), "mAP50": round(float(a[0]), 4), "mAP50-95": round(float(a.mean()), 4)}
    full = [v for v in res.values() if v["boxes"]]
    res["all"] = {"boxes": sum(v["boxes"] for v in full), **{m: round(float(np.mean([v[m] for v in full])), 4) for m in ("mAP50", "mAP50-95")}}
    return res


def truth():
    d = json.load(open("data/uvh26/val.json")); cat = {c["id"]: c["name"] for c in d["categories"]}; names = list(cat.values())
    t = {i["id"]: [] for i in d["images"]}
    for a in d["annotations"]: x, y, w, h = a["bbox"]; t[a["image_id"]].append([x, y, x + w, y + h, names.index(cat[a["category_id"]])])
    return {k: np.array(v, float).reshape(-1, 5) for k, v in t.items()}, names, {i["id"]: "data/uvh26/val/" + i["file_name"] for i in d["images"]}


def predict(model, files, size, lock=None, **options):
    """Boxes of every image; the card is handed over every 100 images."""
    out, ms, items = {}, [], list(files.items())
    for k in range(0, len(items), 100):
        while lock:
            try: os.mkdir(lock); break
            except FileExistsError: time.sleep(.5)
        try:
            for i, f in items[k:k + 100]:
                r = model.predict(f, conf=.001, imgsz=size, device="cuda" if torch.cuda.is_available() else "cpu", quantize=16, verbose=False, **options)[0]; b = r.boxes
                out[i] = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()]; ms.append(sum(r.speed.values()))
            model.predictor = None if lock else model.predictor
        finally:
            torch.cuda.empty_cache()
            if lock: os.rmdir(lock); time.sleep(6)
    return out, float(np.median(ms))


if __name__ == "__main__":
    b = {0: np.array([[0, 0, 10, 10], [50, 50, 80, 80]], float)}                                # self-check: right, and half right
    assert np.allclose(ap({0: np.c_[b[0], [.9, .8]]}, b), 1) and abs(ap({0: np.c_[b[0], [.9, .8]][:1]}, b)[0] - 51 / 101) < 1e-9
    weights, size, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]); lock = sys.argv[4] if len(sys.argv) > 4 else None
    true, names, files = truth(); model = YOLO(weights); known = list(model.names.values()); coco = "motorcycle" in known
    pred, ms = predict(model, files, size, lock, **({"classes": [1, 2, 3, 5, 7]} if coco else {}))
    res = {"weights": weights, "size": size, "ms": ms, "peak MB": torch.cuda.max_memory_allocated() // 2 ** 20}
    low = [n.lower() for n in names]
    if not coco:                                                                                # our own models may add "person", which is not scored here
        same = {k: low.index(n.lower()) for k, n in enumerate(known) if n.lower() in low}
        own = {i: np.array([[*r[:5], same[int(r[5])]] for r in p if int(r[5]) in same]).reshape(-1, 6) for i, p in pred.items()}
        res["types"] = table(own, true, names)
    wide = ["Car", "Two-wheeler", "Bus", "Truck", "Bicycle"]; w = lambda n: wide.index(JOIN[n]) if JOIN.get(n) in wide else -1
    title = {n.lower(): n for n in names}
    join = {k: w(n if coco else title.get(n.lower(), "")) for k, n in enumerate(known)}
    res["joined"] = table({i: np.array([[*r[:5], join[int(r[5])]] for r in p]).reshape(-1, 6) for i, p in pred.items()},
                          {i: np.array([[*r[:4], w(names[int(r[4])])] for r in b]).reshape(-1, 5) for i, b in true.items()}, wide)
    out.write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
