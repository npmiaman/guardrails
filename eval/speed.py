"""How many camera pictures a second the detector gets through on this machine, and what a faster setting costs.

Uses the WILDTRACK tuning clip (4 cameras, dense crowd). "Found" is the share of labelled people it finds (IoU 0.5), at
confidence 0.4, which is what it takes to start a new track. Nothing else should be using the graphics card.
usage: speed.py [image size ...]     default: 1600 1280 960 800 640
"""
import json, sys, time
import cv2, numpy as np
sys.path.insert(0, ".")
import torch
from ultralytics import YOLO
from guardrails.vision import KINDS, WEIGHTS, device

FRAMES, dev = 48, device()
labels, frames, truth = json.load(open("data/wildtrack/labels.json")), [], []
caps = {c: cv2.VideoCapture(f"demo/{c}.mp4") for c in ("C1", "C3", "C4", "C6")}
for i in range(FRAMES // 4 * 5):
    for c, cap in caps.items():
        ok, f = cap.read()
        if ok and i % 5 == 0: frames.append(f); truth.append(list(labels[i].get(c, {}).values()))


def found(boxes, people):
    if not len(people) or not len(boxes): return 0
    a, b = np.asarray(people, float)[:, None], np.asarray(boxes, float)[None]
    w = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]); i = np.clip(w, 0, None).prod(-1)
    return int((i / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - i) >= .5).any(1).sum())


print(f"{torch.cuda.get_device_name() if dev == 'cuda' else dev}, {len(frames)} pictures, {sum(map(len, truth))} labelled people")
print("size half batch | pictures/s  ms each | people found")
for size in map(int, sys.argv[1:] or (1600, 1280, 960, 800, 640)):
    for half, batch in ((False, 1), (True, 1), (True, 4)):
        if half and dev == "cpu": continue
        model = YOLO(WEIGHTS / "yolo11s.pt")
        go = lambda x: model.predict(x, classes=list(KINDS), conf=.15, imgsz=size, device=dev, half=half, verbose=False)
        for _ in range(3): go(frames[:batch])
        hit, t = 0, time.perf_counter()
        for k in range(0, len(frames), batch):
            for r, people in zip(go(frames[k:k + batch]), truth[k:k + batch]):
                b = r.boxes; hit += found(b.xyxy[(b.cls == 0) & (b.conf >= .4)].cpu().numpy(), people)
        s = time.perf_counter() - t
        print(f"{size:4} {'yes' if half else 'no ':3}  {batch}     | {len(frames) / s:6.1f}     {1000 * s / len(frames):5.1f}   | {hit / sum(map(len, truth)):.1%}", flush=True)
        del model; dev == "cuda" and torch.cuda.empty_cache()
