"""How many camera pictures a second this machine gets through, and what a faster setting costs.

Uses the WILDTRACK tuning clip (4 cameras, dense crowd). "Found" is the share of labelled people it finds (IoU 0.5), at
confidence 0.4, which is what it takes to start a new track, among people big enough to be identified (64 pixels tall, 24
wide). "Whole system" is everything the engine does with a picture, for all cameras together (8 cameras are the four twice),
once with the whole crowd and once with only the 8 biggest people of each picture, as in an ordinary street. Nothing else should be using the graphics card.
usage: speed.py [image size ...]     default: 1600 1280 960 640
"""
import json, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, ".")
from guardrails.engine import Engine
from guardrails.vision import Detector, Embedder, device

labels, frames, truth = json.load(open("data/wildtrack/labels.json")), [], []
caps = {c: cv2.VideoCapture(f"demo/{c}.mp4") for c in ("C1", "C3", "C4", "C6")}
for i in range(0, 60, 5):
    for c, cap in caps.items():
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        frames.append(cap.read()[1])
        truth.append([b for b in labels[i].get(c, {}).values() if b[3] - b[1] >= 64 and b[2] - b[0] >= 24])


def found(boxes, people):
    if not len(people) or not len(boxes): return 0
    a, b = np.asarray(people, float)[:, None], np.asarray(boxes, float)[None]
    w = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2]); i = np.clip(w, 0, None).prod(-1)
    return int((i / ((a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - i) >= .5).any(1).sum())


class Fewer:
    def __init__(self, most): self.most = most

    def batch(self, frames, size=1600):
        return [sorted(r, key=lambda d: -d[2][3] + d[2][1])[:self.most] for r in detector.batch(frames, size)]


def system(size, cameras, people=None, steps=12):
    cfg = json.load(open("demo/cameras.json"))
    four = [{**c, "source": str(Path("demo", c["source"]).resolve()), "image_size": size} for c in cfg["cameras"]]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "cameras.json").write_text(json.dumps({"cameras": [{**four[i % 4], "id": f"{i}"} for i in range(cameras)]}))
        e = Engine(Path(d, "cameras.json"), step_s=.5, realtime=False)
        e.detector, e.embed, e.background = Fewer(people) if people else detector, embedder, ThreadPoolExecutor(1)       # as in Engine.run()
        for n in range(steps + 3):
            if n == 3: t = time.perf_counter()                  # the first steps are slower
            e.step(); e.t += .5
        s = time.perf_counter() - t
        e.background.shutdown(); e.readers.shutdown()
        for c in e.cameras.values(): c.cap.release()
        assert not e.faults, e.faults
    return cameras * steps / s


detector, embedder = Detector(), Embedder()
print(f"{device()}, {len(frames)} pictures, {sum(map(len, truth))} labelled people")
print("       pictures a second")
print("       detector alone     8 people, by cameras   whole crowd, by cameras   people")
print("size   1 by 1  4 at once      1     4     8           1     4     8      found")
for size in map(int, sys.argv[1:] or (1600, 1280, 960, 640)):
    speed = []
    for n in (1, 4):
        for _ in range(3): detector.batch(frames[:n], size)
        t = time.perf_counter()
        out = [r for k in range(0, len(frames), n) for r in detector.batch(frames[k:k + n], size)]
        speed.append(len(frames) / (time.perf_counter() - t))
    hit = sum(found([b for kind, p, b in r if kind == "person" and p >= .4], people) for r, people in zip(out, truth))
    print(f"{size:4}  {speed[0]:7.1f} {speed[1]:10.1f}", *(f"{system(size, n, 8):5.1f}" for n in (1, 4, 8)), "    ", *(f"{system(size, n):5.1f}" for n in (1, 4, 8)), f"{hit / sum(map(len, truth)):9.1%}", flush=True)
