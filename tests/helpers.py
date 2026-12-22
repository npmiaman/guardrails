"""A real engine on tiny generated videos, with stand-in models: no weights, no GPU, no AI libraries."""
import json

import cv2
import numpy as np

from guardrails.engine import Engine

LOOK = np.eye(4)


def engine(folder, cameras=("A",), look=lambda kind, crops: [LOOK[0] for _ in crops], see=(), **config):
    """`see`: what the detector finds in every frame, [(kind, confidence, box)]. Cameras are about 98 m apart."""
    cams = []
    for i, c in enumerate(cameras):
        c = dict(c) if isinstance(c, dict) else {"id": c}
        c = {"lat": 28.6, "lon": 77.2 + i * 0.001, "source": f"{i}.avi", **c}
        cams.append(c)
        video = cv2.VideoWriter(str(folder / f"{i}.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 240))
        for _ in range(3):
            video.write(np.zeros((240, 320, 3), np.uint8))
        video.release()
    (folder / "cameras.json").write_text(json.dumps({"cameras": cams, **config}), encoding="utf-8")
    e = Engine(folder / "cameras.json")
    for cam in e.cameras.values():
        cam.read = lambda t: np.zeros((720, 1280, 3), np.uint8)
    e.detector, e.embed = lambda frame, **options: list(see), look
    return e


def run(e, steps, dt=0.5):
    for _ in range(steps):
        e.step()
        e.t += dt


def audit(e):
    return [json.loads(line) for line in e.audit.read_text(encoding="utf-8").splitlines()] if e.audit.exists() else []
