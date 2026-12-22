"""Detection and re-identification embeddings.

No face recognition: people are matched on overall look (OSNet-AIN), vehicles on body and paint
(SigLIP2 vehicle re-ID). Both give unit vectors compared by dot product.
"""
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).parent.parent / "weights"
KINDS = {0: "person", 1: "vehicle", 2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle"}
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)



def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class Detector:
    def __init__(self, weights="yolo11s.pt"):
        self.weights, self.model = weights, None

    def load(self):
        if self.model is None:
            from ultralytics import YOLO
            self.model = YOLO(WEIGHTS / self.weights)

    def __call__(self, frame, size=1600):
        """size: pixels on the long side. Smaller is faster and misses people far away."""
        self.load()
        b = self.model.predict(frame, classes=list(KINDS), conf=0.15, imgsz=size, device=device(), verbose=False)[0].boxes
        return [(KINDS[int(c)], float(p), [int(v) for v in xy])
                for c, p, xy in zip(b.cls.cpu(), b.conf.cpu(), b.xyxy.cpu())]


class Embedder:
    def __init__(self):
        self.person = None
        self.vehicle = None  # 378 MB, loaded on first vehicle

    def load(self):
        if self.person is None:
            import torch
            from .osnet_ain import osnet_ain_x1_0
            person = osnet_ain_x1_0(num_classes=1, pretrained=False)
            person.load_state_dict(torch.load(WEIGHTS / "osnet_ain_msmt17_safe.pt", weights_only=True), strict=False)
            self.person = person.eval().to(device())

    def __call__(self, kind, crops):
        if not crops:
            return []
        return self.people(crops) if kind == "person" else self.vehicles(crops)

    def people(self, crops):
        import torch
        self.load()
        x = np.stack([(cv2.cvtColor(cv2.resize(c, (128, 256)), cv2.COLOR_BGR2RGB) / 255. - MEAN) / STD for c in crops])
        x = torch.from_numpy(x.astype(np.float32)).permute(0, 3, 1, 2).to(device())
        with torch.no_grad():
            return list(torch.nn.functional.normalize(self.person(x), dim=1).cpu().numpy())

    def vehicles(self, crops, patch=16, limit=256):
        if self.vehicle is None:
            import onnxruntime
            self.vehicle = onnxruntime.InferenceSession(str(WEIGHTS / "vehicle_reid.onnx"))
        px = np.zeros((len(crops), limit, patch * patch * 3), np.float32)
        mask, shapes = np.zeros((len(crops), limit), np.int64), np.zeros((len(crops), 2), np.int64)
        for i, c in enumerate(crops):
            h, w = c.shape[:2]
            s = (limit * patch * patch / (h * w)) ** 0.5
            rows, cols = max(int(h * s / patch), 1), max(int(w * s / patch), 1)
            im = cv2.cvtColor(cv2.resize(c, (cols * patch, rows * patch)), cv2.COLOR_BGR2RGB) / 127.5 - 1
            p = im.reshape(rows, patch, cols, patch, 3).transpose(0, 2, 1, 3, 4).reshape(rows * cols, -1)
            px[i, :len(p)], mask[i, :len(p)], shapes[i] = p, 1, (rows, cols)
        return list(self.vehicle.run(None, {"pixel_values": px, "pixel_attention_mask": mask, "spatial_shapes": shapes})[0])
