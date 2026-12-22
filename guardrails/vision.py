"""Detection and re-identification embeddings.

No face recognition: people are matched on overall look (OSNet-AIN), vehicles on body and paint
(SigLIP2 vehicle re-ID). Both give unit vectors compared by dot product.
"""
import os
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).parent.parent / "weights"
KINDS = {0: "person", 1: "vehicle", 2: "vehicle", 3: "vehicle", 5: "vehicle", 7: "vehicle"}
# What the Indian traffic model tells apart, in its own order (UVH-26, IISc Bengaluru)
TYPES = ("Hatchback", "Sedan", "SUV", "MUV", "Bus", "Truck", "Three-wheeler", "Two-wheeler", "LCV", "Mini-bus",
         "Tempo-traveller", "Bicycle", "Van", "Others")
TRAFFIC_SIZE = 640      # px on the long side, as that model was trained
# People come from a detector trained on crowds (CrowdHuman, MOT17, MOT20), when its file is there: it finds 70.5% of the people
# in the WILDTRACK tuning pictures where yolo11s finds 57.6%, at the same rate of mistakes. Its scores run higher, so 0.1 is taken
# off them (0.5 from it is as sure as 0.4 from yolo11s). It draws people whole, hidden legs included, and its boxes end lower
# than yolo11s's by about 1.5% of their height; 3% is taken off, which placed people best on the tuning clip. It knows only people: vehicles still come from yolo11s.
CROWD = "crowd_yolo26s_safe.pt"
CROWD_SIZE, CROWD_FROM, CROWD_SHIFT, CROWD_OVERLAP, CROWD_FEET = 960, 0.3, 0.1, 0.55, 0.03
GROUPS = 8, 32, 64      # people looked at together. A graphics card needs seconds for a group size it has not seen before, so use few
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def group(n, where):
    """How many people to look at together when there are n. Only a processor takes any number without a delay."""
    return n if where == "cpu" else next(g for g in GROUPS if g >= n)


class Detector:
    def __init__(self, weights="yolo11s.pt"):
        self.weights, self.model = weights, None
        self.traffic = None     # loaded by the first camera with "vehicle_types"
        self.crowd = None       # people, see CROWD

    def load(self):
        if self.model is None:
            from ultralytics import YOLO
            self.model = self._ready(YOLO(WEIGHTS / self.weights).model)
            if (WEIGHTS / CROWD).exists():
                import torch
                from ultralytics.nn.tasks import DetectionModel
                net = DetectionModel("yolo26s.yaml", nc=1, verbose=False)
                net.load_state_dict({k: v.float() for k, v in torch.load(WEIGHTS / CROWD, weights_only=True).items()})
                net.end2end = False         # as it was tested: every box, then the usual overlap check
                self.crowd = self._ready(net)

    @staticmethod
    def _ready(net):
        net = net.fuse().eval().to(device())
        if device() == "cuda":
            net.half()       # same finds, less time
            last = net.model[-1].float()     # but not where boxes are made: half precision is 1 pixel off beyond 1024
            last.register_forward_pre_hook(lambda _, x: ([f.float() for f in x[0]],))
        return net

    def __call__(self, frame, size=1600):
        return self.batch([frame], size)[0]

    def batch(self, frames, size=1600):
        """[(kind, confidence, box)] for each frame. Several cameras together take far less time than one after another.
        size: pixels on the long side. Smaller is faster and misses people far away."""
        self.load()
        if self.crowd is None:
            return [[(KINDS[int(c)], p, box) for box, p, c in found] for found in self._run(self.model, frames, size, 0.15, 0.7, list(KINDS))]
        out = []
        for f, things, people in zip(frames, self._run(self.model, frames, size, 0.15, 0.7, [k for k in KINDS if KINDS[k] != "person"]),
                                     self._run(self.crowd, frames, CROWD_SIZE, CROWD_FROM, CROWD_OVERLAP, [0])):
            cut = f.shape[0] - 3        # a box that runs off the bottom of the picture keeps its end: the feet are not in it
            out.append([("person", p - CROWD_SHIFT, [x1, y1, x2, y2 if y2 >= cut else round(y2 - CROWD_FEET * (y2 - y1))])
                        for (x1, y1, x2, y2), p, _ in people] +
                       [(KINDS[int(c)], p, box) for box, p, c in things])
        return out

    @staticmethod
    def _run(model, frames, size, conf, overlap, classes):
        """[(box, confidence, class)] for each frame."""
        import torch
        from ultralytics.utils.nms import non_max_suppression
        out = [None] * len(frames)
        groups = defaultdict(list)
        for i, f in enumerate(frames):
            groups[f.shape[:2]].append(i)
        for shape, same in ((s, g[k:k + 8]) for s, g in groups.items() for k in range(0, len(g), 8)):      # more may not fit on the card
            r = size / max(shape)
            h, w = round(shape[0] * r), round(shape[1] * r)
            down, right = -h % 32, -w % 32              # the model needs multiples of 32: pad evenly with grey
            top, left = round(down / 2 - 0.1), round(right / 2 - 0.1)
            x = np.full((len(same), h + down, w + right, 3), 114, np.uint8)
            for n, i in enumerate(same):
                x[n, top:top + h, left:left + w] = cv2.resize(frames[i], (w, h))
            p = next(model.parameters())
            with torch.inference_mode():
                x = torch.from_numpy(x).to(p.device).flip(3).permute(0, 3, 1, 2).to(p.dtype) / 255      # BGR -> RGB
                found = non_max_suppression(model(x)[0], conf_thres=conf, iou_thres=overlap, classes=classes, max_det=300)
            for i, b in zip(same, found):
                b = b.float().cpu().numpy()
                boxes = np.clip((b[:, :4] - (left, top, left, top)) / r, 0, (shape[1], shape[0]) * 2).astype(int).tolist()
                out[i] = [(box, float(p), int(c)) for box, p, c in zip(boxes, b[:, 4], b[:, 5])]
        return out

    def vehicles(self, frames, size=TRAFFIC_SIZE):
        """Vehicles with their Indian type, [("vehicle", confidence, box, type)] for each frame, from a second model."""
        if self.traffic is None:
            import torch
            from ultralytics import YOLO
            from ultralytics.nn.tasks import DetectionModel
            state = torch.load(WEIGHTS / "uvh26_yolo11s_safe.pt", weights_only=True)
            model = YOLO("yolo11s.yaml", verbose=False)
            model.model = DetectionModel("yolo11s.yaml", nc=len(TYPES), verbose=False)
            model.model.load_state_dict(state)
            self.traffic = model
        # agnostic: one box for a vehicle that looks like two types, not one box for each
        return [[("vehicle", p, box, TYPES[c]) for c, p, box in found]
                for found in self._find(self.traffic, frames, size, agnostic_nms=True, iou=0.5)]

    @staticmethod
    def _find(model, frames, size, **options):
        where = device()
        seen = model.predict(frames, conf=0.15, imgsz=size, device=where, quantize=16 if where == "cuda" else None, verbose=False, **options)
        return [[(int(c), float(p), [int(v) for v in xy]) for c, p, xy in zip(b.cls.cpu(), b.conf.cpu(), b.xyxy.cpu())]
                for b in (s.boxes for s in seen)]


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
            if device() == "cuda":
                for n in GROUPS:
                    self.people([np.zeros((256, 128, 3), np.uint8)] * n)

    def __call__(self, kind, crops):
        if not crops:
            return []
        return self.people(crops) if kind == "person" else self.vehicles(crops)

    def people(self, crops):
        import torch
        self.load()
        gpu, out = next(self.person.parameters()).device, []
        x = np.stack([cv2.resize(c, (128, 256)) for c in crops])
        mean, std = (torch.tensor(v, device=gpu).view(1, 3, 1, 1) for v in (MEAN, STD))
        with torch.inference_mode(), torch.autocast(gpu.type, enabled=gpu.type == "cuda"):
            for i in range(0, len(x), GROUPS[-1]):
                n = len(x[i:i + GROUPS[-1]])
                full = np.resize(x[i:i + n], (group(n, gpu.type), *x.shape[1:]))     # filled up with repeats
                part = torch.from_numpy(full).to(gpu).flip(3).permute(0, 3, 1, 2).float() / 255      # BGR -> RGB
                out.append(torch.nn.functional.normalize(self.person((part - mean) / std)[:n].float(), dim=1))
        return list(torch.cat(out).cpu().numpy())

    def vehicles(self, crops, patch=16, limit=256):
        if self.vehicle is None:
            import onnxruntime
            few = onnxruntime.SessionOptions()
            few.intra_op_num_threads = max(os.cpu_count() // 4, 1)      # it runs beside the cameras, which need the rest
            self.vehicle = onnxruntime.InferenceSession(str(WEIGHTS / "vehicle_reid.onnx"), few)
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
