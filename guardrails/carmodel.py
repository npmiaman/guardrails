"""Likely brand and model of a car, e.g. "Maruti Suzuki Swift", as a hint for the operator.

A small classifier on frozen SigLIP image vectors, trained on Indian road scenes (eval/carmodel_eval.py). It says nothing
when unsure. Many cars share a model, so this never identifies a vehicle and must never start or steer following one.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).parent.parent / "weights"
MIN_WIDTH = 80        # px; narrower views were too often wrong to answer from, so they do not vote either
FULL_WIDTH = 200      # px; views this wide or wider count in full
KEEP = 40             # widest views kept per track
GROUPS = 1, 4, 16      # cars looked at together: a graphics card is slow the first time it sees each group size
BANDS = (80, 150)     # px; each width band has its own thresholds, fitted in eval/carmodel_eval.py


@dataclass
class CarLook:
    """One view of a car: how likely each class is, and how wide the car was in pixels."""
    probs: np.ndarray
    width: float


@dataclass
class CarGuess:
    brand: str
    model: str | None      # None when only the brand is sure enough
    conf: float            # of the model if named, else of the brand
    views: int

    def __str__(self):
        return f"{self.brand} {self.model or ''}".strip() + "?"        # the question mark tells the operator it is a hint


class CarVote:
    """Merge the views of one tracked car, wider views counting more. Returns None rather than a guess.

    Like PlateVote, but the views are averaged, so a track is never surer than its views. PlateVote's sqrt(sum of weights)
    made brands wrong up to 1 time in 10 on validation tracks: views of one car repeat the same mistake.
    """

    def __init__(self, classes, cuts):
        self.brands = np.array([c.split("|")[0] for c in classes])
        self.models = np.array([c.split("|")[1] for c in classes])
        self.cuts, self.looks = np.asarray(cuts), []      # confidence needed to answer: a row per width band, (brand, model)

    def add(self, look: CarLook | None) -> None:
        if look is not None and look.width >= MIN_WIDTH and np.isfinite(look.probs).all():
            self.looks = sorted(self.looks + [look], key=lambda k: -k.width)[:KEEP]

    def result(self) -> CarGuess | None:
        if not self.looks:
            return None
        w = np.array([min(k.width / FULL_WIDTH, 1.) for k in self.looks]); w /= w.sum()
        lp = w @ np.log(np.clip([k.probs for k in self.looks], 1e-9, 1))
        p = np.exp(lp - lp.max()); p /= p.sum()
        # "?" is a car nobody could name and "other" a model too rare to learn: they take probability but are never said
        brand = {b: p[self.brands == b].sum() for b in set(self.brands) - {"?"}}
        b = max(brand, key=brand.get)
        i = int(np.where((self.brands == "?") | (self.models == "other"), 0, p).argmax())
        sure_brand, sure_model = self.cuts[np.digitize(max(k.width for k in self.looks), BANDS)]
        if p[i] >= sure_model:
            return CarGuess(str(self.brands[i]), str(self.models[i]), float(p[i]), len(self.looks))
        return CarGuess(b, None, float(brand[b]), len(self.looks)) if brand[b] >= sure_brand else None


class CarModel:
    """Needs a GPU. On a CPU it took 0.45 s per car, and torch crashed the whole process at random on the test PC (cause unknown)."""

    def __init__(self):
        import torch
        self.torch, self.device = torch, "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None
        if self.device is None:
            raise RuntimeError("Car brand and model hints need a GPU: remove car_models from the site config")
        from transformers import SiglipVisionModel
        self.dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.net = SiglipVisionModel.from_pretrained(WEIGHTS / "siglip_base", dtype=self.dtype, use_safetensors=True).to(self.device).eval()
        head = np.load(WEIGHTS / "carmodel.npz", allow_pickle=False)
        self.W, self.b, self.classes, self.cuts = head["W"], head["b"], [str(c) for c in head["classes"]], head["cuts"]
        for n in GROUPS:
            self.look([np.zeros((MIN_WIDTH, MIN_WIDTH, 3), np.uint8)] * n)

    def vote(self) -> CarVote:
        return CarVote(self.classes, self.cuts)

    def look(self, crops_bgr) -> list[CarLook | None]:
        """One CarLook per crop, None for cars too small to judge."""
        out, use = [None] * len(crops_bgr), [i for i, c in enumerate(crops_bgr) if min(c.shape[:2]) >= 16 and c.shape[1] >= MIN_WIDTH]
        if not use:
            return out
        if len(use) > GROUPS[-1]:
            return self.look(crops_bgr[:use[GROUPS[-1]]]) + self.look(crops_bgr[use[GROUPS[-1]]:])
        x = np.stack([cv2.resize(crops_bgr[i], (224, 224), interpolation=cv2.INTER_CUBIC)[:, :, ::-1] for i in use])
        x = np.resize(x, (next(g for g in GROUPS if g >= len(use)), *x.shape[1:]))        # filled up with repeats, left out by zip below
        with self.torch.inference_mode():
            x = self.torch.from_numpy(x).to(self.device).permute(0, 3, 1, 2).to(self.dtype) / 127.5 - 1
            r = self.net(pixel_values=x)
            v = self.torch.cat([r.pooler_output, r.last_hidden_state.mean(1)], 1).float().cpu().numpy()
        z = v @ self.W.T + self.b; p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        for i, q in zip(use, p): out[i] = CarLook(q, crops_bgr[i].shape[1])
        return out
