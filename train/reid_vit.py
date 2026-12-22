"""Person look model for the best Market-1501 score: a small vision transformer (PASS, ViT-S/16, Apache-2.0).

Written from the paper and its published settings; none of its code runs here, and its weights are read as plain tensors.
The settings are fixed in advance. The test photos are only read by `embed`, for a model that is finished.
usage: reid_vit.py train <start.pth> <epochs> <save as> [GPU lock folder]     fine-tunes on the 751 training people
       reid_vit.py embed <weights> <height> <output folder> [GPU lock folder] vectors for eval/market_official.py
"""
import os, re, sys, time
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT, dev = Path("data/market/Market-1501-v15.09.15"), "cuda" if torch.cuda.is_available() else "cpu"


class Block(nn.Module):
    def __init__(self, dim, heads, drop):
        super().__init__()
        self.heads, self.drop = heads, drop
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.ModuleDict({"qkv": nn.Linear(dim, 3 * dim), "proj": nn.Linear(dim, dim)})
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(dim, 4 * dim), "fc2": nn.Linear(4 * dim, dim)})

    def skip(self, x):          # leave the block out for some photos, so the model cannot lean on any one block
        if not self.training or not self.drop: return x
        return x * (torch.rand(len(x), 1, 1, device=x.device) >= self.drop) / (1 - self.drop)

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.attn["qkv"](self.norm1(x)).reshape(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.skip(self.attn["proj"](F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d)))
        return x + self.skip(self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x)))))


class Person(nn.Module):
    """Photo -> 768 numbers: one half describes the whole body, the other the average of three body parts."""
    def __init__(self, height=256, people=0, dim=384, depth=12, heads=6, drop=0.1):
        super().__init__()
        for name in ("cls_token", "part_token1", "part_token2", "part_token3", "cls_pos", "part1_pos", "part2_pos", "part3_pos"):
            setattr(self, name, nn.Parameter(torch.zeros(1, 1, dim)))
        self.pos_embed = nn.Parameter(torch.zeros(1, height // 16 * 8, dim))
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, dim, 16, 16)})
        self.blocks = nn.ModuleList(Block(dim, heads, d) for d in np.linspace(0, drop, depth).tolist())
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        if people:
            self.necks = nn.ModuleList(nn.BatchNorm1d(dim) for _ in range(4))
            for b in self.necks: b.bias.requires_grad_(False)
            self.classifier = nn.Linear(2 * dim, people, bias=False); nn.init.normal_(self.classifier.weight, std=.001)

    def load(self, file):
        s = torch.load(file, map_location="cpu", weights_only=True)
        s = {k.removeprefix("base."): v for k, v in s.items()}
        p, rows = s["pos_embed"], self.pos_embed.shape[1] // 8
        if p.shape != self.pos_embed.shape:         # a taller photo has more rows of patches
            s["pos_embed"] = F.interpolate(p.reshape(1, -1, 8, p.shape[2]).permute(0, 3, 1, 2), (rows, 8), mode="bilinear").flatten(2).transpose(1, 2)
        want = {k for k in self.state_dict() if not k.startswith(("necks", "classifier"))}
        self.load_state_dict({k: s[k] for k in want}, strict=False)     # KeyError if anything is missing
        return self

    def forward(self, x):
        x, n = self.patch_embed["proj"](x).flatten(2).transpose(1, 2), len(x)
        first = torch.cat([self.cls_token + self.cls_pos, self.part_token1 + self.part1_pos, self.part_token2 + self.part2_pos,
                           self.part_token3 + self.part3_pos], 1).expand(n, -1, -1)
        x = torch.cat([first, x + self.pos_embed], 1)
        for i, b in enumerate(self.blocks):         # work half of them out again on the way back: slower, but fits a 4 GB card
            x = checkpoint(b, x, use_reentrant=False) if self.training and i % 2 else b(x)
        t = self.norm(x)[:, :4]
        look = torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)
        if not self.training: return look
        a, *parts = [b(t[:, i]) for i, b in enumerate(self.necks)]
        return self.classifier(torch.cat([a, sum(parts) / 3], 1)), look


class turn:
    """One job at a time on the graphics card."""
    def __init__(self, lock): self.lock = lock

    def __enter__(self):
        while self.lock:
            try: return os.mkdir(self.lock)
            except FileExistsError: time.sleep(.1)

    def __exit__(self, *_):
        if dev == "cuda": torch.cuda.empty_cache()
        if self.lock: os.rmdir(self.lock)


def read(paths): return torch.from_numpy(np.stack([cv2.imread(str(p))[:, :, ::-1] for p in paths])).permute(0, 3, 1, 2)      # 128x64, RGB


def ready(photos, height): return (F.interpolate(photos.to(dev).float() / 255, (height, 128), mode="bicubic", align_corners=False).clamp(0, 1) - .5) / .5


def train(start, epochs, save, lock=None, height=256, P=16, K=4, lr=8e-4, warm=3):
    """Published: 120 epochs at 4e-4, 20 of them warming up. Here a sixth of that, so twice the learning rate."""
    torch.manual_seed(0); rng = np.random.default_rng(0)
    paths = sorted((ROOT / "bounding_box_train").glob("*.jpg"))
    pid, photos = np.array([int(p.name.split("_")[0]) for p in paths]), read(paths)
    people = np.unique(pid); of = {n: np.flatnonzero(pid == p) for n, p in enumerate(people)}
    net = Person(height, len(people)).load(start)
    bias = [p for n, p in net.named_parameters() if p.requires_grad and "bias" in n]
    rest = [p for n, p in net.named_parameters() if p.requires_grad and "bias" not in n]
    steps, part, begin = len(paths) // (P * K), save + ".part", 0
    net.to(dev)
    opt = torch.optim.SGD([{"params": rest, "lr": lr}, {"params": bias, "lr": 2 * lr}], momentum=.9, weight_decay=1e-4)
    rate = lambda s: min(1, .01 + s / (warm * steps)) if s < warm * steps else .002 + .998 * (1 + np.cos(np.pi * (s / steps - warm) / (epochs - warm))) / 2
    plan, scaler = torch.optim.lr_scheduler.LambdaLR(opt, rate), torch.amp.GradScaler(dev)
    if os.path.exists(part):                        # carry on where a stopped run left off
        s = torch.load(part, map_location=dev, weights_only=True); begin = s["epoch"]
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); plan.load_state_dict(s["plan"]); scaler.load_state_dict(s["scaler"])
        torch.manual_seed(begin); rng = np.random.default_rng(begin)      # or it would see the first rounds' photos again
    for e in range(begin, epochs):
        with turn(lock):
            net.train(); t, total, right = time.time(), 0., 0
            for _ in range(steps):
                who = rng.choice(len(people), P, replace=False)
                idx = np.concatenate([rng.choice(of[p], K, replace=len(of[p]) < K) for p in who])
                y = torch.from_numpy(np.repeat(who, K)).to(dev)
                x = ready(photos[idx], height)
                x = torch.where(torch.rand(len(x), 1, 1, 1, device=dev) < .5, x.flip(3), x)
                pad, out = F.pad(x, (10,) * 4, value=-1), []
                for k, (dy, dx) in enumerate(rng.integers(0, 21, (len(x), 2))):
                    c = pad[k, :, dy:dy + height, dx:dx + 128].clone()
                    if rng.random() < .5:                           # hide a patch, as other people do in a crowd
                        a, r = rng.uniform(.02, .4) * height * 128, np.exp(rng.uniform(np.log(.3), np.log(3.3)))
                        h, w = min(int((a * r) ** .5), height - 1), min(int((a / r) ** .5), 127)
                        y0, x0 = rng.integers(0, height - h), rng.integers(0, 128 - w)
                        c[:, y0:y0 + h, x0:x0 + w] = torch.randn(3, h, w, device=dev)
                    out.append(c)
                with torch.autocast(dev, enabled=dev == "cuda"): logits, v = net(torch.stack(out))
                d = torch.cdist(v.float(), v.float()); same = y[:, None] == y[None]
                far, near = (d * same).max(1)[0], d.masked_fill(same, 1e6).min(1)[0]
                loss = F.cross_entropy(logits.float(), y) + F.softplus(far - near).mean()
                opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); plan.step()
                total += loss.detach(); right += (logits.argmax(1) == y).float().mean().detach()
            print(f"epoch {e + 1}/{epochs} loss {total / steps:.3f} right {right / steps:.1%} {time.time() - t:.0f}s", flush=True)
            torch.save({"epoch": e + 1, "net": net.state_dict(), "opt": opt.state_dict(), "plan": plan.state_dict(), "scaler": scaler.state_dict()}, part + "x")
            os.replace(part + "x", part)
        if lock: time.sleep(3)
    torch.save({k: v.cpu() for k, v in net.state_dict().items() if not k.startswith(("necks", "classifier"))}, save); os.remove(part); print("saved", save)


@torch.inference_mode()
def embed(weights, height, to, lock=None):
    """Each photo and its mirror image, kept apart: f is the photo alone, m the average of both."""
    net, to = Person(int(height)).load(weights).eval(), Path(to); to.mkdir(parents=True, exist_ok=True)
    for split in ("query", "bounding_box_test"):
        paths = sorted((ROOT / split).glob("*.jpg")); photos, plain, both = read(paths), [], []
        with turn(lock):
            net.to(dev)
            for i in range(0, len(paths), 128):
                x = ready(photos[i:i + 128], int(height))
                with torch.autocast(dev, enabled=dev == "cuda"): a, b = net(x).float(), net(x.flip(3)).float()
                plain.append(F.normalize(a, dim=1).cpu()); both.append(F.normalize(a + b, dim=1).cpu())
        np.savez(to / f"market_{split}.npz", f=torch.cat(plain).numpy(), m=torch.cat(both).numpy(), n=np.array([p.name for p in paths]))
        print(split, len(paths), flush=True)


if __name__ == "__main__":
    a = sys.argv[2:]
    if sys.argv[1] == "train": train(a[0], int(a[1]), a[2], *a[3:4])
    else: embed(*a)
