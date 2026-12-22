"""Train the person look model on the Market-1501 training people, starting from the MSMT17 weights in use.

The recipe is fixed here in advance. `val` trains on 651 people and scores the other 100, to check the recipe
and pick a learning rate; `full` trains on all 751 and saves. The test photos are never read by this script:
score the saved model with eval/market_features.py and eval/market_official.py.
usage: python train/reid.py val|full [learning rate] [epochs] [GPU lock folder]
"""
import os, re, sys, time
from pathlib import Path
import cv2, numpy as np, torch
import torch.nn.functional as F
sys.path[:0] = [".", "eval"]
from guardrails.osnet_ain import osnet_ain_x1_0
from market_official import score

mode, lr = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 3.5e-4
epochs, lock = int(sys.argv[3]) if len(sys.argv) > 3 else 60, sys.argv[4] if len(sys.argv) > 4 else None
P, K, dev = 16, 4, "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)

paths = sorted(Path("data/market/Market-1501-v15.09.15/bounding_box_train").glob("*.jpg"))
pid, cam = np.array([list(map(int, re.match(r"(\d+)_c(\d)", p.name).groups())) for p in paths]).T
photos = torch.from_numpy(np.stack([cv2.imread(str(p))[:, :, ::-1] for p in paths])).permute(0, 3, 1, 2)     # 128x64, RGB
people = np.unique(pid)
held = set(rng.permutation(people)[:100].tolist()) if mode == "val" else set()
train = np.array([i for i, p in enumerate(pid) if p not in held])
label = {p: i for i, p in enumerate(sorted(set(pid[train].tolist())))}
of = {p: train[pid[train] == p] for p in label}
M, S = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))


def prepare(idx, augment):
    x = F.interpolate(photos[idx].to(dev).float() / 255, (256, 128), mode="bilinear", align_corners=False)
    x = (x - M) / S
    if augment:
        x = torch.where(torch.rand(len(x), 1, 1, 1, device=dev) < .5, x.flip(3), x)
        pad, out = F.pad(x, (10,) * 4), []
        for k, (dy, dx) in enumerate(rng.integers(0, 21, (len(x), 2))):
            c = pad[k, :, dy:dy + 256, dx:dx + 128].clone()
            if rng.random() < .5:                              # hide a random patch, as other people do in a crowd
                a, r = rng.uniform(.02, .33) * 256 * 128, np.exp(rng.uniform(np.log(.3), np.log(3.3)))
                h, w = min(int((a * r) ** .5), 255), min(int((a / r) ** .5), 127)
                y0, x0 = rng.integers(0, 256 - h), rng.integers(0, 128 - w)
                c[:, y0:y0 + h, x0:x0 + w] = torch.randn(3, 1, 1, device=dev)
            out.append(c)
        x = torch.stack(out)
    return x


@torch.no_grad()
def validate(net):
    net.eval(); idx = np.array([i for i, p in enumerate(pid) if p in held])
    f = np.concatenate([F.normalize(net(prepare(idx[i:i + 128], False)), dim=1).cpu().numpy() for i in range(0, len(idx), 128)])
    first = np.unique(pid[idx] * 10 + cam[idx], return_index=True)[1]       # one query per person and camera
    return score(f[first], pid[idx][first], cam[idx][first], f, pid[idx], cam[idx])


net = osnet_ain_x1_0(num_classes=len(label), pretrained=False, loss="triplet")
net.load_state_dict(torch.load("weights/osnet_ain_msmt17_safe.pt", weights_only=True), strict=False)
net.to(dev)
head = [p for n, p in net.named_parameters() if n.startswith("classifier")]
body = [p for n, p in net.named_parameters() if not n.startswith("classifier")]
opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": lr * 10}], weight_decay=5e-4)
steps = len(train) // (P * K)
plan = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr * 10], total_steps=epochs * steps, pct_start=.1)
scaler = torch.amp.GradScaler(dev)
if held: print("before", {k: round(float(v), 4) for k, v in validate(net).items()}, flush=True)
for e in range(epochs):
    while lock:                                                # one job at a time on the card, handed over between epochs
        try: os.mkdir(lock); break
        except FileExistsError: time.sleep(.2)
    try:
        net.train(); t, total = time.time(), 0.
        for _ in range(steps):
            who = rng.choice(list(label), P, replace=False)
            idx = np.concatenate([rng.choice(of[p], K, replace=len(of[p]) < K) for p in who])
            y = torch.tensor([label[p] for p in pid[idx]], device=dev)
            with torch.autocast(dev, enabled=dev == "cuda"):
                logits, v = net(prepare(idx, True))
            d = torch.cdist(v.float(), v.float()); same = y[:, None] == y[None]
            hardest = (d * same).max(1)[0] - d.masked_fill(same, 1e6).min(1)[0]
            loss = F.cross_entropy(logits.float(), y, label_smoothing=.1) + F.relu(hardest + .3).mean()
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); plan.step(); total += loss.item()
        note = {k: round(float(v), 4) for k, v in validate(net).items()} if held and (e % 10 == 9 or e == epochs - 1) else ""
        print(f"epoch {e + 1}/{epochs} loss {total / steps:.3f} {time.time() - t:.0f}s", note, flush=True)
    finally:
        torch.cuda.empty_cache()
        if lock: os.rmdir(lock); time.sleep(4)                 # long enough for a waiting job to take its turn
if mode == "full":
    torch.save({k: v.cpu() for k, v in net.state_dict().items() if "classifier" not in k}, "weights/osnet_ain_market.pt"); print("saved")
