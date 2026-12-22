"""UCF-Crime step 3: train and score. Learns from "this video contains a crime" labels only, never from when it happens.

A small network scores each unit of 32 frames; a video's score is the mean of its highest-scoring units (multiple-instance
learning). Settings are chosen by 5-fold cross-validation on official TRAINING videos (video-level AUC). The test labels are read
only inside final_auc(). Every test score ever computed is appended to data/crime/bench/test_scores.jsonl.
usage: python train/ucf_bench_train.py select       cross-validation; writes data/crime/bench/selection.json
       python train/ucf_bench_train.py test clip    scores the official test set with the picked features. Run it once
"""
import json, sys, time
import numpy as np, torch
from torch import nn
from ucf_bench_score import D, auc, final_auc, names
torch.set_num_threads(4)
F, SETS, SMOOTH = D / "feats", ("dino", "clip", "dino+clip"), 4      # SMOOTH: Gaussian sigma in units, fixed in advance, never tuned
GRID = [dict(top=t, ctx=c, drop=.5) for t in (.1, .3, 1.) for c in (0, 1)]
FOLDS, EPOCHS, SEEDS = 5, 25, 3
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(v, kind):
    z = np.load(F / (v[:-4] + ".npz")); x = [z["motion"].astype(np.float32)]
    for k in kind.split("+"):
        a = z[k].astype(np.float32); x.append(a / np.linalg.norm(a, axis=1, keepdims=True) * a.shape[1] ** .5)
    return np.concatenate(x, 1), int(z["frames"])


def context(x, on): return np.concatenate([x, np.repeat(x.mean(0, keepdims=True), len(x), 0)], 1) if on else x


class Net(nn.Module):
    def __init__(self, d, drop):
        super().__init__(); self.register_buffer("m", torch.zeros(d)); self.register_buffer("s", torch.ones(d))
        self.f = nn.Sequential(nn.Dropout(drop / 2), nn.Linear(d, 256), nn.ReLU(), nn.Dropout(drop), nn.Linear(256, 32), nn.ReLU(), nn.Dropout(drop / 2), nn.Linear(32, 1))
    def forward(self, x): return self.f((x - self.m) / self.s).squeeze(-1)


def pooled(s, mask, top):
    k = (mask.sum(1) * top).ceil().clamp(min=1).long(); v = s.masked_fill(~mask, -1e9).sort(1, descending=True)[0]
    w = (torch.arange(s.shape[1], device=s.device)[None] < k[:, None]).float(); return (v.clamp(min=-1e6) * w).sum(1) / k


def pack(xs):
    X = torch.zeros(len(xs), max(map(len, xs)), xs[0].shape[1]); M = torch.zeros(X.shape[:2], dtype=torch.bool)
    for i, x in enumerate(xs): X[i, :len(x)] = torch.from_numpy(x); M[i, :len(x)] = True
    return X, M


def fit(X, M, y, cfg, seed):
    X, M, y = X.to(DEV), M.to(DEV), y.to(DEV)
    torch.manual_seed(seed); net = Net(X.shape[2], cfg["drop"]).to(DEV); u = X[M]; net.m.copy_(u.mean(0)); net.s.copy_(u.std(0) + 1e-3)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); pos, neg = torch.where(y == 1)[0], torch.where(y == 0)[0]
    n = min(len(pos), len(neg)) // 32; sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS * n)
    for _ in range(EPOCHS):
        p, q = pos[torch.randperm(len(pos), device=DEV)], neg[torch.randperm(len(neg), device=DEV)]
        for i in range(n):
            j = torch.cat([p[i * 32:(i + 1) * 32], q[i * 32:(i + 1) * 32]]); s = net(X[j])
            loss = nn.functional.binary_cross_entropy_with_logits(pooled(s, M[j], cfg["top"]), y[j].float())
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    return net.eval().cpu()


def training_set(kind, ctx):
    vs = [v for v in names("Train") if (F / (v[:-4] + ".npz")).exists()]
    X, M = pack([context(load(v, kind)[0], ctx) for v in vs]); y = torch.tensor([int("Normal" not in v) for v in vs])
    fold = np.zeros(len(vs), int); rng = np.random.default_rng(0)
    for c in (0, 1): i = np.where(y.numpy() == c)[0]; rng.shuffle(i); fold[i] = np.arange(len(i)) % FOLDS
    return vs, X, M, y, fold


def select():
    res = {}
    for kind in SETS:
        for ctx in (0, 1):
            vs, X, M, y, fold = training_set(kind, ctx)
            for cfg in [g for g in GRID if g["ctx"] == ctx]:
                o = np.zeros(len(vs)); t = time.time()
                for k in range(FOLDS):
                    net = fit(X[fold != k], M[fold != k], y[fold != k], cfg, 0)
                    with torch.no_grad(): o[fold == k] = pooled(net(X[fold == k]), M[fold == k], cfg["top"]).numpy()
                a = float(auc(y.numpy(), o)); res.setdefault(kind, []).append((a, cfg)); print(f"{kind:10} {cfg} validation video AUC {a:.4f} ({time.time() - t:.0f}s)", flush=True)
    best = {k: max(r, key=lambda z: z[0]) for k, r in res.items()}; pick = max(best, key=lambda k: best[k][0])
    (D / "selection.json").write_text(json.dumps({"training_videos": len(vs), "normal": int((y == 0).sum()), "units": int(M.sum()), "best": best, "picked": pick, "all": res}, indent=1))
    print("picked on validation:", pick, best[pick])


def smooth(s):
    r = np.arange(-3 * SMOOTH, 3 * SMOOTH + 1); g = np.exp(-r ** 2 / 2 / SMOOTH ** 2)
    return np.convolve(np.pad(s, 3 * SMOOTH, mode="edge"), g / g.sum(), "valid")


def test(kind):
    sel = json.loads((D / "selection.json").read_text()); cfg = sel["best"][kind][1]; vs, X, M, y, fold = training_set(kind, cfg["ctx"])
    nets = [fit(X[fold != k], M[fold != k], y[fold != k], cfg, s) for k in range(FOLDS) for s in range(SEEDS)]; out, fr = {}, {}
    for v in names("Test"):
        x, fr[v] = load(v, kind)
        with torch.no_grad(): out[v] = smooth(np.mean([torch.sigmoid(n(torch.from_numpy(context(x, cfg["ctx"])))).numpy() for n in nets], 0))
    r = {"at": time.strftime("%F %T"), "features": kind, "config": cfg, "validation_video_auc": sel["best"][kind][0], "picked_on_validation": kind == sel["picked"],
         "training_videos": len(vs), "training_units": int(M.sum()), "smoothing_units": SMOOTH, **final_auc(out, fr)}
    with open(D / "test_scores.jsonl", "a") as f: f.write(json.dumps(r) + "\n")
    torch.save({"config": cfg, "features": kind, "nets": [n.state_dict() for n in nets]}, D / f"model_{kind}.pt"); print(json.dumps(r, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["select"]: select()
    elif len(sys.argv) == 3 and sys.argv[1] == "test" and sys.argv[2] in SETS: test(sys.argv[2])
    else: sys.exit(__doc__)
