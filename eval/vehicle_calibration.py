"""Fit llr = slope*cos + offset for vehicles on one set of identities, test on others (reads data/vehicles/features.npz).
Same method as market_mesh.py (class-balanced logistic fit; its logit is the log likelihood ratio).
usage: .venv/bin/python -I eval/vehicle_calibration.py [write]   (write -> guardrails/calibration.json "vehicle")
"""
import colorsys, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
d = np.load(ROOT / "data/vehicles/features.npz"); F, vid, cam, sp, rgb = d["f"], d["vid"], d["cam"], d["split"], d["rgb"]
# train/gallery/query come from disjoint vehicle sets
ids = np.unique(vid[sp == 0]); gq_ids = np.unique(vid[sp > 0])
print(f"{len(F)} crops, {len(ids)} train-set vehicles + {len(gq_ids)} gallery/query vehicles, "
      f"{(len(F)/len(np.unique(vid))):.0f} views per vehicle, {d['ms_per_crop']:.0f} ms/crop embed")

def fit(x, y):
    wt = np.where(y == 1, .5 / y.sum(), .5 / (1 - y).sum()); X = np.c_[x, np.ones_like(x)]; w = np.zeros(2)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w)); w += np.linalg.solve((X * (wt * p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (wt * (y - p)))
    return w
def pairs(sel, rng, n=150000):
    ix = np.flatnonzero(np.isin(vid, sel)); by = {v: np.flatnonzero(vid == v) for v in sel}
    a = rng.choice(sel, n); s1 = np.array([rng.choice(by[v]) for v in a]); s2 = np.array([rng.choice(by[v]) for v in a])
    k = (s1 != s2) & (cam[s1] != cam[s2]); s1, s2 = s1[k], s2[k]
    d1, d2 = rng.choice(ix, n), rng.choice(ix, n); k = vid[d1] != vid[d2]; d1, d2 = d1[k], d2[k]
    return np.r_[s1, d1], np.r_[s2, d2], np.r_[np.ones(len(s1)), np.zeros(len(d1))]
def cosine(a, b): return (F[a] * F[b]).sum(1)
def retrieval(sel, rng, nq=3):
    q, g = [], np.flatnonzero(np.isin(vid, sel))
    for v in sel:
        m = np.flatnonzero(vid == v); q += list(rng.choice(m, min(nq, len(m)), replace=False))
    q = np.array(q); S = F[q] @ F[g].T; r1, ap = [], []
    for i, qi in enumerate(q):
        ok = cam[g] != cam[qi]; s = S[i][ok]; match = (vid[g][ok] == vid[qi])
        if not match.any(): continue
        o = np.argsort(-s); m = match[o]; r1.append(m[0]); ap.append((np.cumsum(m)[m] / (np.flatnonzero(m) + 1)).mean())
    return np.mean(r1), np.mean(ap), len(r1)
def colour(v):   # coarse paint colour of a vehicle: median over its views of the centre-crop mean colour
    h, s, val = colorsys.rgb_to_hsv(*(np.median(rgb[vid == v], 0) / 255))
    if val < .28: return "black"
    if s < .18: return "white" if val > .7 else "grey"
    h *= 360; return "red" if h < 15 or h >= 335 else "orange/yellow" if h < 70 else "green" if h < 170 else "blue" if h < 260 else "purple"
def ece(p, y, bins):
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        k = (p >= lo) & (p < hi)
        if k.sum() >= 30: out.append((lo, hi, int(k.sum()), p[k].mean(), y[k].mean()))
    return out, sum(n * abs(a - b) for _, _, n, a, b in out) / max(sum(n for _, _, n, _, _ in out), 1)
sig = lambda z: 1 / (1 + np.exp(-z))


fits = []
for seed in range(5):     # five different splits of the 600 train-set vehicles: how stable is the fit?
    rng = np.random.default_rng(seed); perm = rng.permutation(ids)
    a, b, y = pairs(perm[:300], rng); fits.append(fit(cosine(a, b), y))
fits = np.array(fits); print("slope/offset over 5 splits:", np.round(fits, 2).tolist(), "-> std", np.round(fits.std(0), 2))
rng = np.random.default_rng(0); perm = rng.permutation(ids)
fit_ids, test_ids = perm[:300], np.r_[perm[300:], gq_ids]       # fit and test vehicles never overlap
a, b, y = pairs(fit_ids, rng); w = fit(cosine(a, b), y); GUESS = (12.0, -7.0)
print(f"FIT on {len(fit_ids)} vehicles: llr = {w[0]:.2f} * cos + {w[1]:.2f}   (guess was {GUESS[0]} * cos {GUESS[1]})")
print(f"  zero-llr cosine: fitted {-w[1]/w[0]:.3f}, guess {-GUESS[1]/GUESS[0]:.3f}")
r1, mAP, n = retrieval(test_ids, rng); print(f"held-out {len(test_ids)} vehicles, {n} queries, cross-camera: rank-1 {r1:.1%}  mAP {mAP:.1%}")
# official split (gallery/query vehicles never seen by anything here)
gi, qi = np.flatnonzero(sp == 1), np.flatnonzero(sp == 2); S = F[qi] @ F[gi].T; r = []; ap = []
for i, q in enumerate(qi):
    m = (vid[gi] == vid[q]); o = np.argsort(-S[i]); m = m[o]
    if m.any(): r.append(m[0]); ap.append((np.cumsum(m)[m] / (np.flatnonzero(m) + 1)).mean())
print(f"official gallery/query split ({len(qi)} q / {len(gi)} g, 50 vehicles): rank-1 {np.mean(r):.1%}  mAP {np.mean(ap):.1%}")

A, B, Y = pairs(test_ids, rng, 200000); c = cosine(A, B)
print("\nRELIABILITY on held-out vehicle pairs (equal prior, p = sigmoid(llr)); predicted vs observed same-vehicle rate")
for name, (s_, o_) in (("fitted", w), ("guess ", GUESS)):
    rows, e = ece(sig(s_ * c + o_), Y, np.array([0, .01, .05, .2, .4, .6, .8, .95, .99, 1.0001]))
    print(f"  {name} ECE {e:.3f}: " + " | ".join(f"{lo:.2f}-{min(hi,1):.2f} n={n} pred {pa:.2f} obs {ob:.2f}" for lo, hi, n, pa, ob in rows))
col = {v: colour(v) for v in test_ids}
imp = Y == 0; same_col = np.array([col[vid[x]] == col[vid[z]] for x, z in zip(A, B)])
# 'same model' is not labelled in this set; proxy = vehicle pairs whose average look is closest (top 2% of vehicle-pair similarity)
cen = np.stack([F[vid == v].mean(0) for v in test_ids]); cen /= np.linalg.norm(cen, axis=1, keepdims=True)
cs = cen @ cen.T; thr = np.quantile(cs[np.triu_indices(len(test_ids), 1)], .98); pos = {v: i for i, v in enumerate(test_ids)}
look = np.array([cs[pos[vid[x]], pos[vid[z]]] >= thr for x, z in zip(A, B)])
print(f"\nFALSE MATCH RATE among different-vehicle pairs ({imp.sum()} pairs; {same_col[imp].mean():.0%} share a colour bucket, {look[imp].mean():.1%} are lookalike pairs)")
print("  llr threshold -> cosine | TMR | FMR all | FMR same colour | FMR lookalike (proxy for same model) | FMR lookalike+same colour")
for L, lab in ((0, "llr 0 (50%)"), (np.log(9), "p=.90"), (np.log(99), "p=.99"), (np.log(999), "p=.999"), (np.log(9999), "p=.9999")):
    t = (L - w[1]) / w[0]; hit = c >= t
    f = lambda k: (hit & imp & k).sum() / max((imp & k).sum(), 1)
    print(f"  {lab:12} cos>={t:.3f} | {hit[Y==1].mean():.1%} | {f(np.ones_like(imp)):.2e} | {f(same_col):.2e} | {f(look):.2e} | {f(look & same_col):.2e}")
print("\nper-colour FMR at p=.99:", {k: f"{((c >= (np.log(99)-w[1])/w[0]) & imp & (np.array([col[vid[x]] for x in A]) == k) & same_col).sum() / max((imp & same_col & (np.array([col[vid[x]] for x in A]) == k)).sum(), 1):.1e}" for k in sorted(set(col.values()))})
print("\nauto-follow cosine needed for posterior 0.9 given 1 true match among N candidates of similar look:")
for N in (1, 10, 100, 1000): print(f"  N={N:<5} cos>={(np.log(9) + np.log(N) - w[1]) / w[0]:.3f}")
if len(sys.argv) > 1 and sys.argv[1] == "write":
    sys.path.insert(0, str(ROOT)); from guardrails import calibration
    calibration.save("vehicle", *w, "data/vehicles training vehicles (eval/vehicle_calibration.py)"); print("wrote", calibration.FILE)
