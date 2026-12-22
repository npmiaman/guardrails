"""Car brand and model from a crop: zero-shot SigLIP against a small classifier on its frozen vectors.

Run get_fgvd_crops.py and carmodel_embed.py first. FGVD's own split puts frames of one drive, so the same car, in both
training and test. split() keeps each car on one side. Here whole drives and blocks of neighbouring scenes go to one side, and Commons photos are split by
photographer and scored apart.
usage: python eval/carmodel_eval.py [--save]      (--save writes weights/carmodel.npz for the module)
"""
import csv, hashlib, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np, torch
ROOT, SIZES = Path("data/carmodels"), ("as filmed", 200, 100, 60)
BANDS = (80, 150)                     # px: each width band has its own thresholds
UNKNOWN = "?|?"                       # FGVD "Others" and "Covered": no answer is the right answer
RIGHT, BLOCK = .9, 100                # share of answers that must be right on validation; scenes per block
BRANDS = {"MarutiSuzuki": "Maruti Suzuki", "TataMotors": "Tata", "Bmw": "BMW"}
MODELS = {"Alto800": "Alto", "AltoK10": "Alto", "I10": "i10", "Grand i10": "i10", "I20": "i20", "WagonR": "Wagon R", "VitaraBrezza": "Brezza", "Esteem2000": "Esteem", "1000": "Esteem",
          "EtiosLiva": "Etios Liva", "Ecosport": "EcoSport", "EcoSportTitanium": "EcoSport", "PuntoEvo": "Punto", "Everest": "Endeavour", "Brv": "BR-V", "Wr-V": "WR-V"}


def label(name):
    """'car_MarutiSuzuki_Alto800' or 'Maruti Suzuki|Alto' -> 'Maruti Suzuki|Alto'."""
    if name in ("car_Others", "car_Covered"): return UNKNOWN
    brand, model = name.split("|") if "|" in name else name[4:].split("_", 1)
    return f"{BRANDS.get(brand, brand)}|{MODELS.get(model, model)}"


def group(source):
    """The drive or block of scenes a photo came from. Photos of one car stay in one group."""
    f = source.split("/")[-1]
    if m := re.match(r"(BLR-\S+?|2018-05-31_\d+-\d+-\d+)[_.]", f): return re.match(r"(?:BLR-)?[\d-]+_[\d-]+", f)[0]
    if re.match(r"\d{5}_", f): return "trail" + str(int(f[:5]) // 10)
    return "main" + str(int(f.split(".")[0]) // BLOCK)


def unit(v): return v / np.linalg.norm(v, axis=1, keepdims=True)


def alike(a, b):
    """How similar the pictures of two sets of cars are. Above .96 it is nearly always one car, below .92 mostly two."""
    return (unit(a[:, :768]) @ unit(b[:, :768]).T + unit(a[:, 768:]) @ unit(b[:, 768:]).T) / 2


def split(v, g):
    """'train', 'val' or 'test' per car, '' if left out. FGVD holds some scenes twice under unrelated names, so groups that
    share a picture are joined first. Training cars that still look like a test car are left out, even if only alike."""
    names, gi = np.unique(g, return_inverse=True); up = np.arange(len(names)); s = alike(v, v)
    def root(i):
        while up[i] != i: i = up[i]
        return i
    for i, j in {(gi[i], gi[j]) for i, j in zip(*np.where(s > .96)) if gi[i] != gi[j]}: up[root(i)] = root(j)
    gi = np.array([root(i) for i in gi]); size = Counter(gi.tolist()); share = {"train": .6, "val": .16, "test": .24}; has = dict.fromkeys(share, 0); to = {}
    for k, n in sorted(size.items(), key=lambda x: (-x[1], x[0])):         # biggest group first, to the side that lacks most
        to[k] = max(share, key=lambda x: share[x] * len(g) - has[x]); has[to[k]] += n
    sd = np.array([to[k] for k in gi], dtype="U5")
    near = lambda a, b: (sd == a) & (s[:, sd == b].max(1) > .93)
    drop = near("val", "test") | near("train", "test") | near("train", "val"); sd[drop] = ""
    print(len(names), "scene groups,", len(size), "after joining those that share pictures;", drop.sum(), "cars left out as too alike"); return sd


def side(g):
    h = int(hashlib.md5(g.encode()).hexdigest(), 16) % 100
    return "train" if h < 60 else "val" if h < 78 else "test"


def fit(x, y, k, decay=3e-4, steps=300):
    """Multinomial logistic regression on standardised vectors. Rare classes count a little more."""
    torch.manual_seed(0); n = np.bincount(y, minlength=k); w = torch.tensor(np.where(n, np.maximum(n, 1) ** -.5, 0), dtype=torch.float32)
    X, Y = torch.from_numpy(x), torch.from_numpy(y); L = torch.nn.Linear(x.shape[1], k); torch.nn.init.zeros_(L.weight)
    o = torch.optim.AdamW(L.parameters(), 2e-3, weight_decay=0)
    for i in range(steps):
        b = torch.randint(0, len(X), (2048,)); o.param_groups[0]["lr"] = 2e-3 * (1 - i / steps)
        (torch.nn.functional.cross_entropy(L(X[b]), Y[b], w) + decay * L.weight.square().sum()).backward(); o.step(); o.zero_grad()
    return L.weight.detach().numpy(), L.bias.detach().numpy()


def softmax(z):
    z = z - z.max(-1, keepdims=True); p = np.exp(z); return p / p.sum(-1, keepdims=True)


def threshold(conf, ok):
    """Lowest confidence above which RIGHT of the answers are right, with 95% certainty (Wilson bound), not by luck."""
    o = np.argsort(-conf); n = np.arange(1, len(o) + 1); share, z = np.cumsum(ok[o]) / n, 1.645
    low = (share + z * z / 2 / n - z * np.sqrt(share * (1 - share) / n + z * z / 4 / n / n)) / (1 + z * z / n); good = np.where(low >= RIGHT)[0]
    return max(.5, float(conf[o][good[-1]])) if len(good) else 1.01


def top(p, names, y, k): return np.mean([t in np.asarray(names)[r] for t, r in zip(y, np.argsort(-p, 1)[:, :k])])


def brands(p, classes):
    b = np.array([c.split("|")[0] for c in classes]); u = np.array(sorted(set(b))); return np.stack([p[:, b == v].sum(1) for v in u], 1), u


def zero_shot(vec, names, prompt=0, scale=117.33):
    """Cosine to each label's text vector. scale is SigLIP's own logit scale."""
    d = load("text"); t = d["vec"][prompt][[list(d["names"]).index(n) for n in names]]; v = vec[:, :768]
    return softmax((v / np.linalg.norm(v, axis=1, keepdims=True)) @ (t / np.linalg.norm(t, axis=1, keepdims=True)).T * scale)


def load(name):
    d = np.load(ROOT / f"{name}.npz", allow_pickle=False); return {k: d[k] for k in d.files}


def report(title, p, classes, y, width, cuts, known):
    """One row per size. Answer rate and share right count FGVD's unnameable cars, where any answer is wrong."""
    print(f"\n{title}\n{'size':>10} {'cars':>5} | {'brand@1':>7} {'brand@5':>7} {'model@1':>7} {'model@5':>7} | {'brand: answers':>14} {'right':>6} | {'model: answers':>14} {'right':>6}")
    yb = np.array([c.split("|")[0] for c in y])
    for s, name in enumerate(SIZES):
        use = np.ones(len(y), bool) if s == 0 else width >= SIZES[s]        # shrinking only, never enlarging
        q = p[s][use]; pb, bn = brands(q, classes); k = np.isin(y[use], known); kb = yb[use] != "?"; c = cuts[band(seen(width[use], s))]
        line = f"{str(name):>10} {use.sum():5d} | {top(pb[kb], bn, yb[use][kb], 1):7.1%} {top(pb[kb], bn, yb[use][kb], 5):7.1%} {top(q[k], classes, y[use][k], 1):7.1%} {top(q[k], classes, y[use][k], 5):7.1%} |"
        for i, ((conf, said), truth) in enumerate(((best(pb, bn), yb[use]), (best(q, classes), y[use]))):
            a = conf >= c[:, i]; line += f" {a.mean():14.1%} {(said[a] == truth[a]).mean() if a.any() else float('nan'):6.1%} |"
        print(line)


def seen(width, s): return np.minimum(width, SIZES[s]) if s else width


def band(width): return np.digitize(width, BANDS)


def best(p, names):
    """Most likely named class. 'Unknown' and 'another model of this brand' can take probability but are never an answer."""
    n = np.asarray(names, dtype=str); q = np.where(np.char.startswith(n, "?") | np.char.endswith(n, "|other"), 0, p); return q.max(1), np.asarray(names)[q.argmax(1)]


def leak(v, y, train, test):
    """Share of test cars that are probably also in training, and how often the most similar training car has the right label."""
    sim = alike(v[test], v[train]); j = sim.argmax(1); return (sim.max(1) > .96).mean(), (y[train][j] == y[test]).mean()


def cars():
    """All cars from both sources. Commons photos are grouped by photographer, who may shoot one car several times."""
    d = load("fgvd"); c = load("commons") if (ROOT / "commons.npz").exists() else {k: v[:0] for k, v in d.items()}      # Commons is optional
    src = {r["file"]: r["source"] for r in csv.DictReader(open(ROOT / "fgvd/crops.csv", encoding="utf-8"))}
    who = {m["file"]: m.get("Artist") or m["user"] for m in map(json.loads, open(ROOT / "commons/credits.jsonl", encoding="utf-8"))}
    source = np.array([src[f] for f in d["crop"]] + [""] * len(c["crop"]))
    return (np.concatenate([d["vec"], c["vec"]]).astype(np.float32), np.concatenate([d["width"] / 1.1, c["width"]]),       # FGVD crops carry a 5% margin
            np.array([label(n) for n in np.concatenate([d["name"], c["name"]])]), source,
            np.array([group(src[f]) for f in d["crop"]] + ["by " + who[f] for f in c["crop"]]), np.concatenate([d["split"], c["split"]]))


def train(vec, y, g, tr, va):
    """Fit on the marked cars at every size. Models with too few cars become 'another model of this brand'."""
    n, ng = Counter(y[tr]), Counter(c for c, _ in {(a, b) for a, b in zip(y[tr], g[tr])})
    known = sorted(c for c in n if c != UNKNOWN and n[c] >= 15 and ng[c] >= 4)
    brand = {c.split("|")[0] for c in n}
    yt = np.array([c if c in known or c == UNKNOWN else c.split("|")[0] + "|other" if c.split("|")[0] in brand else UNKNOWN for c in y])
    classes = sorted(set(yt[tr])); idx = {c: i for i, c in enumerate(classes)}; t = vec[tr].reshape(-1, vec.shape[-1])
    m, sd = t.mean(0), t.std(0) + 1e-6
    W, b = fit((t - m) / sd, np.repeat([idx[c] for c in yt[tr]], 4), len(classes)); W = W / sd; b = b - W @ m
    z = vec @ W.T + b; i = np.array([idx.get(c, idx[UNKNOWN]) for c in yt[va]])
    T = min(np.arange(.5, 4, .1), key=lambda t: -np.log(np.maximum(softmax(z[va] / t)[np.arange(len(i)), :, i], 1e-9)).mean())
    return W / T, b / T, classes, known, softmax(z / T).transpose(1, 0, 2)


def main():
    torch.set_num_threads(4)
    vec, width, y, source, g, own = cars(); road = source != ""; sd = np.array([side(x) for x in g]); sd[road] = split(vec[road, 0], g[road]); tr, va, te = (sd == k for k in ("train", "val", "test"))
    for name, u in (("FGVD", road), ("Commons", ~road)): print(name, u.sum(), "cars,", len(set(g[u])), "groups; train/val/test", (u & tr).sum(), (u & va).sum(), (u & te).sum())
    print("test cars also in training, nearest neighbour right: own split %.1f%% %.1f%%, FGVD's split %.1f%% %.1f%%" % tuple(100 * x for x in leak(vec[:, 0], y, tr & road, te & road) + leak(vec[:, 0], y, own == "train", own == "test")))
    names = sorted({c for c in y if c != UNKNOWN})
    a = W, b, classes, known, P = train(vec, y, g, tr & road, va & road)
    show = lambda title, p, c, cuts, u, k: report(title, [q[u] for q in p], c, y[u], width[u], cuts, k)
    for i in (0, 1):
        Z = [zero_shot(vec[:, s], names, i) for s in range(4)]; cuts = cut(Z, names, y, va & road, width); show(f"Zero-shot SigLIP, prompt {i}, FGVD test drives", Z, names, cuts, te & road, known)
    both = [("Classifier trained on FGVD and Commons", train(vec, y, g, tr, va))] if (~road).any() else []
    for title, (W, b, classes, known2, P) in [("Classifier trained on FGVD", a)] + both:
        cuts = cut(P, classes, y, va & road, width); print(f"\n{title}: {len(known2)} models. Cuts (brand, model) by width band {cuts.tolist()}")
        show(f"{title}, FGVD validation drives", P, classes, cuts, va & road, known); show(f"{title}, FGVD test drives", P, classes, cuts, te & road, known)
        if both: show(f"{title}, Commons test photographers", P, classes, cuts, te & ~road, known2)
        voting(P, classes, y, width, tracks(source, y, vec[:, 0], te & road), cuts)
    print("\nmodels it can name:", ", ".join(known2)); q, said = best(P[2], classes); ok = said == y
    print("model right at 100 px, FGVD test drives:", ", ".join(f"{c} {ok[u].mean():.0%} of {u.sum()}" for c in known2 if (u := te & road & (y == c)).sum() >= 10))
    print("most confused at 100 px:", Counter((a, b) for a, b in zip(y[te & road], said[te & road]) if a != b and a != UNKNOWN).most_common(12))
    if "--save" in sys.argv: np.savez("weights/carmodel.npz", W=W.astype(np.float32), b=b.astype(np.float32), classes=np.array(classes), cuts=cuts)


def frame(source):
    """(sequence, frame number) where files number their frames, else None."""
    f = source.split("/")[-1]
    if m := re.match(r"(BLR-.+?)\.(\d+)\.jpg", f): return m[1], int(m[2]) / 150
    if m := re.search(r"/(\d+)\.jpg$", source): return "main", int(m[1])


def tracks(src, y, v, keep):
    """Views that are probably one car: same label, neighbouring frames and a very similar picture. FGVD has no track ids."""
    n, out = v / np.linalg.norm(v, axis=1, keepdims=True), []
    for i in sorted((i for i in np.where(keep)[0] if src[i] and frame(src[i]) and y[i] != UNKNOWN), key=lambda i: frame(src[i])):
        a, j = frame(src[i]), next((t for t in reversed(out[-60:]) if y[t[-1]] == y[i] and frame(src[t[-1]])[0] == frame(src[i])[0]
                                    and 0 < frame(src[i])[1] - frame(src[t[-1]])[1] <= 3 and n[i] @ n[t[-1]] > .85), None)
        j.append(i) if j else out.append([i])
    return [t for t in out if len(t) > 1]


def voting(P, classes, y, width, seqs, cuts):
    """Answers for whole tracks against single views of the same cars."""
    sys.path.insert(0, "."); from guardrails.carmodel import CarLook, CarVote
    print(f"\nVoting: {len(seqs)} probable tracks, {sum(map(len, seqs))} views")
    for s, name in enumerate(SIZES if seqs else ()):
        row = []
        for ts in ([[i] for t in seqs for i in t], seqs):
            got = []
            for t in ts:
                v = CarVote(classes, cuts)
                for i in t: v.add(CarLook(P[s][i], min(width[i], SIZES[s]) if s else width[i]))
                g = v.result(); got.append((g is not None, bool(g) and g.brand == y[t[0]].split("|")[0], bool(g and g.model), bool(g) and f"{g.brand}|{g.model}" == y[t[0]]))
            got = np.array(got, dtype=float).reshape(-1, 4); row += [got[:, 0].mean(), got[got[:, 0] > 0, 1].mean(), got[:, 2].mean(), got[got[:, 2] > 0, 3].mean()]
        print(f"{str(name):>10} | single view: brand {row[0]:.0%} answered, {row[1]:.0%} right; model {row[2]:.0%}, {row[3]:.0%} | track: brand {row[4]:.0%}, {row[5]:.0%}; model {row[6]:.0%}, {row[7]:.0%}")


def cut(P, classes, y, va, width):
    """Thresholds from validation cars: a row per width band, columns brand and model. 1.01 means never answer."""
    yb, w = np.array([c.split("|")[0] for c in y]), np.concatenate([seen(width[va], s) for s in range(4)]); out = np.full((len(BANDS) + 1, 2), 1.01)
    p = np.concatenate([P[s][va] for s in range(4)]); shrunk = np.concatenate([np.ones(va.sum(), bool)] + [width[va] >= SIZES[s] for s in (1, 2, 3)])
    for i, ((conf, said), truth) in enumerate(((best(*brands(p, classes)), yb), (best(p, classes), y))):
        ok = said == np.tile(truth[va], 4)
        for k in range(len(out)): u = shrunk & (band(w) == k); out[k, i] = threshold(conf[u], ok[u])
    return out.round(3)


if __name__ == "__main__":
    main()
