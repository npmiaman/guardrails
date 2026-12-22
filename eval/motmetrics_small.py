"""IDF1, MOTA and ID switches for boxes, matched at IoU 0.5 (the usual CLEAR and ID measures)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return w * h / np.maximum(area(a)[:, None] + area(b)[None] - w * h, 1e-9)


def counts(frames, near=0.5):
    """frames: [(true ids, true boxes, track ids, track boxes)] -> raw counts, which can be added up over videos."""
    last, both, nt, np_, c = {}, {}, {}, {}, dict(gt=0, pred=0, tp=0, sw=0, idtp=0)
    for ti, tb, pi, pb in frames:
        c["gt"] += len(ti); c["pred"] += len(pi)
        for i in ti: nt[i] = nt.get(i, 0) + 1
        for i in pi: np_[i] = np_.get(i, 0) + 1
        o = iou(tb, pb)
        for a, b in np.argwhere(o >= near): both[ti[a], pi[b]] = both.get((ti[a], pi[b]), 0) + 1
        gain = np.where(o >= near, o, -1e3)          # keep last frame's pairs where they still overlap
        for a, i in enumerate(ti):
            for b, j in enumerate(pi):
                if last.get(i) == j and o[a, b] >= near: gain[a, b] += 10
        for a, b in zip(*linear_sum_assignment(-gain)) if len(ti) and len(pi) else ():
            if gain[a, b] > 0:
                c["tp"] += 1; c["sw"] += last.get(ti[a], pi[b]) != pi[b]; last[ti[a]] = pi[b]
    if both:
        T, Q = {i: k for k, i in enumerate(nt)}, {i: k for k, i in enumerate(np_)}
        m = np.zeros((len(T), len(Q)))
        for (i, j), n in both.items(): m[T[i], Q[j]] = n
        c["idtp"] = int(m[linear_sum_assignment(-m)].sum())
    return c


def summary(cs):
    s = {k: sum(c[k] for c in cs) for k in cs[0]}
    return {"IDF1": 2 * s["idtp"] / max(s["gt"] + s["pred"], 1), "MOTA": 1 - (s["gt"] - s["tp"] + s["pred"] - s["tp"] + s["sw"]) / max(s["gt"], 1),
            "recall": s["tp"] / max(s["gt"], 1), "precision": s["tp"] / max(s["pred"], 1), "ID switches": s["sw"]}


if __name__ == "__main__":
    B = lambda x: [x, 0, x + 10, 10]
    f = [([1, 2], [B(t), B(100 + t)], [1, 2], [B(t), B(100 + t)]) for t in range(10)]
    s = summary([counts(f)]); assert s["IDF1"] == s["MOTA"] == 1 and s["ID switches"] == 0
    g = [(a, b, [1, 2] if t < 5 else [2, 1], d) for t, (a, b, _, d) in enumerate(f)]           # both swap halfway
    s = summary([counts(g)]); assert s["ID switches"] == 2 and s["IDF1"] == .5 and abs(s["MOTA"] - .9) < 1e-9
    s = summary([counts([(a, b, [], []) for a, b, _, _ in f])]); assert s["MOTA"] == 0 and s["IDF1"] == 0
    print("metric check ok")
