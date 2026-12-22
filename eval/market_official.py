"""Standard Market-1501 re-identification test (rank-1, mAP) for the person look model.

Uses the vectors cached by eval/market_features.py. Single query, the usual rules: gallery photos of the
same person from the same camera are ignored, junk (-1) is dropped, distractors (0) stay in as wrong answers.
usage: market_official.py [folder with market_*.npz]
"""
import re, sys
import numpy as np


def ids(names):
    return np.array([list(map(int, re.match(r"(-?\d+)_c(\d)", n).groups())) for n in names]).T


def score(qf, qp, qc, gf, gp, gc):
    keep = gp != -1; gf, gp, gc = gf[keep], gp[keep], gc[keep]
    ranks, aps = [], []
    for f, p, c in zip(qf, qp, qc):
        order = np.argsort(-(gf @ f), kind="stable")
        order = order[~((gp[order] == p) & (gc[order] == c))]
        hit = gp[order] == p
        if not hit.any(): continue
        at = np.flatnonzero(hit)
        ranks.append(at[0]); aps.append(((np.arange(len(at)) + 1) / (at + 1)).mean())
    ranks = np.array(ranks)
    return {"queries": len(ranks), "mAP": np.mean(aps), **{f"rank-{k}": (ranks < k).mean() for k in (1, 5, 10)}}


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "data"
    q, g = np.load(f"{d}/market_query.npz"), np.load(f"{d}/market_bounding_box_test.npz")
    print({k: round(float(v), 4) for k, v in score(q["f"], *ids(q["n"]), g["f"], *ids(g["n"])).items()})
