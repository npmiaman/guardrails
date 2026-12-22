"""Second pass over a Market-1501 ranking: k-reciprocal re-ranking (Zhong et al. 2017, the usual k1=20, k2=6, 0.3).

Two photos are closer if they also have the same neighbours. It needs all test photos at once, so it says how good the
vectors can get, not how the live system does: papers report it apart from the plain score, and so do we.
usage: rerank.py [folder with market_*.npz] [f|m]       m: photo averaged with its mirror image, where saved
"""
import sys
import numpy as np
from scipy import sparse
sys.path[:0] = ["eval"]
from market_official import ids


def rerank(q, g, k1=20, k2=6, keep=.3):
    """Distances, queries by gallery. Only near neighbours are stored, so 19,000 photos fit in little memory."""
    x, n = np.concatenate([q, g]).astype(np.float32), len(q) + len(g)
    near, far = np.empty((n, k1 + 1), np.int64), np.empty(n, np.float32)
    for i in range(0, n, 512):
        d = 2 - 2 * x[i:i + 512] @ x.T
        far[i:i + 512] = d.max(1)
        o = np.argpartition(d, k1 + 1, 1)[:, :k1 + 1]
        near[i:i + 512] = np.take_along_axis(o, np.argsort(np.take_along_axis(d, o, 1), 1), 1)

    def mutual(i, k): return near[i, :k][(near[near[i, :k], :k] == i).any(1)]
    who, vals, half = [], [], round(k1 / 2) + 1
    for i in range(n):
        a = mutual(i, k1 + 1); more = [a]
        for c in a:
            b = mutual(c, half)
            if len(np.intersect1d(b, a)) > 2 / 3 * len(b): more.append(b)
        a = np.unique(np.concatenate(more))
        w = np.exp(-(2 - 2 * x[a] @ x[i]) / far[i])
        who.append(a); vals.append(w / w.sum())
    V = sparse.csr_matrix((np.concatenate(vals), np.concatenate(who), np.cumsum([0] + [len(a) for a in who])), (n, n))
    V = sparse.csr_matrix((np.full(n * k2, 1 / k2, np.float32), near[:, :k2].ravel(), np.arange(0, n * k2 + 1, k2)), (n, n)) @ V
    column, out = V.tocsc(), np.empty((len(q), len(g)), np.float32)
    for i in range(len(q)):
        shared = np.zeros(n, np.float32)
        for p in range(V.indptr[i], V.indptr[i + 1]):
            s = slice(column.indptr[V.indices[p]], column.indptr[V.indices[p] + 1])
            shared[column.indices[s]] += np.minimum(V.data[p], column.data[s])
        shared = shared[len(q):]
        out[i] = (1 - keep) * (1 - shared / (2 - shared)) + keep * (2 - 2 * x[len(q):] @ x[i]) / far[i]
    return out


if __name__ == "__main__":
    d, f = sys.argv[1] if len(sys.argv) > 1 else "data", sys.argv[2] if len(sys.argv) > 2 else "f"
    q, g = np.load(f"{d}/market_query.npz"), np.load(f"{d}/market_bounding_box_test.npz")
    (qp, qc), (gp, gc) = ids(q["n"]), ids(g["n"]); keep = gp != -1       # junk boxes take no part
    far = rerank(q[f], g[f][keep])
    ranks, aps = [], []
    for r, p, c in zip(far, qp, qc):
        order = np.argsort(r, kind="stable"); order = order[~((gp[keep][order] == p) & (gc[keep][order] == c))]
        at = np.flatnonzero(gp[keep][order] == p)
        if len(at): ranks.append(at[0]); aps.append(((np.arange(len(at)) + 1) / (at + 1)).mean())
    print({"queries": len(ranks), "mAP": round(float(np.mean(aps)), 4), "rank-1": round(float((np.array(ranks) < 1).mean()), 4)})
