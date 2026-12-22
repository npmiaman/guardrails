import sys
import numpy as np
sys.path.insert(0, "eval")
from rerank import rerank


def plain(q, g, k1, k2, keep):
    """The method of Zhong et al. 2017 written out with whole tables, to check the version that saves memory."""
    x = np.concatenate([q, g]).astype(float); n = len(x)
    d = 2 - 2 * x @ x.T; d /= d.max(1, keepdims=True)
    order = d.argsort(1)
    def mutual(i, k): return [j for j in order[i, :k + 1] if i in order[j, :k + 1]]
    V = np.zeros((n, n))
    for i in range(n):
        own = mutual(i, k1); more = list(own)
        for j in own:
            near = mutual(j, round(k1 / 2))
            if len(set(near) & set(own)) > 2 / 3 * len(near): more += near
        more = sorted(set(more)); w = np.exp(-d[i, more]); V[i, more] = w / w.sum()
    V = np.stack([V[order[i, :k2]].mean(0) for i in range(n)])
    far = np.array([[1 - np.minimum(V[i], V[j]).sum() / np.maximum(V[i], V[j]).sum() for j in range(len(q), n)] for i in range(len(q))])
    return (1 - keep) * far + keep * d[:len(q), len(q):]


def test_the_version_that_saves_memory_gives_the_same_distances():
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(12, 16)); x = np.repeat(centres, 10, 0) + rng.normal(size=(120, 16)) * .7
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q, g = x[::6], np.delete(x, np.s_[::6], 0)
    assert np.abs(rerank(q, g, k1=8, k2=3) - plain(q, g, 8, 3, .3)).max() < 1e-4
