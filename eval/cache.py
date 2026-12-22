"""Saved detections and tracks as plain numbers and JSON. Unlike a pickle, opening one cannot run code."""
import json
import os

import numpy as np


def _save(file, info, arrays):
    with open(str(file) + ".part", "wb") as f:      # a run that is cut short must not leave half a cache behind
        np.savez(f, info=np.array(json.dumps(info)), **arrays)
    os.replace(str(file) + ".part", file)


def _load(file):
    d = np.load(file, allow_pickle=False)
    return json.loads(str(d["info"])), d


def save_looks(file, dets, embs):
    """dets: per frame [(kind, confidence, box)]. embs: {(kind, crop shape, md5): look vector}."""
    kinds = {k: [key for key in embs if key[0] == k] for k in sorted({key[0] for key in embs})}
    _save(file, {"dets": [[[k, float(c), [int(v) for v in b]] for k, c, b in frame] for frame in dets],
                 "keys": {k: [[list(map(int, shape)), md5.hex()] for _, shape, md5 in keys] for k, keys in kinds.items()}},
          {k: np.stack([embs[key] for key in keys]) for k, keys in kinds.items()})


def load_looks(file):
    info, d = _load(file)
    return ([[(k, c, b) for k, c, b in frame] for frame in info["dets"]],
            {(k, tuple(shape), bytes.fromhex(md5)): v for k, keys in info["keys"].items() for (shape, md5), v in zip(keys, d[k])})


def save_log(file, log, graph, site):
    """log: what the mesh was told, [(cam, track, kind, first, t, look or None, {t: (x, y, sd)})]."""
    size = next((len(a[5]) for a in log if a[5] is not None), 0)
    _save(file, {"rows": [[a[0], int(a[1]), a[2], float(a[3]), float(a[4]), a[5] is not None,
                           [[float(t), *map(float, p)] for t, p in a[6].items()]] for a in log],
                 "graph": graph, "site": sorted(site)},
          {"looks": np.stack([np.zeros(size) if a[5] is None else a[5] for a in log])})


def load_log(file):
    info, d = _load(file)
    return ([(cam, track, kind, first, t, v if known else None, {q[0]: tuple(q[1:]) for q in path})
             for (cam, track, kind, first, t, known, path), v in zip(info["rows"], d["looks"])], info["graph"], set(info["site"]))
