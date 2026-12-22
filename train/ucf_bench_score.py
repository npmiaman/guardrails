"""Official UCF-Crime metric: ROC AUC over every frame of all 290 test videos pooled together.

A video is cut into units of UNIT consecutive original frames; frame f belongs to unit f // UNIT. So a unit score maps
back to exact frames with no resampling. The annotation file is test labels: only final_auc() below ever reads it.
usage: imported by the other ucf_bench scripts, not run by itself; checked by tests/test_ucf_score.py
"""
from pathlib import Path
import numpy as np
UNIT = 32
D, META = Path("data/crime/bench"), Path("data/crime/ucf_meta")
ANN = META / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"


def names(split):
    """The official list of videos. split: Train or Test"""
    return [l.strip().split("/")[-1] for l in open(META / f"Anomaly_{split}.txt") if l.strip()]


def auc(y, s):
    """Rank-based ROC AUC with ties counted as half."""
    y, s = np.asarray(y, bool), np.asarray(s, np.float64)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    p, n = int(y.sum()), int((~y).sum())
    return (rank[y].sum() - p * (p + 1) / 2) / (p * n)


def frame_labels(n, spans):
    g = np.zeros(n, bool)
    for a, b in spans:
        if a >= 0: g[max(a - 1, 0):b] = True         # 1-based, inclusive
    return g


def spread(scores, n):
    return np.repeat(scores, UNIT)[:n]


def annotations():
    out = {}
    for l in open(ANN):
        p = l.split()
        if p: out[p[0]] = [(int(p[2]), int(p[3])), (int(p[4]), int(p[5]))]
    return out


def final_auc(scores, frames):
    """scores: video -> one score per unit. frames: video -> number of decoded frames. Refuses a partial test set."""
    ann = annotations(); assert len(ann) == 290 and set(scores) == set(ann), f"{len(scores)} of 290 test videos"
    ys, ss, anom = [], [], []
    for v in sorted(ann):
        n = frames[v]; assert len(scores[v]) == -(-n // UNIT), v
        ys.append(frame_labels(n, ann[v])); ss.append(spread(np.asarray(scores[v]), n)); anom.append("Normal" not in v)
    y, s = np.concatenate(ys), np.concatenate(ss)
    ya = np.concatenate([a for a, k in zip(ys, anom) if k]); sa = np.concatenate([a for a, k in zip(ss, anom) if k])
    return {"auc": float(auc(y, s)), "auc_anomalous_videos_only": float(auc(ya, sa)), "videos": len(ann), "frames": len(y), "anomalous_frames": int(y.sum())}
