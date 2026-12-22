"""The UCF-Crime scorer (train/ucf_bench_score.py), on made-up input."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train"))
import ucf_bench_score as S


def test_auc_counts_ties_as_half():
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 400).astype(bool), rng.integers(0, 20, 400) / 20
    pairs = s[y][:, None] - s[~y][None]
    assert S.auc(y, s) == pytest.approx(((pairs > 0) + (pairs == 0) / 2).mean(), abs=1e-12)
    assert S.auc(y, np.zeros(400)) == 0.5


def test_annotation_frames_are_one_based_and_inclusive():
    assert np.flatnonzero(S.frame_labels(10, [(3, 5), (-1, -1)])).tolist() == [2, 3, 4]


def test_final_score_covers_every_frame_and_needs_all_videos(monkeypatch):
    ann = {f"Crime{i}": [(33, 64), (-1, -1)] for i in range(140)} | {f"Normal{i}": [(-1, -1), (-1, -1)] for i in range(150)}
    monkeypatch.setattr(S, "annotations", lambda: ann)
    frames = {v: 100 for v in ann}                       # 4 units, the last one of only 4 frames
    exact = {v: np.array([0, 1, 0, 0]) if "Crime" in v else np.zeros(4) for v in ann}
    r = S.final_auc(exact, frames)
    assert (r["auc"], r["auc_anomalous_videos_only"], r["frames"], r["anomalous_frames"]) == (1, 1, 29000, 140 * 32)
    video_only = {v: np.full(4, float("Crime" in v)) for v in ann}      # knows which video, not when
    r = S.final_auc(video_only, frames)
    assert r["auc"] > 0.8 and r["auc_anomalous_videos_only"] == 0.5
    with pytest.raises(AssertionError):
        S.final_auc({v: exact[v] for v in list(ann)[1:]}, frames)
