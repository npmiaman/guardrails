"""The tracker for a camera without a map, on simulated people."""
import numpy as np

from guardrails.tracker import Tracker
from test_site import look

CAL = {"person": (24.9, -15.85), "vehicle": (12.0, -7.0)}


def walk(seed, crowd=20, fps=2, seconds=10, same=0.8):
    """People crossing a square in all directions, seen by one camera. Share of sightings with the number first given."""
    rng, tracker = np.random.default_rng(seed), Tracker(CAL)
    start, heading = rng.uniform(13, 27, (crowd, 2)), rng.uniform(0, 2 * np.pi, crowd)     # stays 0 to 40 m away
    speed = 1.3 * np.c_[np.cos(heading), np.sin(heading)]
    looks, first, kept = [look(rng) for _ in range(crowd)], {}, []
    for i in range(seconds * fps):
        t = i / fps
        x, y = (start + speed * t).T
        tall = 120 + 10 * y                                  # nearer, lower and bigger
        foot = 300 + 40 * y
        dets = [{"kind": "person", "conf": 0.8, "emb": look(rng, looks[p], same), "ground": None,
                 "box": tuple(np.array([100 * x[p] - tall[p] / 6, foot[p] - tall[p], 100 * x[p] + tall[p] / 6, foot[p]]) + rng.normal(0, 3, 4))}
                for p in range(crowd)]
        for p, tid in enumerate(tracker.update(t, dets)):
            first.setdefault(p, tid)
            kept.append(tid == first[p])
    return np.mean(kept)


def test_people_crossing_in_one_camera_keep_their_numbers():
    scores = [walk(s) for s in range(6)]
    assert np.mean(scores) > 0.9, scores


def test_people_who_look_alike_keep_their_numbers():
    """Weak looks (alike clothes, uniforms) must not stop a number from being kept. At 0.4 per m^2 for somebody new, as fitted
    on WILDTRACK, only 46% of sightings kept it here."""
    scores = [walk(s, 30, same=0.6) for s in range(4)]
    assert np.mean(scores) > 0.85, scores
