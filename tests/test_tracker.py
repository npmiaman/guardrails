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


def test_people_and_vehicles_in_one_camera_each_keep_their_own_numbers():
    """Two paths in one tracker: people (`_people`) and vehicles (`_things`, with the dense-traffic changes). A person
    crossing between moving cars must not take a car's number or the other way round, and the vehicle path's check for
    far-apart pairs must only look at vehicle tracks (person tracks have no `pos`)."""
    tracker, fps, ids = Tracker(CAL), 2, {}
    for i in range(16):
        t = i / fps
        cars = [(100 + 200 * t + 300 * n, 430 + 30 * n, 100) for n in range(3)]           # a queue in two lanes
        dets = [{"kind": "vehicle", "conf": 0.8, "emb": None, "ground": None, "box": (x, y - h, x + 2.4 * h, y)} for x, y, h in cars]
        x = 700 + 15 * t                                                                  # walks across among them
        dets.append({"kind": "person", "conf": 0.8, "emb": None, "ground": None, "box": (x - 20, 300 + 20 * t, x + 20, 420 + 20 * t)})
        for n, tid in enumerate(tracker.update(t, dets)):
            ids.setdefault(n, set()).add(tid)
    assert all(len(v) == 1 for v in ids.values()), ids
    assert len(set.union(*ids.values())) == 4, ids
