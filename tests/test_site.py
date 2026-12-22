"""One tracker across calibrated cameras, on simulated people."""
import numpy as np

from guardrails.mesh import Mesh, Transit
from guardrails.site import Site
from guardrails.tracker import Tracker

CAL = {"person": (24.9, -15.85), "vehicle": (12.0, -7.0)}


def look(rng, base=None, same=0.8):
    v = rng.normal(size=64)
    v /= np.linalg.norm(v)
    if base is None:
        return v
    v -= (v @ base) * base
    return same ** 0.5 * base + (1 - same) ** 0.5 * v / np.linalg.norm(v)      # two looks: similarity ~ same


def follow(rng, path, fps, crowd=0, cams=("A", "B"), hidden=lambda i, cam: False):
    """Ids given to one person moving along path(t) through a standing crowd."""
    site, me = Site(CAL), look(rng)
    others = [(rng.uniform(-10, 10, 2), look(rng)) for _ in range(crowd)]
    ids = []
    for i in range(int(8 * fps)):
        views = {}
        for cam in cams:
            people = [(np.array(path(i / fps)), me)] * (not hidden(i, cam)) + others
            views[cam] = [{"kind": "person", "conf": 0.8, "emb": look(rng, e), "ground": (*(p + rng.normal(0, 0.25, 2)), 0.3)}
                          for p, e in people]
        site.update(i / fps, views)
        ids += [views[c][0]["id"] for c in cams if not hidden(i, c)]
    return ids


def kept(ids):
    return np.mean([i == ids[0] for i in ids])


def test_runner_through_a_crowd_keeps_one_id():
    for fps in (2, 3, 5):
        scores = [kept(follow(np.random.default_rng(s), lambda t: (-9 + 1.4 * min(t, 2) + 5 * max(t - 2, 0) * (t < 5) + 15 * (t >= 5), 0),
                              fps, crowd=25)) for s in range(12)]
        assert np.mean(scores) > 0.9, (fps, scores)


def test_person_hidden_from_one_camera_is_held_by_the_other():
    ids = follow(np.random.default_rng(1), lambda t: (t, 0), 5, crowd=15, hidden=lambda i, c: c == "A" and 10 < i < 30)
    assert kept(ids) > 0.95


def site_case():
    m = Mesh({"person": Transit("ABC", {}, "person")}, CAL, site="ABC")
    e = np.eye(4)[0]
    case = m.open_case("A", 5, "person", 0, 1, e, "test")
    for cam in "BC":
        assert m.observe(cam, 5, "person", 0, 1, e) == case.id
    return m, case, e


def test_wrong_on_a_shared_track_stays_wrong():
    m, case, e = site_case()
    m.reject(case.id, "B", 5)
    m.observe("C", 5, "person", 0, 2, e)
    assert [h["cam"] for h in case.trail] == ["A"]


def test_closed_case_stays_closed_and_frees_the_person():
    m, case, e = site_case()
    m.close(case.id)
    m.reject(case.id, "B", 5)
    assert case.status == "closed"
    again = m.open_case("A", 5, "person", 0, 3, e, "test")
    assert again is not case and m.observe("B", 5, "person", 0, 3, e) == again.id
    assert m.open_case("C", 5, "person", 0, 3, e, "test") is again


def test_cars_in_a_dense_flow_keep_their_numbers():
    """Two lanes of slow, close cars, 5 frames a second, with the detector missing some. No looks: vehicles are tracked on movement."""
    rng, tracker, true = np.random.default_rng(0), Tracker({"vehicle": (12.0, -7.0)}), {}
    for f in range(60):
        cars = [(lane, i, 60 * (i * 5 - 40 + (6 if lane else 3) * f / 5), 300 + 90 * lane) for lane in (0, 1) for i in range(12)]
        seen = [(lane, i, x, y) for lane, i, x, y in cars if 0 < x < 1900 and rng.random() > 0.15]
        dets = [{"kind": "vehicle", "conf": 0.8, "emb": None, "ground": None, "box": (x + dx, y - 96 + dy, x + 220 + dx, y + dy)}
                for (_, _, x, y), (dx, dy) in zip(seen, rng.normal(0, 3, (len(seen), 2)))]
        for (lane, i, *_), tid in zip(seen, tracker.update(f / 5, dets)):
            true.setdefault((lane, i), []).append(tid)
    kept = sum(max(ids.count(t) for t in set(ids)) for ids in true.values()) / sum(map(len, true.values()))
    assert kept > 0.9


def drive(paths, fps, sd, seconds=8, cams=("A", "B")):
    """Numbers given to vehicles moving along paths(t), not looked at yet (looks come later, from the side)."""
    rng, site = np.random.default_rng(0), Site(CAL)
    ids = [[] for _ in paths]
    for i in range(int(seconds * fps)):
        views = {cam: [{"kind": "vehicle", "conf": 0.8, "emb": None, "ground": (*(np.array(p(i / fps)) + rng.normal(0, sd / 2, 2)), sd)} for p in paths]
                 for cam in cams}
        site.update(i / fps, views)
        for cam in cams:
            for n, d in enumerate(views[cam]):
                ids[n].append(d["id"])
    return ids


def test_vehicles_keep_their_number_before_their_look_is_known():
    """A parked van on the demo clips (2 pictures a second) got a new number at every picture."""
    for fps, sd in ((2, 0.5), (5, 0.5), (5, 1.5)):
        for path in (lambda t: (5, 5), lambda t: (-40 + 12 * t, 0)):
            assert kept(drive([path], fps, sd)[0]) == 1, (fps, sd)


def test_vehicles_side_by_side_stay_apart():
    parked = drive([lambda t: (0, 0), lambda t: (3, 0), lambda t: (6, 0)], 5, 0.5)
    assert all(kept(ids) == 1 for ids in parked) and len({ids[0] for ids in parked}) == 3
    passing = drive([lambda t: (-40 + 10 * t, 0), lambda t: (40 - 10 * t, 4)], 5, 0.5)
    assert all(kept(ids) == 1 for ids in passing) and passing[0][0] != passing[1][0]


def test_a_short_box_keeps_its_own_feet():
    """Only a box cut off by the bottom of the picture has its feet worked out from the head. Worked out for boxes that just
    looked short, they were metres off on WILDTRACK, where the box's own feet were within 0.3 m."""
    from guardrails.site import Ground
    g = Ground({"homography": np.diag([0.01, 0.01, 1]).tolist()}, None)      # 1 px = 1 cm
    for y in np.linspace(300, 900, 60):
        g.learn([(100, y - 0.3 * y, 140, y)], 1080)         # people look 0.3 times as tall as their feet are low
    assert g.tall is not None
    assert abs(g.locate((100, 440, 140, 500), 1080)[1] - 5) < 0.01        # 60 px tall where 150 was expected: kept
    assert g.locate((100, 900, 140, 1080), 1080)[1] > 11                 # cut off: feet worked out below the picture


def numbers(tracker, frames, fps):
    """Numbers each vehicle gets from the camera tracker. frames: [[box or None for each vehicle]]."""
    ids = [[] for _ in frames[0]]
    for f, boxes in enumerate(frames):
        seen = [(n, b) for n, b in enumerate(boxes) if b is not None]
        dets = [{"kind": "vehicle", "conf": 0.8, "emb": None, "ground": None, "box": b} for _, b in seen]
        for (n, _), tid in zip(seen, tracker.update(f / fps, dets)):
            ids[n].append(tid)
    return ids


def car(x, y, h=100):
    return (x, y - h, x + 2.4 * h, y)


def test_a_car_that_stops_beside_a_moving_one_keeps_its_number():
    """Neighbouring lanes at 2 pictures a second; one lane stops. The two are close in metres, and judged on that alone
    they swapped numbers. How much a box overlaps where each track was heading tells them apart."""
    ids = numbers(Tracker(CAL), [[car(100 + 200 * min(t, 2), 400), car(50 + 200 * t, 430)] for t in np.arange(0, 6, 0.5)], 2)
    assert all(len(set(v)) == 1 for v in ids) and ids[0][0] != ids[1][0], ids


def test_a_car_that_stood_unseen_is_not_given_to_a_newcomer_beside_it():
    """A parked car hidden for 2 s, and another car stopping 2.5 m from it: the new one is new. Before, a vehicle's possible
    place grew with every second unseen, so the newcomer took the hidden car's number."""
    frames = [[car(500, 400), None]] * 6 + [[None, None]] * 10 + [[None, car(660, 400)]] * 3
    ids = numbers(Tracker(CAL), frames, 5)
    assert ids[1][0] != ids[0][0], ids
