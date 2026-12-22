"""The check without labels. A made-up tape stands in for the film, so no models are needed."""
import json
from collections import defaultdict

import numpy as np
import pytest
from fastapi.testclient import TestClient

import check_footage
from guardrails import footage as F

SIZE = [1920, 1080]


def look(n):
    v = np.zeros(16, np.float32)
    v[n] = 1
    return v


def tape(tracks, mapped=(), cams="AB", kind="person", **info):
    """tracks: (cam, number, first, last, look)"""
    seen, told = [], []
    for cam, i, first, last, e in tracks:
        for t in np.arange(first, last + .01, .5):
            seen.append((cam, i, kind, float(t), [900, 300, 1000, 600], e, None))
            told.append((cam, i, kind, float(first), float(t), e))
    told.sort(key=lambda s: s[4])
    facts = {"cameras": [{"id": c, "size": SIZE, "fps": 25, "length": 60, "mapped": c in mapped, "people": 100, "big": 100, "light": 120} for c in cams],
             "graph": {a: {b: 30.0 for b in cams if b != a} for a in cams}, "seconds": 60, "step": .5, "faults": [], "guessed": False, **info}
    return F.Tape(facts, seen, told, defaultdict(dict), {(c, i): [[f, f"{c}{i}.jpg"]] for c, i, f, *_ in tracks})


def answered(*questions):
    """[(did, together, picked)] with two options B1 and B2 -> the score"""
    ask = [{"mark": ["A", n], "options": [["B", 1], ["B", 2]], "did": did, "together": together} for n, (did, together, _) in enumerate(questions)]
    return F.result(ask, {str(n): picked for n, (_, _, picked) in enumerate(questions)})


def test_a_folder_of_videos_is_enough(tmp_path):
    for name in ("gate.mp4", "yard.avi", "notes.txt"):
        (tmp_path / name).write_bytes(b"")
    made = json.loads(F.config_for(tmp_path).read_text(encoding="utf-8"))
    assert [c["id"] for c in made["cameras"]] == ["gate", "yard"] and made["guessed"]


def test_your_own_camera_file_is_left_alone(tmp_path):
    (tmp_path / "cameras.json").write_text("{}")
    assert F.config_for(tmp_path).read_text() == "{}"


def test_one_video_is_refused(tmp_path):
    (tmp_path / "gate.mp4").write_bytes(b"")
    with pytest.raises(SystemExit):
        F.config_for(tmp_path)


def test_a_saved_run_comes_back_the_same(tmp_path):
    before = tape([("A", 1, 0, 5, look(0)), ("B", 2, 30, 35, look(0))])
    before.save(tmp_path / "tape.npz")
    after = F.Tape.load(tmp_path / "tape.npz")
    assert after.tracks.keys() == before.tracks.keys() and after.graph == before.graph and after.pictures == before.pictures
    assert F.follow(after, ("A", 1)) == F.follow(before, ("A", 1))


def test_the_same_clothes_down_the_road_are_noticed_and_others_are_not():
    did = F.follow(tape([("A", 1, 0, 5, look(0)), ("B", 2, 26, 32, look(0)), ("B", 3, 26, 32, look(1))]), ("A", 1))
    assert ("B", 2) in did and ("B", 3) not in did


def test_the_score_counts_people_not_pictures():
    r = answered(([["B", 1, "followed", .95, None], ["B", 2, "followed", .95, None]], [], [0]), ([["B", 1, "followed", .95, None]], [], [0]))
    assert (r["followed"]["right"], r["followed"]["of"], r["followed"]["people"]) == (2, 3, 2)


def test_cannot_tell_is_left_out_and_nobody_is_not():
    r = answered(([["B", 1, "followed", .95, None]], [], None), ([["B", 1, "followed", .95, None]], [], []))
    assert r["answered"] == 1 and (r["followed"]["right"], r["followed"]["of"]) == (0, 1)


def test_a_perfect_score_from_few_people_is_not_called_certain():
    low, high = F.margin(1, 10)
    assert low < .75 and high == pytest.approx(1)
    low, high = F.margin(0, 20)
    assert low == 0 and .1 < high < .2


def test_warns_when_two_cameras_show_the_same_place():
    r = answered(([], [0], [0]), ([], [0], [0, 1]))
    assert r["together"] == [["A", "B", 2]] and any("same place" in line for line in F.verdict(r))


def test_two_people_in_different_pairs_are_enough_and_one_is_not():
    ask = [{"mark": ["A", 1], "options": [["B", 1], ["C", 1]], "did": [], "together": [0, 1]}]
    warned = lambda picked: any("same place" in line for line in F.verdict(F.result(ask, {"0": picked})))
    assert warned([0, 1]) and not warned([0])


def test_no_such_warning_when_you_did_not_pick_them():
    r = answered(([], [0], []), ([], [0], [1]))
    assert r["together"] == [] and not any("same place" in line for line in F.verdict(r))


def test_only_unmapped_cameras_can_be_at_the_same_moment_by_mistake():
    people = [("A", 1, 0, 10, look(0)), ("B", 2, 2, 12, look(0)), ("B", 3, 40, 50, look(0))]
    q = next(q for q in F.questions(tape(people)) if q["mark"] == ["A", 1])
    assert [q["options"][i] for i in q["together"]] == [["B", 2]]
    assert not any(q["together"] for q in F.questions(tape(people, mapped="AB")))


def test_wrong_follows_with_a_lookalike_in_view_are_named():
    r = answered(([["B", 1, "followed", .95, -1.0]], [], [1]))
    assert r["lookalikes"] == [0, 1] and any("even more like" in line for line in F.verdict(r))


def test_its_own_links_are_not_picked_by_looks(monkeypatch):
    """Showing only its best looking links made it seem right far more often than it was."""
    links = [("B", n) for n in range(1, 13)]
    people = tape([("A", 99, 0, 5, look(0)), *((*k, 26, 32, look(0) + .02 * k[1] * look(1)) for k in links)])
    monkeypatch.setattr(F, "follow", lambda *_: {k: ("asked", .5) for k in links})
    shown = set()
    for seed in range(30):
        shown |= {tuple(o) for q in F.questions(people, seed=seed) if q["mark"] == ["A", 99] for o in q["options"]}
    assert shown == set(links)


@pytest.fixture
def page(tmp_path):
    people = tape([("A", 1, 0, 5, look(0)), ("B", 2, 26, 32, look(0))])
    ask = F.questions(people)
    (tmp_path / "pictures").mkdir()
    (tmp_path / "pictures" / "A1.jpg").write_bytes(b"jpeg")
    (tmp_path / "secret.txt").write_text("x")
    return TestClient(check_footage.make_app(tmp_path, ask, people), base_url="http://127.0.0.1:8020"), tmp_path


def test_the_page_does_not_give_away_what_the_system_thought(page):
    assert set(page[0].get("/questions").json()["questions"][0]) == {"kind", "mark", "options"}


def test_answers_are_kept(page):
    client, folder = page
    assert client.post("/answer/0", json=[0]).status_code == 200
    assert json.loads((folder / "answers.json").read_text()) == {"0": [0]}
    assert client.get("/result").json()["answered"] == 1


@pytest.mark.parametrize("n, body", [(99, [0]), (0, [50]), (0, "x"), (0, [True])])
def test_nonsense_answers_are_refused(page, n, body):
    assert page[0].post(f"/answer/{n}", json=body).status_code == 422


def test_other_websites_cannot_use_the_page(page):
    client, _ = page
    assert client.post("/answer/0", json=[0], headers={"origin": "http://evil.example"}).status_code == 403
    assert client.get("/questions", headers={"host": "evil.example"}).status_code == 400


def test_only_its_own_pictures_are_served(page):
    client, _ = page
    assert client.get("/picture/A1.jpg").status_code == 200
    assert client.get("/picture/secret.txt").status_code == 404 and client.get("/picture/..%2Fsecret.txt").status_code == 404


def test_goes_looking_for_people_it_followed_by_itself(monkeypatch):
    people = tape([("A", n, 0, 5, look(n % 16)) for n in range(1, 41)] + [("B", 1, 26, 32, look(0))])
    monkeypatch.setattr(F, "follow", lambda _, mark: {("B", 1): ("followed", .95)} if mark in {("A", 7), ("A", 9)} else
                        {("B", 99): ("followed", .95)} if mark == ("A", 20) else {})      # B 99 has no picture to show
    ask = F.questions(people, people=3)
    assert {("A", 7), ("A", 9)} <= {tuple(q["mark"]) for q in ask} and len(ask) == 5 - len({('A', 7), ('A', 9)} & {tuple(q["mark"]) for q in ask[:3]})
    assert not any(q["extra"] for q in ask[:3]) and all(q["extra"] for q in ask[3:])


def test_the_people_it_went_looking_for_do_not_count_as_noticed_again():
    ask = [{"mark": ["A", 1], "extra": True, "options": [["B", 1]], "did": [["B", 1, "followed", .95, None]], "together": []}]
    r = F.result(ask, {"0": [0]})
    assert r["followed"]["right"] == 1 and r["found"]["of"] == 0


def test_vehicles_are_asked_about_and_scored_on_their_own():
    cars = tape([("A", 1, 0, 5, look(0)), ("B", 2, 8, 14, look(0)), ("B", 3, 8, 14, look(1))], kind="vehicle")
    ask = F.everything(cars)
    n, q = next((n, q) for n, q in enumerate(ask) if q.get("mark") == ["A", 1])
    did = {tuple(d[:2]): d[2] for d in q["did"]}
    assert q["kind"] == "vehicle" and did[("B", 2)] == "asked" and "followed" not in did.values()      # never followed by itself
    r = F.result(ask, {str(n): [q["options"].index(["B", 2])]})
    assert r["answered"] == 0 and r["vehicle"]["asked"]["right"] == 1 and "vehicles" in check_footage.report(cars, r)


def test_a_number_that_moves_to_somebody_else_is_counted():
    """On MEVA one number went on to another person at a door, and the check did not notice."""
    ask = [{"type": "one", "kind": "person", "track": ["A", n]} for n in range(12)]
    r = F.result(ask, {str(n): [3] if n < 6 else None if n == 11 else [] for n in range(12)})
    assert (r["one"]["person"]["right"], r["one"]["person"]["of"]) == (5, 11) and r["one"]["vehicle"]["of"] == 0
    assert any("6 of 11 numbers moved from one person" in line for line in F.verdict(r))


def test_somebody_it_never_saw_is_counted():
    """On MEVA a silver car never got a box, and the check could not notice."""
    boxes = [["vehicle", 0, 0, 9, 9], ["vehicle", 1, 1, 9, 9], ["person", 5, 5, 6, 9]]
    ask = [{"type": "missed", "cam": "A", "t": 1, "picture": "x", "size": SIZE, "boxes": boxes}]
    r = F.result(ask, {"0": [[.5, .5, "vehicle"], [.6, .5, "vehicle"], [.7, .5, "vehicle"], ["box", 1]]})
    v = r["missed"]["vehicle"]
    assert (v["found"], v["of"], v["wrong"]) == (1, 4, 1) and r["missed"]["person"]["share"] == 1
    assert any(line.startswith("A: it missed more vehicles") for line in F.verdict(r))


def test_only_long_tracks_and_whole_pictures_are_shown_on_their_own():
    t = tape([("A", 1, 0, 3, look(0)), ("A", 2, 0, 9, look(1))], stills=[["A", 2.0, "still_0.jpg"]])
    t.pictures = {k: v * 2 for k, v in t.pictures.items()}
    ask = F.everything(t)
    assert [q["track"] for q in ask if q.get("type") == "one"] == [["A", 2]]
    still = next(q for q in ask if q.get("type") == "missed")
    assert still["size"] == SIZE and len(still["boxes"]) == 2 and still["boxes"][0][0] == "person"


@pytest.mark.parametrize("answer, ok", [([[.1, .2, "person"]], 200), ([["box", 0]], 200), (None, 200), ([], 200), ([["box", 5]], 422), ([[.1, 2, "person"]], 422),
                                        ([[.1, .2, "dog"]], 422), ([[.1, .2]], 422), ([3], 422), ([["box", True]], 422), ([[]], 422)])
def test_marks_on_a_whole_picture_are_checked(tmp_path, answer, ok):
    t = tape([("A", 1, 0, 9, look(0))], stills=[["A", 2.0, "still_0.jpg"]])
    (tmp_path / "pictures").mkdir()
    (tmp_path / "pictures" / "still_0.jpg").write_bytes(b"jpeg")
    ask = [q for q in F.everything(t) if q.get("type") == "missed"]
    client = TestClient(check_footage.make_app(tmp_path, ask, t), base_url="http://127.0.0.1:8020")
    assert client.post("/answer/0", content=json.dumps(answer)).status_code == ok
    assert client.get("/result").status_code == 200 and client.get("/picture/still_0.jpg").status_code == 200


def test_pictures_are_kept_for_the_whole_film(tmp_path, monkeypatch):
    """Whole pictures from the start, the middle and the end, with the boxes of that moment."""
    from guardrails import engine
    shown = np.full((200, 300, 3), 90, np.uint8)
    class Clip:
        def __init__(self, id): self.id, self.fps, self.done, self.cap, self.ground = id, 25, False, self, type("G", (), {"H": None})
        def get(self, _): return 25 * 30
    class Small:
        def __init__(self, *_, **__):
            self.cameras, self.t, self.step_s, self.graph, self.faults, self.mesh = {"A": Clip("A")}, 0.0, .5, {"A": {}}, {}, type("M", (), {})()
            self.detector = self.embed = type("L", (), {"load": lambda s: None})()
            self._place = lambda cam, frame, raw: [{"id": 1, "kind": "vehicle", "box": raw[0][2], "emb": None, "ground": None, "crop": frame[10:90, 10:150]}]
            self._process = lambda *_: None
        def step(self): self._process(self.cameras["A"], shown, self._place(self.cameras["A"], shown, [("vehicle", .9, [10, 10, 150, 90])]))
    monkeypatch.setattr(engine, "Engine", Small)
    (tmp_path / "cameras.json").write_text("{}")
    t = F.record(tmp_path / "cameras.json", tmp_path / "check", say=lambda *_: None)
    assert [round(s[1]) for s in t.info["stills"]] == [5, 15, 25] and t.info["cameras"][0]["vehicles"] == 60
    stills = [q for q in F.everything(t) if q.get("type") == "missed"]
    assert [q["boxes"] for q in stills] == [[["vehicle", 10, 10, 150, 90]]] * 3
