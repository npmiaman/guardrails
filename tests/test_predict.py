"""Where somebody may show up again. A small town: one long street west to east, with a side street north at every camera."""
import pytest

from guardrails.predict import Past, Roads, bearing, expect, metres, predict

M = 1 / 111_195         # degrees in a metre, at the equator
at = lambda east, north=0: (north * M, east * M)


def street(*points):
    return [x for p in points for x in (at(*p)[1], at(*p)[0])]


TOWN = Roads([street((-1000, 0), (1000, 0)), street((0, 0), (0, 1000))])
CAMS = {"start": at(0), "east": at(300), "far east": at(700), "west": at(-300), "north": at(0, 300)}


def ask(waited=0, speed=1.4, spread=.45, roads=TOWN, cams=CAMS, **more):
    r = predict(roads, cams, "start", waited, speed, spread, **more)
    return {c["id"]: c for c in r["cameras"]}, r


def test_distance():
    assert metres(at(0), at(300, 400)) == pytest.approx(500, rel=1e-3)
    assert bearing(at(0), at(10)) == pytest.approx(90) and bearing(at(0), at(0, -10)) == pytest.approx(180)


def test_everything_adds_up_to_one():
    for waited in (0, 100, 1000):
        cams, r = ask(waited)
        assert sum(c["p"] for c in cams.values()) + r["gone"] == pytest.approx(1)
        assert sum(w for *_, w in r["area"]) == pytest.approx(1)


def test_without_a_direction_all_ways_are_alike():
    cams, _ = ask()
    assert cams["east"]["p"] == pytest.approx(cams["west"]["p"], rel=.15) == pytest.approx(cams["north"]["p"], rel=.15)      # cameras sit on the nearest street point, up to 20 m off


def test_the_direction_they_left_in_counts():
    cams, _ = ask(heading=90)
    assert cams["east"]["p"] > 5 * cams["west"]["p"] and cams["west"]["p"] > 0


def test_a_camera_behind_another_comes_second():
    cams, _ = ask(heading=90)
    assert cams["east"]["p"] > 3 * cams["far east"]["p"]


def test_a_broken_camera_is_left_out_and_the_next_one_takes_its_place():
    before, after = ask(heading=90)[0], ask(heading=90, offline={"east"})[0]
    assert "east" not in after and after["far east"]["p"] > 3 * before["far east"]["p"]


def test_time_without_a_sighting_rules_out_the_near_cameras():
    """Five minutes at walking speed: the one 300 m away should have shown them."""
    before, after = ask(heading=90)[0], ask(300, heading=90)[0]
    share = lambda c: c["far east"]["p"] / c["east"]["p"]
    assert share(after) > 1.5 * share(before)


def test_the_longer_it_takes_the_likelier_that_they_stopped():
    gone = [ask(t)[1]["gone"] for t in (0, 300, 900, 1800)]
    assert gone == sorted(gone) and gone[-1] > .95 > .6 > gone[0]


def test_faster_means_sooner():
    slow, fast = ask()[0]["east"], ask(speed=8)[0]["east"]
    assert slow["from"] < 300 / 1.4 < slow["to"] and fast["to"] < slow["to"] / 4


def test_the_search_area_grows():
    def reach(waited):
        return sum(w * metres(at(0), (y, x)) for y, x, w in ask(waited)[1]["area"])
    assert 0 < reach(60) < reach(200) < reach(500)


def test_small_breaks_in_the_map_are_closed_and_big_ones_are_not():
    small, big = (Roads([street((-1000, 0), (300, 0)), street((300 + gap, 0), (1000, 0))]) for gap in (20, 80))
    assert "far east" in ask(roads=small)[0] and "far east" not in ask(roads=big)[0]


def test_drivers_stay_off_footpaths():
    town = Roads([street((-1000, 0), (1000, 0)), street((0, 0), (0, 1000))], [2, 0])
    walk, drive = ask(roads=town)[0], ask(roads=town, speed=8, driving=True)[0]
    assert walk["north"]["p"] > .1 and "north" not in drive


def test_somewhere_without_streets_gives_no_answer():
    assert predict(TOWN, CAMS, at(50_000), 0, 1.4, .45) is None


def test_a_camera_far_from_any_street_is_not_guessed_at():
    assert "field" not in ask(cams={**CAMS, "field": at(500, 500)})[0]


def test_starts_from_a_place_without_a_camera_too():
    r = predict(TOWN, CAMS, at(500), 0, 1.4, .45, heading=90)
    assert r["cameras"][0]["id"] == "far east"


def test_average_speed_and_direction_come_from_the_last_two_sightings():
    r = expect(TOWN, CAMS, [("start", 0), ("east", 100)], 0, "vehicle")
    assert r["measured"] == pytest.approx(3, rel=.1) and r["believed"] and 3 < r["speed"] < 8
    assert r["heading"] == pytest.approx(90, abs=2) and r["cameras"][0]["id"] == "far east"
    assert len(r["trail"]) == 1


def test_an_impossible_speed_is_not_believed():
    r = expect(TOWN, CAMS, [("start", 0), ("east", 5)], 0, "walk")
    assert r["measured"] > 50 and not r["believed"] and r["speed"] == 1.4


def test_what_a_witness_saw_goes_before_the_guess():
    r = expect(TOWN, CAMS, [("start", 0), ("east", 200)], 0, "walk", heading=270)
    assert r["heading"] == 270 and r["cameras"][0]["id"] in ("start", "west")


def test_one_sighting_is_enough():
    r = expect(TOWN, CAMS, [("start", 0)], 60, "walk")
    assert r["measured"] is None and r["trail"] == [] and r["cameras"]


def test_seen_twice_at_the_same_camera():
    r = expect(TOWN, CAMS, [("start", 0), ("start", 60)], 0, "walk")
    assert r["measured"] is None and r["cameras"]


def chances(trips=(), seen=(("start", 0),), waited=0, cams=CAMS, **more):
    r = expect(TOWN, cams, list(seen), waited, "walk", past=Past(trips), **more)
    return {c["id"]: c["p"] for c in r["cameras"]}, r


def test_goes_where_others_went():
    """The map puts the far camera last. Every confirmed trip there moves it up, and five put it first."""
    p = [chances([("walk", "start", "far east", 500)] * n)[0] for n in (0, 1, 5)]
    assert min(p[0], key=p[0].get) == "far east" and p[0]["far east"] < p[1]["far east"] < p[2]["far east"]
    assert max(p[2], key=p[2].get) == "far east"


def test_the_watch_list_is_as_long_as_it_has_to_be():
    """Short when others all went one way, longer when nothing is known."""
    unsure, sure = chances()[1], chances([("walk", "start", "east", 200, 90)] * 20, heading=90)[1]
    assert 1 <= sure["watch"] < unsure["watch"] <= len(unsure["cameras"])
    held = sum(c["p"] for c in unsure["cameras"][:unsure["watch"]]) / (1 - unsure["gone"])
    assert held >= .9


def test_every_signal_has_a_weight():
    from guardrails.predict import MODES, _weights, signals
    for mode in MODES:
        ids, rows, far, again = signals(TOWN, CAMS, "start", None, mode, 90, Past())
        w = _weights()["modes"][mode]
        assert rows.shape == (len(ids), len(w["weights"])) == (len(ids), len(w["mean"])) == (len(ids), len(w["spread"])) and min(w["spread"]) > 0
        assert .5 < w["enough"] < 1 and .5 < w["enough_without_trips"] < 1 and set(far) == set(ids) and 0 < again < 1


def test_with_past_trips_it_still_adds_up_to_one():
    past = Past([("walk", "start", "north", 200)] * 3)
    for waited in (0, 100, 1000):
        r = expect(TOWN, CAMS, [("start", 0)], waited, "walk", past=past)
        assert sum(c["p"] for c in r["cameras"]) + r["gone"] == pytest.approx(1)


def test_trips_in_another_direction_or_by_another_way_of_travelling_count_less():
    north = lambda heading, mode="walk": chances([(mode, "start", "north", 200, 0)] * 4, heading=heading)[0]["north"] / chances(heading=heading)[0]["north"]
    assert north(0, "vehicle") == pytest.approx(1)
    more = lambda h: chances([("walk", "start", "north", 200, h)] * 4)[0]["north"]
    assert chances([("walk", "start", "north", 200, 45)] * 4, heading=45)[0]["north"] > chances([("walk", "start", "north", 200, 225)] * 4, heading=45)[0]["north"]
    assert more(None) > chances()[0]["north"]


def test_a_camera_that_should_have_shown_them_by_now_loses_its_past_too():
    past = Past([("walk", "start", "north", 200)] * 5)
    p = lambda waited: {c["id"]: c["p"] for c in expect(TOWN, CAMS, [("start", 0)], waited, "walk", past=past)["cameras"]}["north"]
    assert p(2000) < p(0) / 5


def test_past_trips_to_a_camera_that_is_off_or_gone_are_left_out():
    past = Past([("walk", "start", "north", 200)] * 5 + [("walk", "start", "taken down", 200)] * 5)
    ids = {c["id"] for c in expect(TOWN, CAMS, [("start", 0)], 0, "walk", past=past, offline={"north"})["cameras"]}
    assert not ids & {"north", "taken down"}


def test_a_camera_beyond_the_map_can_be_learned():
    cams = {**CAMS, "field": at(500, 500)}
    p, r = chances([("walk", "start", "field", 600)] * 5, cams=cams)
    c = {c["id"]: c for c in r["cameras"]}["field"]
    assert p["field"] > 5 * chances(cams=cams)[0]["field"] and c["from"] < 600 < c["to"]
