import numpy as np
import pytest

from guardrails.mesh import HORIZON, SETTLE, Mesh, Transit, build_graph
from guardrails.rules import Rules

# Four cameras in a line, about 98 m apart: A - B - C - D
CAMS = [{"id": i, "lat": 28.60, "lon": 77.20 + n * 0.001} for n, i in enumerate("ABCD")]
GRAPH = build_graph(CAMS, k=1, max_link_m=150, links=[["B", "C", 98], ["C", "D", 98]])
ME, OTHER = np.array([1.0, 0.0]), np.array([0.3, 0.954])


@pytest.fixture
def m():
    mesh = Mesh({k: Transit(GRAPH, GRAPH, k) for k in ("person", "vehicle")},
                {"person": (25, -16), "vehicle": (25, -16)})
    mesh.start = -600
    return mesh


def mark(m, kind="person"):
    return m.open_case("A", 1, kind, 0, 0, ME, "test")


def test_follows_target_along_neighbours(m):
    case = mark(m)
    m.observe("B", 7, "person", 40, 45, OTHER)
    assert m.observe("B", 2, "person", 70, 75, ME) == case.id
    assert m.observe("C", 3, "person", 145, 150, ME) == case.id
    assert [h["cam"] for h in case.trail] == ["A", "B", "C"]


def test_impossible_arrival_is_not_followed(m):
    case = mark(m)
    m.observe("D", 2, "person", 3, 5, ME)     # 294 m in 3 s
    assert len(case.trail) == 1


def test_two_lookalikes_at_once_wait_for_a_human(m):
    case = mark(m)
    # first one arrives too briefly to be certain, then its double is visible at the same time
    m.auto = 2
    m.observe("B", 2, "person", 70, 75, ME)
    m.observe("B", 3, "person", 70, 75, ME)
    assert all(c["p"] < 0.6 for _, _, c in m.suggestions(case)) and len(m.suggestions(case)) == 2


def test_vehicle_only_suggested_until_calibrated(m):
    case = mark(m, "vehicle")
    m.observe("B", 2, "vehicle", 12, 14, ME)
    assert len(case.trail) == 1 and m.suggestions(case)[0][1] == 2
    m.accept(case.id, "B", 2, human=True)
    assert case.last["cam"] == "B"


def test_wrong_hop_rolls_back_and_is_not_repeated(m):
    case = mark(m)
    m.observe("B", 2, "person", 70, 75, ME)
    m.reject(case.id, "B", 2)
    m.observe("B", 2, "person", 70, 80, ME)
    assert [h["cam"] for h in case.trail] == ["A"]


def test_offline_camera_is_bridged(m):
    t = m.transit["person"]
    before = t.edges("A")["C"][0]
    t.set_offline({"B"})
    assert "B" not in t.edges("A") and t.edges("A")["C"][0] > 3 * before


def test_learns_real_travel_time(m):
    t = m.transit["person"]
    before = t.density("A", "B", 200)
    for _ in range(20):
        t.learn("A", "B", 200)      # a slow footpath the map does not know about
    assert t.density("A", "B", 200) > 5 * before


def test_gives_up(m):
    case = mark(m)
    m.tick(HORIZON + 1)
    assert case.status == "lost"


def test_rules():
    r = Rules([{"type": "wrong_way", "allowed": [1, 0]}])
    assert r.check(0, 1, "vehicle", (0.8, 0.5)) == []
    assert r.check(1, 1, "vehicle", (0.5, 0.5)) == ["wrong_way"]
    assert r.check(2, 1, "vehicle", (0.3, 0.5)) == []


def test_the_original_mark_never_changes(m):
    """The followed track slowly turns into someone else (two people swapped numbers). The case must stay
    tied to the person who was marked, or the stranger ends up as a perfect match."""
    case = mark(m)
    m.observe("A", 1, "person", 0, SETTLE, ME)
    for i in range(1, 11):
        look = (1 - i / 10) * ME + i / 10 * OTHER
        m.observe("A", 1, "person", 0, SETTLE + i, look / np.linalg.norm(look))
    assert case.last["emb"] @ OTHER > .99
    assert case.look(ME) > .6 and case.look(OTHER) < .7        # was .3 and 1.0


def test_a_mark_made_on_a_first_glimpse_improves_until_the_track_has_settled(m):
    glimpse = np.array([0.8, 0.6])
    case = m.open_case("A", 1, "person", 0, 1, glimpse, "test")
    m.observe("A", 1, "person", 0, SETTLE, ME)
    assert case.mark @ ME == 1
    m.observe("A", 1, "person", 0, SETTLE + 1, OTHER)
    assert case.mark @ ME == 1


def test_closing_a_lost_case_keeps_how_it_ended(m):
    case = mark(m)
    m.tick(HORIZON + 1)
    m.close(case.id)
    assert case.status == "lost" and [(e["action"], e.get("changed", True)) for e in m.events] == [("open", True), ("lost", True), ("close", False)]
