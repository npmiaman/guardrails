"""Words of a witness to fields. The Claude program is never called here: `run` stands in for it."""
import subprocess

import pytest

from guardrails import witness
from guardrails.witness import find, understand

PLACES = {"Vidyavihar Railway station": (19.0795, 72.8971), "Ghatkopar Railway station": (19.0857, 72.9084),
          "Hill Police Station": (19.0751, 72.8990), "Church Road School": (19.0700, 72.8900), "Church Road Market": (19.0900, 72.8800)}
HERE = (19.0750, 72.8990)
NOTHING = {"mode": None, "heading": None, "towards": None, "minutes_ago": None}
said = lambda **a: lambda text: {**NOTHING, **a}


def test_fields_come_through():
    r = understand("on a bike, north-east, ten minutes ago", run=said(mode="bicycle", heading="NE", minutes_ago=10))
    assert (r["mode"], r["heading"], r["ago"], r["towards"]) == ("bicycle", 45, 600, None)


def test_what_was_not_said_stays_empty():
    assert not any(v is not None for v in understand("saw somebody", run=said()).values())


def test_a_place_becomes_a_direction_here_not_there():
    seen = []
    r = understand("towards the station", PLACES, HERE, run=lambda text: seen.append(text) or {**NOTHING, "towards": "station"})
    assert r["place"] == "Vidyavihar Railway station" and 325 < r["heading"] < 345
    assert seen == ["towards the station"]          # no place and no position goes along


def test_a_direction_that_was_said_goes_before_the_place():
    assert understand("x", PLACES, HERE, run=said(heading="S", towards="station"))["heading"] == 180


def test_a_place_that_could_be_two_is_not_guessed():
    r = understand("x", PLACES, HERE, run=said(towards="Church Road"))
    assert r["place"] is None and r["heading"] is None and r["towards"] == "Church Road"
    assert find("ghatkopar station", PLACES, HERE) == "Ghatkopar Railway station" and find("the", PLACES, HERE) is None


@pytest.mark.parametrize("bad", [{"mode": "helicopter"}, {"mode": ["walk"]}, {"heading": "UP"}, {"heading": 45}, {"minutes_ago": -5}, {"minutes_ago": float("nan")},
                                 {"minutes_ago": 1e9}, {"minutes_ago": True}, {"minutes_ago": "5"}, {"towards": 7}, {"towards": "  "}])
def test_answers_that_make_no_sense_are_dropped(bad):
    assert not any(v is not None for v in understand("x", PLACES, HERE, run=said(**bad)).values())


def test_nothing_is_sent_when_it_is_empty_or_too_long():
    for text in ("", "  \n ", "x" * 601):
        with pytest.raises(ValueError):
            understand(text, run=lambda text: pytest.fail("was sent"))


def test_the_words_never_reach_the_command_line(monkeypatch):
    """They are a stranger's words, and on Windows a command line would run part of them."""
    calls = []
    def run(command, **how):
        calls.append((command, how))
        return subprocess.CompletedProcess(command, 0, '{"structured_output": {"mode": "walk"}}', "")
    monkeypatch.setattr(witness.shutil, "which", lambda name: "claude")
    monkeypatch.setattr(witness.subprocess, "run", run)
    assert understand("ran off & del x")["mode"] == "walk"
    (command, how), = calls
    assert "del x" not in " ".join(command) and how["input"] == "ran off & del x" and how["timeout"]
    assert command[command.index("--tools") + 1] == "" and {"--safe-mode", "--strict-mcp-config", "--no-session-persistence"} <= set(command)


def test_no_program_or_no_answer_is_said_plainly(monkeypatch):
    monkeypatch.setattr(witness.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        understand("x")
    monkeypatch.setattr(witness.shutil, "which", lambda name: "claude")
    monkeypatch.setattr(witness.subprocess, "run", lambda c, **k: subprocess.CompletedProcess(c, 1, "Please log in", ""))
    with pytest.raises(RuntimeError, match="logged in"):
        understand("x")
