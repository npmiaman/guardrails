import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from guardrails import calibration
from guardrails.engine import CALIBRATION, FORGET, MAX_ALERTS, Engine, with_secrets
from guardrails.incidents import Incidents
from helpers import LOOK, audit, engine, run

PERSON, CAR = ("person", .9, (100, 100, 200, 400)), ("vehicle", .9, (500, 100, 800, 300))


def test_driver_who_gets_out_after_a_hit_is_offered_to_the_operator():
    """Two calibrated cameras see the same scene: one alert per event, aimed at the person to follow."""
    e, pos = Engine.__new__(Engine), {}
    e.incidents, e.alerts, e.next_alert, e.t, e.log = Incidents(), [], 1, 0.0, lambda *a, **k: None
    e.site = SimpleNamespace(where=pos.get)
    e.cameras = {c: SimpleNamespace(id=c, ground=SimpleNamespace(H=1), tracks={}) for c in ("A", "B")}

    def show(tid, kind, x, y, w, h):
        pos[tid] = x, y, 0.3
        for c, size in (("A", 40), ("B", 60)):
            e.cameras[c].tracks[tid] = {"kind": kind, "last": e.t}
            found.append((c, {"id": tid, "kind": kind, "ground": (x, y), "box": (0, 0, int(w * size), int(h * size))}))

    for i in range(90):
        e.t, found = i * 0.2, []
        show(1, "vehicle", 10 * (min(e.t, 6.4) - 6), 0, 4.5, 1.5)
        show(2, "person", 0, -1.4 * max(0, 6 - e.t), *((1.7, 0.5) if e.t > 6.4 else (0.5, 1.7)))
        if e.t >= 9:
            show(3, "person", 3.5 + 4 * (e.t - 9), 1.6, 0.5, 1.7)
        e._hit_and_run(found)
    assert [(a["rule"], a["track"]) for a in e.alerts] == [("collision", 1), ("left_vehicle", 3), ("fled", 3)]
    assert all(a["reason"] and a["status"] == "pending" for a in e.alerts)


def test_one_failing_model_does_not_stop_people_being_followed(tmp_path):
    def look(kind, crops):
        if kind == "vehicle" and crops:
            raise FileNotFoundError("vehicle_reid.onnx")
        return [LOOK[0] for _ in crops]
    e = engine(tmp_path, see=[PERSON, CAR], look=look)
    run(e, 4)
    case = e.mark("A", 150 / 1280, 250 / 720)
    run(e, 4)
    assert case.kind == "person" and case.last["last"] == 3.5 and len(e.cameras["A"].boxes) == 2
    fault = e.state()["faults"][0]
    assert fault["part"] == "vehicle look model" and fault["count"] >= 3 and "vehicle_reid.onnx" in fault["error"]
    assert len([a for a in audit(e) if a["action"] == "error"]) == 1         # not one per frame
    e.embed = lambda kind, crops: [LOOK[0] for _ in crops]
    run(e, 20)
    assert e.state()["faults"]                                              # stays until someone has seen it
    e.acknowledge()
    assert not e.state()["faults"] and audit(e)[-1]["action"] == "acknowledge"


def test_a_vehicle_without_a_look_can_still_be_marked(tmp_path):
    def broken(kind, crops):
        if crops:
            raise RuntimeError("no model")
        return []
    e = engine(tmp_path, see=[CAR], look=broken)
    run(e, 4)
    case = e.mark("A", .5, .25)
    run(e, 4)
    assert case.kind == "vehicle" and case.last["last"] == 3.5


def test_one_failing_camera_does_not_stop_the_others(tmp_path):
    e = engine(tmp_path, ["A", "B"], see=[PERSON])
    def broken(t): raise OSError("decoder died")
    e.cameras["A"].read = broken
    run(e, 5)
    assert e.cameras["B"].tracks and [f["part"] for f in e.state()["faults"]] == ["A"]
    assert {c["id"]: c["failing"] for c in e.state()["cameras"]} == {"A": True, "B": False}


def test_every_waiting_alert_can_be_reached_or_is_reported_expired(tmp_path):
    e = engine(tmp_path, see=[PERSON])
    run(e, 3)
    for _ in range(60):
        e._alert(e.cameras["A"], 1, "stopped")
    assert [a["id"] for a in e.state()["alerts"]] == list(range(1, 61))
    e.resolve_alert(1, False)
    assert len(e.alerts) == 59
    for _ in range(MAX_ALERTS):
        e._alert(e.cameras["A"], 1, "stopped")
    e.detector = lambda frame: []
    e.step()
    assert len(e.alerts) == MAX_ALERTS and e.state()["alerts_expired"] == 59
    e.t += FORGET + 1
    e.step()
    assert not e.alerts and len([a for a in audit(e) if a["action"] == "alert_expired"]) == 59 + MAX_ALERTS
    with pytest.raises(KeyError):
        e.resolve_alert(2, True)
    e.cameras["A"].tracks[1] = {"kind": "person"}
    e._alert(e.cameras["A"], 1, "stopped")
    assert e.alerts[0]["id"] == 61 + MAX_ALERTS                             # numbers are never used twice


def test_audit_log_explains_every_change_to_a_case(tmp_path):
    """Marked in A, followed to B by the system, corrected by the operator, then lost: all in the log, with who and why."""
    e = engine(tmp_path, ["A", "B"], see=[PERSON])
    e.cameras["B"].read = lambda t: None
    run(e, 4)
    case = e.mark("A", 150 / 1280, 250 / 720)
    e.cameras["A"].read = lambda t: None
    e.t = 70.0
    e.mesh.start = -600
    e.cameras["B"].read = lambda t: np.zeros((720, 1280, 3), np.uint8)
    run(e, 5)
    assert [h["cam"] for h in case.trail] == ["A", "B"]
    e.judge(case.id, "B", 1, False)
    e.judge(case.id, "B", 1, False)
    e.cameras["B"].read = lambda t: None
    e.t = 800.0
    e.step()
    e.close(case.id)
    log = [a for a in audit(e) if "case" in a]
    assert [(a["action"], a["by"], a.get("changed", True)) for a in log] == [
        ("open", "operator", True), ("accept", "system", True), ("reject", "operator", True),
        ("reject", "operator", False), ("lost", "system", True), ("close", "operator", False)]
    auto = log[1]
    assert (auto["from_cam"], auto["cam"]) == ("A", "B") and auto["p"] >= .9 and {"look", "fit"} <= set(auto)
    assert all(a["who"] == "unauthenticated" for a in log if a["by"] == "operator")
    first = e.session
    again = engine(tmp_path, see=[PERSON])
    run(again, 3)
    again.mark("A", 150 / 1280, 250 / 720)
    opened = [a for a in audit(again) if a["action"] == "open"]
    assert opened[0]["case"] == opened[1]["case"] and [a["session"] for a in opened] == [first, again.session]


def test_a_track_that_changes_hands_does_not_stay_a_mixture(tmp_path):
    who = [0]
    e = engine(tmp_path, see=[PERSON], look=lambda kind, crops: [LOOK[who[0]] for _ in crops])
    e.cameras["A"].tracker.update = lambda t, found: [1] * len(found)      # the tracker does not notice the swap
    run(e, 40)
    who[0] = 1
    run(e, 30)
    assert e.cameras["A"].tracks[1]["emb"] @ LOOK[1] > .99


def test_alerts_are_logged_when_they_are_raised(tmp_path):
    e = engine(tmp_path, [{"id": "A", "rules": [{"type": "restricted_zone", "zone": [[0, 0], [1, 0], [1, 1], [0, 1]]}]}], see=[PERSON])
    run(e, 2)
    assert [(a["action"], a["rule"], a["alert"]) for a in audit(e)] == [("alert", "restricted_zone", 1)]


def test_old_pictures_and_log_entries_are_removed(tmp_path):
    e = engine(tmp_path, see=[PERSON], retention={"crops_minutes": 10, "audit_days": 30})
    run(e, 4)
    e.detector = lambda frame: []
    e.audit.write_text(json.dumps({"at": time.time() - 31 * 86400}) + "\n" + json.dumps({"at": time.time()}) + "\n")
    e.t = 500.0
    e.step()
    assert e.crops
    e.t = 700.0
    e.step()
    assert not e.crops and not e.crop_t
    e.purge_audit()
    assert [a.get("entries") for a in audit(e)] == [None, 1]


def test_pictures_of_someone_being_followed_are_kept(tmp_path):
    e = engine(tmp_path, see=[PERSON], retention={"crops_minutes": 1})
    run(e, 4)
    e.mark("A", 150 / 1280, 250 / 720)
    e.detector = lambda frame: []
    e.t = 200.0
    e.step()
    assert e.crops


def test_map_position_makes_the_round_trip(tmp_path):
    """The frame of a homography is metres east (x) and north (y) of the first camera."""
    away = [[.1, 0, -14], [0, -.1, 80], [0, 0, 1]]           # bottom centre of the picture: 50 east, 56 north
    e = engine(tmp_path, [{"id": "A", "homography": [[.1, 0, -16], [0, -.1, 34], [0, 0, 1]]}, {"id": "B", "homography": away, "lat": 28.6005, "lon": 77.2}])
    assert [c["warning"] for c in e.state()["cameras"]] == [None, None]
    x, y = e.cameras["A"].ground._map(260, 140)
    assert (round(x, 6), round(y, 6)) == (10, 20)
    where = e._latlon((0, x, y, .5))
    from guardrails.site import to_metres
    assert np.allclose(to_metres((where["lat"], where["lon"]), (28.6, 77.2)), (10, 20), atol=1e-3)
    assert where["lat"] > 28.6 and where["lon"] > 77.2


def test_a_homography_in_some_other_frame_is_pointed_out(tmp_path):
    e = engine(tmp_path, [{"id": "A", "homography": [[1, 0, 5000], [0, 1, 0], [0, 0, 1]]}])
    assert "map position is probably wrong" in e.state()["cameras"][0]["warning"]


def test_a_camera_too_slow_to_follow_people_is_shown(tmp_path):
    e = engine(tmp_path, ["A", "B"])
    e.cameras["B"].read = lambda t: np.zeros((720, 1280, 3), np.uint8) if t % 1 == 0 else None
    run(e, 12)
    cams = {c["id"]: c for c in e.state()["cameras"]}
    assert (cams["A"]["fps"], cams["A"]["slow"], cams["B"]["fps"], cams["B"]["slow"]) == (2.0, False, 1.0, True)


def test_the_engine_uses_the_calibration_file(tmp_path):
    assert CALIBRATION == calibration.load() and set(CALIBRATION) == {"person", "vehicle"}
    copy = tmp_path / "c.json"
    copy.write_text(calibration.FILE.read_text(encoding="utf-8"), encoding="utf-8")
    calibration.save("person", 20, -10, "a test", copy)
    assert calibration.load(copy) == {"person": (20, -10), "vehicle": CALIBRATION["vehicle"]}
    edited = "import guardrails.calibration as c, pathlib, sys; c.FILE = pathlib.Path(sys.argv[1]); c.load.__defaults__ = (c.FILE,); import guardrails.engine as e; print(e.CALIBRATION['person'])"
    out = subprocess.run([sys.executable, "-c", edited, str(copy)], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
    assert out.stdout.strip() == "(20.0, -10.0)", out.stderr
    copy.write_text('{"person": {"slope": 1, "offset": 2}}')
    with pytest.raises(ValueError, match="no calibration for vehicle"):
        calibration.load(copy)


def test_camera_passwords_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("CAM_PASSWORD", "p@ss/1")
    monkeypatch.setenv("CAM_URL", "rtsp://me:x@10.0.0.2/1")
    assert with_secrets("rtsp://me:${CAM_PASSWORD}@10.0.0.1/1") == "rtsp://me:p%40ss%2F1@10.0.0.1/1"
    assert with_secrets("${CAM_URL}") == "rtsp://me:x@10.0.0.2/1" and with_secrets(0) == 0
    with pytest.raises(RuntimeError, match="CAM_MISSING, which is not set"):
        with_secrets("${CAM_MISSING}")
    monkeypatch.setenv("CAM_FILE", "0.avi")
    assert engine(tmp_path, [{"id": "A", "source": "${CAM_FILE}"}]).cameras["A"].src.endswith("0.avi")
    with pytest.raises(RuntimeError) as e:
        engine(tmp_path, [{"id": "A", "source": "${CAM_PASSWORD}.avi"}])
    assert "p@ss" not in str(e.value) and "p%40ss" not in str(e.value)


def test_nothing_here_needs_the_ai_libraries():
    """Importing the engine and the server must work without torch, ultralytics or onnxruntime installed."""
    code = "import sys; sys.modules.update(dict.fromkeys(['torch', 'ultralytics', 'onnxruntime'])); import server, guardrails.engine as e; e.Detector(); e.Embedder()"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).parent.parent)
    assert out.returncode == 0, out.stderr


def test_camera_names_in_any_script_are_read_correctly(tmp_path):
    """Windows would otherwise read the config in its own code page. Fails at the missing video, before any model loads."""
    cam = {"id": "कैमरा é", "lat": 0, "lon": 0, "source": "missing.mp4"}
    (tmp_path / "c.json").write_text(json.dumps({"cameras": [cam]}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(RuntimeError, match="कैमरा é: cannot open"):
        Engine(tmp_path / "c.json")
