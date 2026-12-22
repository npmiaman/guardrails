import json
import subprocess
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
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


def test_cameras_share_one_detector_call(tmp_path):
    calls = []

    class Together:
        def batch(self, frames, size=1600):
            calls.append((len(frames), size))
            return [[PERSON] for _ in frames]
    e = engine(tmp_path, ["A", "B", {"id": "C", "image_size": 640}])
    e.detector = Together()
    e.step()
    assert sorted(calls) == [(1, 640), (2, 1600)]
    assert all(len(c.boxes) == 1 for c in e.cameras.values())


def test_a_picture_that_breaks_the_shared_call_costs_only_its_own_camera(tmp_path):
    class Fragile:
        def batch(self, frames, size=1600):
            if any(f.max() for f in frames):
                raise ValueError("bad picture")
            return [[PERSON] for _ in frames]

        def __call__(self, frame, size=1600):
            return self.batch([frame], size)[0]
    e = engine(tmp_path, ("A", "B"))
    e.detector = Fragile()
    e.cameras["A"].read = lambda t: np.ones((720, 1280, 3), np.uint8)
    run(e, 3)
    assert not e.cameras["A"].boxes and len(e.cameras["B"].boxes) == 1
    assert {"A", "detector"} <= set(e.faults)


def test_a_slow_vehicle_model_does_not_hold_up_the_cameras(tmp_path):
    go = threading.Event()

    def look(kind, crops):
        if kind == "vehicle" and crops:
            assert go.wait(10)
        return [LOOK[1] for _ in crops]
    e = engine(tmp_path, see=[PERSON, CAR], look=look)
    e.background = ThreadPoolExecutor(1)
    run(e, 4)                                       # would hang here if it waited for the vehicle model
    tracks = {t["kind"]: t for t in e.cameras["A"].tracks.values()}
    assert tracks["person"]["emb"] is not None and tracks["vehicle"]["emb"] is None and tracks["vehicle"]["n"] == 4
    go.set()
    e.looking[0].result(5)
    run(e, 1)
    assert np.allclose(tracks["vehicle"]["emb"], LOOK[1])       # and the look still arrives


def test_a_vehicle_model_that_fails_on_the_side_is_reported(tmp_path):
    def look(kind, crops):
        if kind == "vehicle" and crops:
            raise FileNotFoundError("vehicle_reid.onnx")
        return [LOOK[0] for _ in crops]
    e = engine(tmp_path, see=[PERSON, CAR], look=look)
    e.background = ThreadPoolExecutor(1)
    e.step()
    e.looking[0].exception(5)
    run(e, 1)
    assert "vehicle_reid.onnx" in e.faults["vehicle look model"]["error"] and len(e.cameras["A"].boxes) == 2


def test_pictures_a_second_can_be_set(tmp_path):
    assert engine(tmp_path).step_s == 0.2 and engine(tmp_path, fps=15).step_s == 1 / 15


def test_every_camera_gets_its_vehicles_looked_at(tmp_path):
    cars = [("vehicle", .9, (x, 100, x + 200, 300)) for x in (0, 250, 500, 750, 1000)]
    e = engine(tmp_path, ("A", "B", "C"), see=cars)
    e.background = ThreadPoolExecutor(1)
    for _ in range(6):
        run(e, 1)
        if e.looking:
            e.looking[0].result(5)
    assert all(t["emb"] is not None for c in e.cameras.values() for t in c.tracks.values())
    assert sum(len(c.tracks) for c in e.cameras.values()) == 15


def test_only_people_who_could_be_mistaken_are_looked_at_every_time(tmp_path):
    looks = []

    def look(kind, crops):
        looks.append(len(crops))
        return [LOOK[0] for _ in crops]
    e = engine(tmp_path, see=[PERSON], look=look, fps=5)
    run(e, 11, dt=0.2)
    assert sum(looks) == 5                                  # the first three, then alone and standing still: every 0.5 s at most
    looks.clear()
    second = ("person", .9, (160, 100, 260, 400))           # someone else steps in front
    e.detector = lambda frame, **options: [PERSON, second]
    run(e, 5, dt=0.2)
    assert sum(looks) == 10


def test_nobody_is_looked_at_less_often_than_in_the_accuracy_tests(tmp_path):
    looks = []
    e = engine(tmp_path, see=[PERSON], look=lambda kind, crops: looks.extend(crops) or [LOOK[0] for _ in crops])
    run(e, 6, dt=0.5)
    assert len(looks) == 6


def test_an_empty_scene_needs_no_looks(tmp_path):
    e = engine(tmp_path, ("A", "B"), see=[])
    run(e, 3)
    assert not e.faults


def test_camera_pictures_are_drawn_only_when_somebody_looks(tmp_path, monkeypatch):
    e, drawn = engine(tmp_path, see=[PERSON]), []
    assert e.cameras["A"].picture() is None                 # nothing yet
    rectangle = cv2.rectangle
    monkeypatch.setattr(cv2, "rectangle", lambda *a: drawn.append(1) or rectangle(*a))
    run(e, 3)
    assert not drawn
    first = e.cameras["A"].picture()
    assert first[:2] == b"\xff\xd8" and e.cameras["A"].picture() is first and len(drawn) == 1
    e.step()
    assert e.cameras["A"].picture() is not first and len(drawn) == 2


class Seen:
    """Detector whose ordinary model gives the same boxes each time, and whose traffic model gives the listed frames in turn."""
    def __init__(self, *typed, plain=()):
        self.typed, self.plain = iter(typed), list(plain)

    def __call__(self, frame, size=None):
        return self.plain

    def vehicles(self, frames):
        got = next(self.typed)
        if isinstance(got, Exception):
            raise got
        return [got]


def typed_engine(tmp_path, *typed, plain=()):
    e = engine(tmp_path, look=lambda kind, crops: [LOOK[0] for _ in crops])
    e.cameras["A"].cfg["vehicle_types"], e.detector = True, Seen(*typed, plain=plain)
    return e


def test_a_vehicle_keeps_the_type_most_frames_agree_on(tmp_path):
    """The detector flickers between types; the operator sees one, on the case and on its sightings."""
    names = ("Sedan", .5), ("Hatchback", .9), ("Sedan", .6), ("Sedan", .7), ("Hatchback", .4)
    e = typed_engine(tmp_path, *[[("vehicle", conf, CAR[2], name)] for name, conf in names], plain=[PERSON, CAR])
    run(e, 5)
    kinds = {k["kind"]: i for i, k in e.cameras["A"].tracks.items()}
    assert len(e.cameras["A"].tracks) == 2                                  # the ordinary model's car is not counted again
    assert e.describe([("A", kinds["vehicle"])]) == {"type": "Sedan", "model": None}
    assert e.describe([("A", kinds["person"])]) == {"type": None, "model": None}
    assert e.mark("A", .5, .25)
    case = e.state()["cases"][0]
    assert case["kind"] == "vehicle" and case["type"] == case["trail"][0]["type"] == "Sedan"
    e.vote("A", kinds["vehicle"], "model", "Maruti Swift", 0.8)             # where a make-and-model recogniser adds its opinion
    assert e.state()["cases"][0]["model"] == "Maruti Swift"


def test_a_car_is_named_only_when_its_views_agree_and_never_a_bus(tmp_path):
    """Brand and model are a hint: judged on all views together, taken back when they disagree, and asked only about cars."""
    from guardrails.carmodel import CarLook, CarVote
    views, asked = iter([[.95, .05], [.95, .05], [.02, .98], [.02, .98]]), []
    e = typed_engine(tmp_path, *[[("vehicle", .9, CAR[2], "Hatchback"), ("vehicle", .9, (900, 100, 1200, 300), "Bus")]] * 4)
    e.car_models = SimpleNamespace(vote=lambda: CarVote(["Maruti Suzuki|Swift", "Hyundai|i10"], [(.9, .9)] * 3),
                                   look=lambda crops: asked.append(len(crops)) or [CarLook(np.array(next(views)), 300) for _ in crops])
    names = lambda: [e.describe([("A", i)])["model"] for i in sorted(e.cameras["A"].tracks)]
    run(e, 2)
    assert names() == ["Maruti Suzuki Swift?", None] and asked == [1, 1]
    run(e, 1)
    assert names() == [None, None]


def test_a_bus_mistaken_for_a_car_in_one_picture_gets_no_car_name(tmp_path):
    from guardrails.carmodel import CarLook, CarVote
    e = typed_engine(tmp_path, *[[("vehicle", .9, CAR[2], name)] for name in ("SUV", "Bus", "Bus", "SUV")])
    asked = []
    e.car_models = SimpleNamespace(vote=lambda: CarVote(["Maruti Suzuki|Swift", "Hyundai|i10"], [(.9, .9)] * 3),
                                   look=lambda crops: asked.append(len(crops)) or [CarLook(np.array([.95, .05]), 300) for _ in crops])
    run(e, 3)
    assert e.describe([("A", next(iter(e.cameras["A"].tracks)))]) == {"type": "Bus", "model": None}
    run(e, 1)
    assert len(asked) == 1

def test_a_camera_whose_traffic_model_fails_still_sees_people_and_vehicles(tmp_path):
    e = typed_engine(tmp_path, *[FileNotFoundError("uvh26_yolo11s_safe.pt")] * 4, plain=[PERSON, CAR])
    run(e, 4)
    assert sorted(k["kind"] for k in e.cameras["A"].tracks.values()) == ["person", "vehicle"]
    fault = e.state()["faults"][0]
    assert fault["part"] == "vehicle types" and fault["count"] == 4 and "uvh26" in fault["error"]


def test_far_vehicles_are_named_but_only_clear_ones_are_matched(tmp_path):
    """40 px tall: too small to recognise again, so it gets a number and a type but is not offered as a match."""
    far, near = ("vehicle", .9, (100, 100, 160, 140), "Bus"), ("vehicle", .9, (600, 300, 800, 400), "Truck")
    e, offered = typed_engine(tmp_path, *[[far, near]] * 4), []
    look = e.mesh.observe
    e.mesh.observe = lambda cam, tid, *a: offered.append(tid) or look(cam, tid, *a)
    run(e, 4)
    assert [e.describe([("A", i)])["type"] for i in (1, 2)] == ["Bus", "Truck"] and set(offered) == {2}


def test_vehicles_of_a_known_type_still_wait_for_a_human(tmp_path):
    assert typed_engine(tmp_path).mesh.auto_kinds == ("person",)


def test_people_are_looked_at_in_a_few_fixed_group_sizes():
    """A new group size costs the graphics card seconds, and in a crowd the number of people changes all the time."""
    torch = pytest.importorskip("torch")
    from guardrails import vision
    seen, e = set(), vision.Embedder()

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

        def forward(self, x):
            seen.add(len(x))
            return x.mean((2, 3)) * self.w

    e.person = Model()
    crops = [np.full((40, 20, 3), (v, 100, 200), np.uint8) for v in range(1, 151)]
    alone = [e("person", [c])[0] for c in crops[:3]]
    for n in (1, 7, 9, 31, 33, 64, 65, 150):
        looks = e("person", crops[:n])
        assert len(looks) == n and np.allclose(looks[0], alone[0], atol=1e-5)
    assert np.allclose(looks[:3], alone, atol=1e-5) and not np.allclose(looks[0], looks[149], atol=1e-2)
    assert max(seen) <= vision.GROUPS[-1]
    assert {vision.group(n, "cuda") for n in range(1, 65)} == set(vision.GROUPS) and vision.group(9, "cpu") == 9


def test_nobody_is_followed_on_the_strength_of_one_picture(tmp_path):
    """At 5 pictures a second, someone who stands clear used to be matched after a single look."""
    turn = []

    def look(kind, crops):          # the first picture of the stranger happens to look just like the target
        turn.extend(crops)
        return [LOOK[0] if len(turn) == 1 else .45 * LOOK[0] + .893 * LOOK[1] for _ in crops]
    e = engine(tmp_path, ("A", "B"), look=look, fps=5)
    e.t = 60.
    e.mesh.open_case("A", 99, "person", 0., 1., LOOK[0], "test")
    e.detector = lambda frame, **options: [PERSON]
    e.cameras["A"].read = lambda t: None
    run(e, 3, dt=0.2)
    assert len(turn) == 3 and len(e.mesh.cases[1].trail) == 1


def on_the_side(tmp_path, *cameras, **more):
    """An engine whose vehicle looks arrive when the test says so."""
    e, jobs = engine(tmp_path, cameras, look=lambda kind, crops: [LOOK[1] for _ in crops], **more), []

    def submit(work, *args):
        jobs.append((Future(), work, args))
        return jobs[-1][0]
    e.background = SimpleNamespace(submit=submit)
    return e, lambda: [j.set_result(work(*args)) for j, work, args in jobs if not j.done()]


def test_a_look_that_arrives_after_the_car_left_still_reaches_its_case(tmp_path):
    e, deliver = on_the_side(tmp_path, "A", see=[CAR])
    run(e, 1)
    case = e.mark("A", (CAR[2][0] + 20) / 1280, (CAR[2][1] + 20) / 720)
    assert case.mark is None
    e.detector = lambda frame, **options: []
    deliver()
    run(e, 1)
    assert np.allclose(case.mark, LOOK[1]) and np.allclose(case.trail[0]["emb"], LOOK[1])
    assert np.allclose(next(iter(e.cameras["A"].tracks.values()))["emb"], LOOK[1])       # and an alert confirmed later has it too


def test_a_marked_car_is_looked_at_before_a_stream_of_others(tmp_path):
    e, deliver = on_the_side(tmp_path, "A", "B", see=[CAR])
    new = iter(range(1000, 9999))
    e.cameras["A"].tracker.update = lambda t, found: [next(new) for _ in found]          # always four cars never seen before
    e.detector = SimpleNamespace(batch=lambda frames, **o: [[("vehicle", .9, (x, 100, x + 200, 300)) for x in (0, 250, 500, 750)], [CAR]])
    run(e, 1)
    case = e.mark("B", (CAR[2][0] + 20) / 1280, (CAR[2][1] + 20) / 720)
    for _ in range(2):
        deliver()
        run(e, 1)
    assert case.mark is not None


def test_what_a_vehicle_was_called_is_forgotten_with_it(tmp_path):
    e = typed_engine(tmp_path, [("vehicle", .9, CAR[2], "Bus")], [])
    run(e, 1)
    assert e.votes
    e.t += FORGET + 60
    run(e, 1)
    assert not e.votes


def test_the_last_picture_of_a_camera_that_went_away_is_not_kept(tmp_path):
    e = engine(tmp_path, see=[PERSON], retention={"crops_minutes": 1})
    run(e, 1)
    assert e.cameras["A"].picture()
    e.cameras["A"].read = lambda t: None
    e.t += FORGET + 60
    run(e, 1)
    assert e.cameras["A"].picture() is None and not e.cameras["A"].tracks


def test_stopping_during_a_vehicle_look_is_not_a_fault(tmp_path):
    def look(kind, crops):
        if kind == "vehicle" and crops:
            time.sleep(.3)
        return [LOOK[0] for _ in crops]
    e = engine(tmp_path, see=[CAR], look=look)
    e.cameras["A"].live, e.cameras["A"].last_ok = True, time.time() + 99
    work = threading.Thread(target=e.run); work.start()
    while not e.looking:
        time.sleep(.01)
    e.stopping.set(); work.join(5)
    assert not work.is_alive() and not e.faults


def test_the_frame_rate_is_known_at_30_pictures_a_second(tmp_path):
    e = engine(tmp_path, fps=30)
    run(e, 100, dt=1 / 30)
    assert round(e.cameras["A"].rate(e.t)) == 30


def counted(cam):
    """Give a camera a recording whose pictures say how far into it they are, in frames at 25 a second."""
    at = iter(range(10 ** 6))
    cam.cap = SimpleNamespace(grab=lambda: next(at) >= 0, read=lambda: (True, next(at)))
    return lambda t: type(cam).read(cam, t)


def test_a_late_recording_is_read_further_on(tmp_path):
    e = engine(tmp_path, ({"id": "A"}, {"id": "B", "delay_s": 1.2}, {"id": "C", "delay_s": -0.4}))
    a, b, c = (counted(cam) for cam in e.cameras.values())
    got = [(a(t), b(t), c(t)) for t in (0, .2, .4, .6)]
    assert got == [(0, 30, None), (5, 35, None), (10, 40, 0), (15, 45, 5)]         # each row shows one moment


def test_live_cameras_wait_for_the_slowest(tmp_path):
    e = engine(tmp_path, ("A", "B"))
    text = json.loads((tmp_path / "cameras.json").read_text())
    text["cameras"][1]["delay_s"] = .6
    for c, n in zip(text["cameras"], "01"):
        c["source"] = f"none://{n}"
    (tmp_path / "cameras.json").write_text(json.dumps(text))
    e = Engine(tmp_path / "cameras.json")
    a, b = e.cameras.values()
    got = []
    for step in range(6):
        a.latest, b.latest = step, step - 3         # B shows everything three steps later
        got.append((a.read(step * .2), b.read(step * .2)))
    assert got[3:] == [(0, 0), (1, 1), (2, 2)] and got[0][0] is None
    text["cameras"][1]["delay_s"] = 9
    (tmp_path / "cameras.json").write_text(json.dumps(text))
    with pytest.raises(RuntimeError, match="at most 5"):
        Engine(tmp_path / "cameras.json")


def test_one_vehicle_found_as_car_and_truck_gets_one_number(tmp_path):
    """The detector keeps a box per class, so one vehicle came twice, with two numbers. A motorbike in front of a bus stays."""
    bus, bike = ("vehicle", .8, (100, 100, 500, 400)), ("vehicle", .7, (200, 250, 260, 390))
    e = engine(tmp_path, see=[CAR, ("vehicle", .6, (505, 110, 800, 300)), bus, bike, PERSON])
    run(e, 3)
    boxes = e.cameras["A"].boxes
    assert sorted(tuple(b["box"]) for b in boxes.values()) == sorted([CAR[2], bus[2], bike[2], PERSON[2]])


def test_small_vehicles_are_followed_but_not_small_people(tmp_path):
    """Only 27 to 30% of UA-DETRAC's vehicles are 64 px tall or more. From 32 px they get a number; people still need 64."""
    far_car, far_person = ("vehicle", .9, (600, 300, 680, 340)), ("person", .9, (900, 300, 920, 350))
    e = engine(tmp_path, see=[far_car, far_person])
    run(e, 3)
    assert [b["box"] for b in e.cameras["A"].boxes.values()] == [far_car[2]]
