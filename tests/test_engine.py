import json
from types import SimpleNamespace

import pytest

from guardrails.engine import Engine
from guardrails.incidents import Incidents


def test_driver_who_gets_out_after_a_hit_is_offered_to_the_operator():
    """Two calibrated cameras see the same scene: one alert per event, aimed at the person to follow."""
    e, pos = Engine.__new__(Engine), {}
    e.incidents, e.alerts, e.t = Incidents(), [], 0.0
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


def test_camera_names_in_any_script_are_read_correctly(tmp_path):
    """Windows would otherwise read the config in its own code page. Fails at the missing video, before any model loads."""
    cam = {"id": "कैमरा é", "lat": 0, "lon": 0, "source": "missing.mp4"}
    (tmp_path / "c.json").write_text(json.dumps({"cameras": [cam]}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(RuntimeError, match="कैमरा é: cannot open"):
        Engine(tmp_path / "c.json")
