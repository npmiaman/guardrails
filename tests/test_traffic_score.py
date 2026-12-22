"""How eval/traffic_tracking.py scores tracks, on made-up input."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from motmetrics_small import counts, summary
from traffic_tracking import fair


def test_areas_nobody_labelled_neither_help_nor_hurt():
    """UA-DETRAC marks areas it left unlabelled. They were scored as vehicles that are never found, and right finds inside
    them as mistakes, which put IDF1 at about 38% where it was about 55%. Now, as in the official evaluation, they are left out."""
    car, area = [10, 10, 50, 40], [100, 0, 400, 60]
    true = ([7], [car], [area])
    got = [(1, car), (2, [120, 10, 160, 40]), (3, [300, 200, 340, 230])]       # right, inside the area, plain mistake
    frames = [fair(true, got)] * 5
    s = summary([counts(frames)])
    assert frames[0][2] == [1, 3] and s["recall"] == 1 and s["precision"] == 0.5


def test_a_labelled_vehicle_inside_such_an_area_still_counts():
    car = [120, 10, 160, 40]
    assert fair(([7], [car], [[100, 0, 400, 60]]), [(1, car)])[2] == [1]
