"""The made-up hard conditions of eval/conditions.py, on a synthetic picture: no footage, models or GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
import conditions as C


@pytest.fixture
def img():
    y, x = np.mgrid[0:120, 0:160]
    out = np.stack([x % 256, y * 2 % 256, (x + y) % 256], -1).astype(np.uint8)
    out[40:80, 60:100] = 200                    # a bright block, so blur has an edge to smear
    return out


@pytest.mark.parametrize("name", list(C.PIXEL))
def test_shape_and_type_kept(img, name):
    out = C.PIXEL[name](img)
    assert out.shape == img.shape and out.dtype == np.uint8


def test_night_is_darker(img):
    assert C.night(img).mean() < 0.6 * img.mean()


def test_seeded_so_runs_repeat(img):
    assert np.array_equal(C.night(img), C.night(img)) and np.array_equal(C.rain(img), C.rain(img))


def test_rain_and_blur_and_jpeg_change_the_picture(img):
    for f in (C.rain, C.motion_blur, C.jpeg):
        assert np.abs(f(img).astype(int) - img).mean() > 1


def test_motion_blur_smears_sideways_only(img):
    out = C.motion_blur(img).astype(int)
    assert abs(out[60, 58] - img[60, 58].astype(int)).sum() > 50      # next to the block's side edge: smeared
    assert abs(out[38, 80] - img[38, 80].astype(int)).sum() < 30      # just above its top edge: not smeared down


@pytest.mark.parametrize("k", [3, 5])
def test_keep_every_kth_frame(k):
    kept = C.keep_every(range(17), k)
    assert kept == list(range(0, 17, k)) and len(kept) == -(-17 // k)
