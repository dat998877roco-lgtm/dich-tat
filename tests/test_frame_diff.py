import numpy as np

from dichtat.core.frame_diff import changed_regions, merge_overlapping
from dichtat.core.models import Rect
from tests.conftest import blank, paint


def test_first_frame_is_full_frame():
    f = blank()
    assert changed_regions(None, f) == [Rect(0, 0, 320, 200)]


def test_identical_frames_have_no_change():
    f = blank()
    assert changed_regions(f, f.copy()) == []


def test_small_noise_below_threshold_ignored():
    a = blank(value=100)
    b = a.copy()
    b[:, :, :3] = 103
    assert changed_regions(a, b, threshold=6) == []


def test_change_located_and_padded():
    a = blank()
    b = paint(a.copy(), Rect(64, 64, 40, 20))
    rects = changed_regions(a, b, cell=32, pad=8)
    assert len(rects) == 1
    r = rects[0]
    assert r.x <= 64 and r.y <= 64 and r.right >= 104 and r.bottom >= 84


def test_two_separate_changes():
    a = blank()
    b = paint(paint(a.copy(), Rect(0, 0, 32, 32)), Rect(256, 160, 32, 32))
    assert len(changed_regions(a, b, cell=32, pad=0)) == 2


def test_size_change_returns_full_frame():
    assert changed_regions(blank(100, 100), blank(200, 100)) == [Rect(0, 0, 100, 200)]


def test_edge_cells_extend_to_frame_border():
    a = np.zeros((50, 50, 3), np.uint8)
    b = a.copy()
    b[40:50, 40:50] = 255
    r = changed_regions(a, b, cell=16, pad=0)
    assert r[-1].right == 50 and r[-1].bottom == 50


def test_merge_overlapping():
    rects = [Rect(0, 0, 10, 10), Rect(5, 5, 10, 10), Rect(100, 100, 5, 5)]
    assert merge_overlapping(rects) == [Rect(0, 0, 15, 15), Rect(100, 100, 5, 5)]
