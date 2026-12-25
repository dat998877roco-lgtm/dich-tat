"""Chữ dịch một dòng dùng chỗ trống cùng khung thoại (render/room.py)."""

from __future__ import annotations

import numpy as np

from dichtat.app.overlay_items import items_for_regions
from dichtat.app.window_mode import RegionView
from dichtat.core.models import Rect
from dichtat.render.room import spare_room, widened
from dichtat.render.screens import ScreenMap

LINE = Rect(100, 50, 100, 20)


def _panel(x0: int = 80, x1: int = 400) -> np.ndarray:
    """Khung thoại phẳng nằm trên nền nhiễu như tranh."""
    frame = np.random.default_rng(1).integers(0, 255, (140, 600, 3), dtype=np.uint8)
    frame[30:110, x0:x1] = (60, 40, 30)
    return frame


def test_room_stops_before_the_panel_edge() -> None:
    left, right = spare_room(_panel(), LINE)
    assert left == 0  # mép trái cách chữ có 20 điểm: không đáng nới
    assert 0 < right <= 1.2 * LINE.w
    left, right = spare_room(_panel(x1=280), LINE)
    assert LINE.right + right <= 280 - 0.5 * LINE.h


def test_no_room_over_art() -> None:
    frame = np.random.default_rng(2).integers(0, 255, (140, 600, 3), dtype=np.uint8)
    assert spare_room(frame, LINE) == (0, 0)


def test_room_stops_at_an_icon() -> None:
    frame = _panel()
    frame[52:66, 260:274] = (0, 220, 255)
    assert LINE.right + spare_room(frame, LINE)[1] <= 260 - 0.5 * LINE.h


def test_gradient_panel_still_has_room() -> None:
    frame = _panel()
    frame[30:110, 80:400] = np.linspace(20, 110, 320)[None, :, None].astype(np.uint8)
    assert spare_room(frame, LINE)[1] > 2 * LINE.h


def test_box_at_the_screen_edge_is_safe() -> None:
    frame = np.zeros((40, 120, 3), np.uint8)
    assert spare_room(frame, Rect(0, 0, 120, 40)) == (0, 0)
    assert spare_room(frame, Rect(-5, 5, 60, 20)) == (0, 0)


def test_grows_on_the_open_side_of_aligned_text() -> None:
    assert widened(LINE, (60, 60), [], "left") == (Rect(100, 50, 160, 20), "left")
    assert widened(LINE, (60, 60), [], "right") == (Rect(40, 50, 160, 20), "right")
    assert widened(LINE, (40, 60), [], "center") == (Rect(60, 50, 180, 20), "center")
    assert widened(LINE, (0, 60), [], "center") is None


def test_unknown_alignment_is_judged_by_the_room() -> None:
    assert widened(LINE, (50, 54), [], None) == (Rect(50, 50, 200, 20), "center")
    assert widened(LINE, (0, 60), [], None) == (Rect(100, 50, 160, 20), "left")


def test_other_text_takes_the_room_back() -> None:
    wide = widened(LINE, (0, 100), [Rect(260, 52, 30, 18)], "left")
    assert wide is not None and wide[0].right <= 260 - 0.5 * LINE.h
    assert widened(LINE, (0, 100), [Rect(212, 52, 30, 18)], "left") is None
    below = Rect(210, 80, 200, 20)
    assert widened(LINE, (0, 100), [below], "left") == (Rect(100, 50, 200, 20), "left")


def test_cover_keeps_its_size_and_text_gets_the_room() -> None:
    screen = ScreenMap("m", Rect(0, 0, 600, 140), Rect(0, 0, 600, 140), "name")
    view = RegionView(
        1, LINE, "Một câu dịch dài", (0, 0, 0), (255, 255, 255), None, 3, Rect(97, 47, 166, 26),
        "left",
    )  # fmt: skip
    (item,) = items_for_regions([view], screen)
    assert item.text_box is not None
    x, _, w, _ = item.text_box
    assert w > item.w and abs(x - item.x) <= 1
