"""Khung nền ôm khít khối chữ (render/hug.py, hug_boxes trong render/overlay.py)."""

from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPoint, QRectF
from PySide6.QtGui import QFont, QImage, QRegion
from PySide6.QtWidgets import QWidget

from dichtat.core.alignment import row_rects
from dichtat.core.models import OcrLine, Rect
from dichtat.render.hug import even_rows, hug_mask, no_bumps
from dichtat.render.overlay import (
    BG_BLEND,
    BG_SOLID,
    OverlayItem,
    OverlayWindow,
    hug_boxes,
    layout_replace,
    text_rows,
)

ROWS = ((0.0, 0.0, 400.0, 30.0), (0.0, 34.0, 396.0, 62.0), (0.0, 66.0, 120.0, 96.0))


def para(text: str, rows=ROWS, **more) -> OverlayItem:  # noqa: ANN001, ANN003
    return OverlayItem(40, 40, 400, 96, text, bg=(20, 30, 200), rows=rows, align="left", **more)


def test_rows_become_one_shape_with_straight_edges():
    rows = even_rows(ROWS, 28)
    assert rows[0][2] == rows[1][2] == 400.0  # lệch 4 px thì kéo thẳng
    assert rows[2][2] == 120.0
    assert all(a[3] == b[1] for a, b in zip(rows, rows[1:], strict=False))


def test_mask_is_round_soft_and_full_inside():
    m = hug_mask(200, 80, ((0, 0, 200, 40), (0, 40, 90, 80)), 8.0)
    assert m.shape == (80, 200)
    assert m[0, 0] < 60 and m[79, 0] < 60 and m[0, 199] < 60
    assert m[20, 100] == 255 and m[60, 40] == 255 and m[60, 150] == 0
    assert 0 < m[41, 91] < 255 or m[41, 91] == 255  # góc lõm được lấp, không khuyết vào chữ
    assert len(np.unique(m)) > 10  # mép chuyển dần


def test_shape_covers_source_rows_and_translation(qapp, sans):
    item = para("Hầu hết các gia đình trẻ đã chuyển đi, nhưng nhà cũ vẫn còn.")
    lay = layout_replace(item, item.text, QFont(sans), 24)
    boxes = hug_boxes(item, lay)
    assert boxes

    def inside(x0: float, y0: float, x1: float, y1: float) -> bool:
        parts = [b for b in boxes if b[1] < y1 - 0.5 and b[3] > y0 + 0.5]
        return bool(parts) and all(b[0] <= x0 + 0.5 and b[2] >= x1 - 0.5 for b in parts)

    assert all(inside(*r) for r in ROWS)
    for x0, y0, x1, y1 in text_rows(lay.font, lay.text, lay.text_rect, lay.flags):
        assert inside(max(0, x0 - 40), max(0, y0 - 40), min(400, x1 - 40), min(96, y1 - 40))


def test_one_row_or_tilted_text_uses_the_whole_box(qapp, sans):
    for item in (para("Chơi", rows=ROWS[:1]), para("Chơi", angle=8.0)):
        assert hug_boxes(item, layout_replace(item, item.text, QFont(sans), 24)) == ()


@pytest.mark.parametrize("mode", [BG_SOLID, BG_BLEND])
def test_space_beside_a_short_last_row_stays_clear(qapp, sans, mode):
    win = OverlayWindow()
    win.resize(500, 200)
    win.base_font = QFont(sans)
    win.bg_mode = mode
    patch = np.full((96, 400, 3), (20, 30, 200), np.uint8) if mode == BG_BLEND else None
    win.set_items([para("Đi", bg_image=patch)])
    out = QImage(500, 200, QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(0)
    win.render(out, QPoint(), QRegion(), QWidget.RenderFlag.DrawChildren)
    assert out.pixelColor(40 + 300, 40 + 85).alpha() == 0  # cạnh hàng cuối ngắn
    full = out.pixelColor(40 + 300, 40 + 45)
    assert full.alpha() == 255 and full.blue() == 200
    assert out.pixelColor(40 + 60, 40 + 88).alpha() == 255  # hàng cuối vẫn che chữ gốc


def test_row_rects_need_every_row_known():
    lines = [OcrLine("a b c d", Rect(10, 10, 200, 20)), OcrLine("e f", Rect(10, 40, 60, 20))]
    box = Rect(10, 10, 200, 50)
    assert row_rects(lines, box) == (Rect(0, 0, 200, 20), Rect(0, 30, 60, 20))
    assert row_rects(lines, Rect(10, 10, 230, 50)) == ()  # khung đã nới để che thứ khác
    assert row_rects(lines[:1], lines[0].rect) == ()


def test_text_rows_follow_alignment(qapp, sans):
    font = QFont(sans)
    font.setPixelSize(20)
    (row,) = text_rows(font, "Chơi", QRectF(0, 0, 300, 40), 0x0004 | 0x0080)
    assert abs((row[0] + row[2]) / 2 - 150) < 1 and abs((row[1] + row[3]) / 2 - 20) < 1


def test_middle_row_does_not_stick_out_on_its_own():
    rows = no_bumps([(90, 0, 300, 30), (0, 30, 400, 60), (70, 60, 330, 90)])
    left, right = [r[0] for r in rows], [r[2] for r in rows]
    assert left == [90, 0, 0] and right == [300, 400, 400]
    stairs = [(0, 0, 400, 30), (0, 30, 300, 60), (0, 60, 100, 90)]
    assert no_bumps(stairs) == stairs
