"""Chữ nghiêng: đo góc, gom dòng theo góc, vẽ bản dịch nghiêng theo chữ gốc."""

import math

import numpy as np
import pytest

from dichtat.app.overlay_items import items_for_regions
from dichtat.app.window_mode import RegionView, drop_overlapping
from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect, Tilt
from dichtat.core.tilt import (
    _hull,
    box_tilt,
    corners,
    scale_tilt,
    shared,
    straight_rect,
    straighten,
)
from dichtat.core.tracker import RegionTracker


def turn(x, y, degrees):
    t = math.radians(degrees)
    return x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t)


def line(text, x, y, w, h, angle, cx=640, cy=360, told=True):
    """Dòng nằm ở (x, y, w, h) trước khi cả khối bị xoay `angle` độ quanh (cx, cy)."""
    px, py = turn(x + w / 2 - cx, y + h / 2 - cy, angle)
    tilt = Tilt(angle, w, h)
    return OcrLine(text, _hull(cx + px, cy + py, tilt), 0.99, "en", tilt if told else None)


def quad(cx, cy, w, h, angle):
    half = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    pts = [turn(a * w / 2, b * h / 2, angle) for a, b in half]
    return [(cx + x, cy + y) for x, y in pts]


@pytest.mark.parametrize("angle", [-30, -12, 5, 20, 45])
def test_box_tilt(angle):
    tilt = box_tilt(quad(300, 300, 240, 30, angle))
    assert tilt is not None
    assert tilt.angle == pytest.approx(angle, abs=0.1)
    assert (tilt.w, tilt.h) == pytest.approx((240, 30), abs=0.5)


def test_box_tilt_ignores_flat_square_and_vertical():
    assert box_tilt(quad(300, 300, 240, 30, 0)) is None
    assert box_tilt(quad(300, 300, 240, 30, 1)) is None
    assert box_tilt(quad(300, 300, 32, 30, 15)) is None
    assert box_tilt(quad(300, 300, 30, 200, 10)) is None
    assert box_tilt([(0, 0), (1, 1)]) is None


@pytest.mark.parametrize("angle", [-30, -15, 8, 20])
def test_tilted_sentence_stays_whole(angle):
    lines = [
        line("Handicraft products might", 400, 300, 380, 30, angle),
        line("be defined as antiques and", 400, 344, 390, 30, angle),
        line("sold on", 400, 388, 110, 30, angle),
    ]
    blocks = group_lines(reversed(lines), lang="en")
    assert [b.text for b in blocks] == [
        "Handicraft products might be defined as antiques and sold on"
    ]
    tilt = blocks[0].tilt
    assert tilt.angle == pytest.approx(angle, abs=0.1)
    assert (tilt.w, tilt.h) == pytest.approx((390, 118), abs=3)
    # Các dòng trả về đã xoay thẳng: mép trái bằng nhau, xếp từ trên xuống.
    assert max(ln.rect.x for ln in blocks[0].lines) - min(ln.rect.x for ln in blocks[0].lines) <= 2


def test_last_short_word_without_angle_joins():
    lines = [
        line("The gate to the old town is", 400, 300, 400, 30, 15),
        line("shut", 400, 340, 55, 30, 15, told=False),
    ]
    blocks = group_lines(lines, lang="en")
    assert [b.text for b in blocks] == ["The gate to the old town is shut"]


def test_chain_of_short_labels_without_angle():
    """Nhãn hai chữ không biết góc theo nhau vào nhóm; không có dòng nghiêng nào thì để yên."""
    lines = [line("LOADING DATA", 400, 200, 240, 40, 12)]
    lines += [line(t, 400, 260 + 60 * i, 80, 40, 12, told=False) for i, t in enumerate("AB")]
    tilted = [b for b in group_lines(lines, lang="en") if b.tilt]
    assert sum(len(b.lines) for b in tilted) == 3
    assert all(b.tilt is None for b in group_lines(lines[1:], lang="en"))


def test_flat_text_beside_tilted_text_is_untouched():
    flat = [
        OcrLine("Close", Rect(900, 100, 80, 24)),
        OcrLine("New record", Rect(900, 180, 150, 24)),
    ]
    alone = group_lines(flat, lang="en")
    both = group_lines([*flat, line("Leave the party", 200, 300, 260, 36, -14)], lang="en")
    assert [b for b in both if b.tilt is None] == alone
    assert [b.text for b in both if b.tilt] == ["Leave the party"]


def test_nearly_flat_sentence_is_drawn_flat():
    lines = [
        line("He left the village early", 400, 300, 380, 30, 2.6),
        line("in the morning", 400, 340, 220, 30, 2.2),
    ]
    blocks = group_lines(lines, lang="en")
    assert len(blocks) == 1 and blocks[0].tilt is None


def test_straighten_turns_the_picture_flat():
    import cv2

    frame = np.full((400, 600, 3), 30, np.uint8)
    pts = np.array(quad(300, 200, 200, 20, 20), np.int32)
    cv2.fillConvexPoly(frame, pts, (240, 240, 240))
    tilt = Tilt(20.0, 200.0, 20.0)
    image, rect = straighten(frame, _hull(300, 200, tilt), tilt, 8)
    assert (rect.w, rect.h) == (200, 20)
    inside = image[rect.y + 3 : rect.bottom - 3, rect.x + 3 : rect.right - 3]
    assert inside.min() > 200
    assert image[:4].max() < 60 and image[-4:].max() < 60


def test_shared_uses_the_real_corners():
    """Hai nhãn nghiêng xếp chồng: khung ôm đè nhau quá nửa, chữ thật thì không chạm nhau."""
    a = line("Texture quality", 400, 300, 300, 36, 20)
    b = line("Opponent's turn", 400, 350, 300, 36, 20)
    assert a.rect.intersection(b.rect).area > 0.4 * b.rect.area
    assert shared(a.rect, a.tilt, b.rect, b.tilt) == 0
    assert shared(a.rect, a.tilt, a.rect, a.tilt) == pytest.approx(1, abs=0.01)
    views = [
        RegionView(i, ln.rect, ln.text, (0, 0, 0), (255, 255, 255), tilt=ln.tilt)
        for i, ln in enumerate((a, b))
    ]
    assert len(drop_overlapping(views)) == 2


def test_tracker_keeps_and_moves_the_tilt():
    tracker = RegionTracker()

    def scan(x, angle):
        lines = [line("Leave the party now", x, 300, 300, 36, angle)]
        tracker.update(group_lines(lines, lang="en"))
        return tracker.regions()[0]

    assert scan(400, 15).tilt.angle == 15
    assert scan(401, 15.4).tilt.angle == 15  # nhiễu một điểm ảnh: giữ nguyên, chữ không rung
    assert scan(560, 12).tilt.angle == 12


def test_overlay_item_is_the_straight_box(qapp):
    from tests.test_gaps import screen_map

    screen = screen_map(qapp)
    tilt = Tilt(20.0, 200.0, 30.0)
    rect = _hull(300, 200, tilt)
    view = RegionView(1, rect, "Rời đội", (0, 0, 0), (255, 255, 255), pad=4, tilt=tilt)
    (item,) = items_for_regions([view], screen)
    scale = screen.to_logical(1000, 0)[0] - screen.to_logical(0, 0)[0]
    scale /= 1000
    assert item.angle == 20
    assert item.w == pytest.approx(208 * scale, abs=2) and item.h == pytest.approx(
        38 * scale, abs=2
    )


def test_overlay_paints_along_the_tilt(qapp):
    from PySide6.QtGui import QImage

    from dichtat.render.overlay import DisplayMode, OverlayItem, OverlayWindow, upright

    def paint(angle, mode=DisplayMode.REPLACE):
        win = OverlayWindow(mode=mode)
        win.resize(600, 400)
        item = OverlayItem(200, 185, 200, 30, "Rời khỏi đội", (0, 90, 0), (255, 255, 255))
        win.set_items(
            [
                item
                if not angle
                else item.__class__(
                    item.x, item.y, item.w, item.h, item.text, item.bg, item.fg, angle=angle
                )
            ]
        )
        image = QImage(600, 400, QImage.Format.Format_ARGB32)
        image.fill(0)
        win.render(image)
        return np.frombuffer(image.constBits(), np.uint8).reshape(400, 600, 4)[:, :, 3] > 128

    tilt = Tilt(25.0, 200.0, 30.0)
    mask = np.zeros((400, 600), np.uint8)
    import cv2

    cv2.fillConvexPoly(mask, corners(_hull(300, 200, tilt), tilt).astype(np.int32), 1)
    drawn = paint(25.0)
    assert (drawn & (mask > 0)).sum() > 0.97 * mask.sum()
    assert (drawn & (mask == 0)).sum() < 0.05 * mask.sum()
    # Song ngữ: bản dịch nằm ngang, ở dưới cả khung nghiêng.
    below = paint(25.0, DisplayMode.BILINGUAL)
    box = upright(OverlayItem(200, 185, 200, 30, "x", angle=25.0))
    assert np.nonzero(below.any(axis=1))[0].min() >= box.y + box.h


def test_small_helpers():
    assert straight_rect(Rect(0, 0, 10, 10), None) == Rect(0, 0, 10, 10)
    assert scale_tilt(None, 2) is None
    assert scale_tilt(Tilt(10, 40, 20), 0.5) == Tilt(10, 20, 10)
