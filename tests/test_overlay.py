import os

import pytest

from dichtat.core.models import Rect
from dichtat.render.coords import ScreenInfo, physical_to_logical, screen_for

pyside = pytest.importorskip("PySide6")


def test_physical_to_logical_two_screens():
    s1 = ScreenInfo(0, 0, 1920, 1080, 1.0)
    s2 = ScreenInfo(1920, 0, 1280, 720, 1.5)  # vật lý 1920x1080, scale 150%
    assert screen_for(Rect(2000, 100, 10, 10), [s1, s2]) is s2
    lr = physical_to_logical(Rect(2220, 150, 300, 60), [s1, s2])
    assert (lr.x, lr.y, lr.w, lr.h) == (2120.0, 100.0, 200.0, 40.0)
    lr1 = physical_to_logical(Rect(100, 100, 50, 20), [s1, s2])
    assert (lr1.x, lr1.w) == (100.0, 50.0)


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_fit_font_shrinks_long_text(qapp):
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import MIN_FONT_PX, fit_font

    base = QFont("DejaVu Sans")
    short_font, short_h = fit_font(base, "Xin chào", 200, 30)
    long_text = "Hãy tìm thanh kiếm bị mất trong hang động phía bắc ngôi làng " * 2
    long_font, long_h = fit_font(base, long_text, 200, 30)
    assert long_font.pixelSize() < short_font.pixelSize()
    assert short_h <= 30
    assert long_font.pixelSize() >= MIN_FONT_PX


@pytest.mark.parametrize("mode", ["replace", "bilingual"])
def test_overlay_paints_items(qapp, mode):
    from dichtat.render.overlay import DisplayMode, OverlayItem, OverlayWindow

    w = OverlayWindow(mode=DisplayMode(mode))
    w.resize(300, 120)
    w.set_items([OverlayItem(10, 10, 200, 24, "Nhiệm vụ: Tìm chìa khóa", bg=(0, 0, 128))])
    img = w.grab().toImage()
    y = 15 if mode == "replace" else 40
    assert img.pixelColor(12, y).blue() > 60
    w.clear()
    assert w._items == []
