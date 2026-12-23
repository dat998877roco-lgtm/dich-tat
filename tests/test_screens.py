import numpy as np

from dichtat.core.models import Rect
from dichtat.render.screens import (
    QtScreen,
    build_screen_maps,
    crop,
    physical_rect_to_logical,
    place_near,
    screen_containing,
    selection_to_physical,
)

# Màn chính 1920x1080 scale 100%, màn phụ bên trái 2560x1440 scale 150% (logic 1707x960)
QT = [
    QtScreen(r"\\.\DISPLAY1", Rect(0, 0, 1920, 1080), 1.0),
    QtScreen(r"\\.\DISPLAY2", Rect(-2560, 0, 1707, 960), 1.5),
]
WIN = [(r"\\.\DISPLAY1", Rect(0, 0, 1920, 1080)), (r"\\.\DISPLAY2", Rect(-2560, 0, 2560, 1440))]


def test_build_by_name_origin_estimate():
    maps = build_screen_maps(QT, WIN)
    assert [m.source for m in maps] == ["name", "name"]
    assert maps[1].physical == Rect(-2560, 0, 2560, 1440)
    renamed = [QtScreen("X", Rect(-2560, 0, 1707, 960), 1.5)]
    assert build_screen_maps(renamed, WIN)[0].source == "origin"
    est = build_screen_maps(QT, [])
    assert [m.source for m in est] == ["estimate", "estimate"]
    assert est[1].physical == Rect(-2560, 0, 2560, 1440)  # 1707 * 1.5 = 2560.5 -> 2560


def test_selection_scaled_screen():
    m = build_screen_maps(QT, WIN)[1]
    # kéo từ (100, 50) tới (300, 150) logic, theo chiều ngược lại
    r = selection_to_physical(m, 300, 150, 100, 50)
    sx = 2560 / 1707
    assert r.x == round(-2560 + 100 * sx) and r.y == round(50 * 1440 / 960)
    assert abs(r.w - 200 * sx) <= 1 and abs(r.h - 150) <= 1


def test_selection_clipped_to_screen():
    m = build_screen_maps(QT, WIN)[0]
    r = selection_to_physical(m, -50, -50, 5000, 20)
    assert r == Rect(0, 0, 1920, 20)


def test_physical_to_logical_and_containing():
    maps = build_screen_maps(QT, WIN)
    assert screen_containing(maps, Rect(-100, 10, 50, 50)).name.endswith("2")
    lg = physical_rect_to_logical(maps, Rect(-2560 + 300, 150, 600, 300))
    assert lg == Rect(-2560 + 200, 100, 400, 200)
    assert physical_rect_to_logical([], Rect(0, 0, 1, 1)) is None
    # Không giao màn nào: lấy màn đầu tiên
    assert screen_containing(maps, Rect(9000, 9000, 5, 5)) is maps[0]


def test_place_near():
    avail = Rect(0, 0, 1920, 1040)
    assert place_near(Rect(100, 100, 400, 100), (460, 340), avail) == (100, 208)
    # sát đáy: đặt phía trên
    assert place_near(Rect(100, 900, 400, 100), (460, 340), avail) == (100, 552)
    # cao gần hết màn: đặt bên phải
    assert place_near(Rect(100, 50, 400, 950), (460, 340), avail) == (508, 50)
    # sát mép phải: kẹp lại trong màn hình
    x, y = place_near(Rect(1800, 100, 100, 50), (460, 340), avail)
    assert x == 1920 - 460 and y == 158


def test_crop():
    shot = np.arange(10 * 20 * 4, dtype=np.uint8).reshape(10, 20, 4)
    origin = Rect(-5, 0, 20, 10)
    part = crop(shot, origin, Rect(-10, 2, 10, 3))
    assert part.shape == (3, 5, 4)
    assert (part == shot[2:5, 0:5]).all()
    assert crop(shot, origin, Rect(100, 100, 5, 5)) is None
