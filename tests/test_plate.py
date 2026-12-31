"""Dải nền tối sau phụ đề YouTube (render/plate.py) và tấm nền phủ trọn nó."""

from __future__ import annotations

import numpy as np

from dichtat.core.models import Rect
from dichtat.render.plate import Plate, find_plate, keep_steady

ROW = 40  # chiều cao một dải
BOX = Rect(200, 300, 400, 72)  # khung chữ hai dòng
PAD = 9


def scene(seed: int = 1, level: int = 170) -> np.ndarray:
    """Cảnh phim loang màu, đủ sáng để thấy mép dải."""
    rng = np.random.default_rng(seed)
    small = rng.integers(level - 60, level + 60, (18, 32, 3), dtype=np.uint8)
    big = np.kron(small, np.ones((40, 40, 1), np.uint8))
    return np.dstack([big, np.full(big.shape[:2], 255, np.uint8)]).astype(np.uint8)


def with_caption(frame: np.ndarray, second: int = 180) -> tuple[np.ndarray, Rect]:
    """Hai dải: dòng trên đầy, dòng dưới rộng `second`. Trả về ảnh và khung trọn hai dải."""
    out = frame.copy()
    top = BOX.y - 4
    for k, wide in enumerate((BOX.w, second)):
        y = top + k * ROW
        part = out[y : y + ROW, BOX.x - PAD : BOX.x + wide + PAD, :3]
        part[:] = (part * 0.25 + 6).astype(np.uint8)
        for x in range(BOX.x, BOX.x + wide - 4, 12):  # nét chữ
            out[y + 8 : y + 30, x : x + 4, :3] = 255
    return out, Rect(BOX.x - PAD, top, BOX.w + 2 * PAD, 2 * ROW)


def close(a: Rect, b: Rect, by: int = 2) -> bool:
    return all(
        abs(p - q) <= by
        for p, q in ((a.x, b.x), (a.y, b.y), (a.right, b.right), (a.bottom, b.bottom))
    )


def test_plate_covers_both_rows_of_the_dark_band():
    for seed in range(5):
        frame, band = with_caption(scene(seed))
        plate = find_plate(frame, BOX, 2)
        assert plate is not None
        assert close(plate.around(BOX), band)
        assert max(plate.color) < 80


def test_row_that_just_started_still_shows_its_bottom_edge():
    frame, band = with_caption(scene(3), second=70)
    plate = find_plate(frame, BOX, 2)
    assert plate is not None and plate.around(BOX).bottom >= band.bottom - 1


def test_no_plate_on_plain_scene_dark_scene_or_tiny_text():
    assert find_plate(scene(2), BOX, 2) is None
    assert find_plate(np.zeros((720, 1280, 4), np.uint8), BOX, 2) is None
    frame, _ = with_caption(scene(2))
    assert find_plate(frame, Rect(200, 300, 400, 12), 2) is None


def test_plate_at_the_edge_of_the_window_does_not_fail():
    frame, _ = with_caption(scene(4))
    cut = frame[: BOX.bottom + 2, BOX.x - 3 :]
    find_plate(cut, Rect(3, BOX.y, BOX.w, BOX.h), 2)
    find_plate(cut, Rect(-5, BOX.y, BOX.w, BOX.h + 40), 2)


def test_small_changes_do_not_move_the_plate():
    old = Plate(9, 4, 9, 4, (10, 10, 10))
    assert keep_steady(old, Plate(10, 5, 9, 3, (20, 20, 20))) == Plate(9, 4, 9, 4, (20, 20, 20))
    far = Plate(16, 4, 9, 4, (10, 10, 10))
    assert keep_steady(old, far) == far
    assert keep_steady(far, old) == far  # chỉ lớn lên, không co lại giữa câu
    bright = Plate(9, 4, 9, 4, (60, 50, 40))
    assert keep_steady(old, bright) == old
    assert keep_steady(old, None) == old
    assert keep_steady(None, None) is None


def _scanner(frame: np.ndarray):  # noqa: ANN202
    from dichtat.app.window_mode import WindowScanner

    scanner = WindowScanner(lambda _: None, lambda _: None, lambda: None)
    h, w = frame.shape[:2]
    scanner._frame, scanner._origin = frame, Rect(0, 0, w, h)
    region = scanner._tracker.roll(None, BOX, "very few people live now", True)
    region.stale_text = "rất ít người sống ở đây"
    return scanner


def test_caption_view_covers_the_band_and_keeps_text_inside_the_text_box():
    frame, band = with_caption(scene(1))
    (view,) = _scanner(frame).snapshot()
    covered = Rect(
        view.rect.x - view.pad,
        view.rect.y - view.pad,
        view.rect.w + 2 * view.pad,
        view.rect.h + 2 * view.pad,
    )
    assert covered.x <= band.x and covered.y <= band.y
    assert covered.right >= band.right and covered.bottom >= band.bottom
    assert view.bg_patch is not None and view.bg_patch.shape == (covered.h, covered.w, 3)
    assert view.text_rect is not None and view.text_rect.w <= BOX.w + 12
    assert view.fg == (255, 255, 255)


def test_caption_without_a_band_is_drawn_as_before():
    (view,) = _scanner(scene(2)).snapshot()
    assert view.rect == BOX and view.text_rect is None


def test_band_that_touches_other_text_is_left_alone():
    from dichtat.core.models import OcrLine, TextBlock

    frame, band = with_caption(scene(1))
    scanner = _scanner(frame)
    near = Rect(BOX.x, BOX.bottom + 2, 300, 20)
    region = scanner._tracker._add(TextBlock((OcrLine("Title", near),), near, "Title"))
    region.stale_text = "Tiêu đề"
    views = scanner.snapshot()
    assert next(v for v in views if v.text != "Tiêu đề").rect == BOX
