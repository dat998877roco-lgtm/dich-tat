"""Xoá nét chữ gốc: tranh giữa các nét giữ nguyên, chữ dòng bên không lem vào nền."""

import cv2
import numpy as np
import pytest

from dichtat.core.models import Rect
from dichtat.render.erase import erased_patch
from dichtat.render.style import background_patch, border_color, needs_outline, text_color

FONT = cv2.FONT_HERSHEY_SIMPLEX


def _scene(h=200, w=500):
    """Nền có vân rõ (BGR): sọc chéo hai màu, đường nét rộng hơn nét chữ nhiều."""
    y, x = np.mgrid[0:h, 0:w]
    stripe = ((x + y) // 45) % 2
    return np.where(stripe[..., None] == 1, (90, 60, 30), (40, 70, 95)).astype(np.uint8)


def _write(img, text, x, y, color=(235, 240, 245), thick=2):
    cv2.putText(img, text, (x, y), FONT, 0.8, color, thick, cv2.LINE_AA)
    (w, h), low = cv2.getTextSize(text, FONT, 0.8, thick)
    return Rect(x - 2, y - h - 2, w + 4, h + low + 2)


def _error(patch, clean, rect, inflate):
    y, x = rect.y - inflate, rect.x - inflate
    want = clean[y : y + patch.shape[0], x : x + patch.shape[1], ::-1]
    return float(np.abs(patch.astype(int) - want.astype(int)).mean())


def test_picture_between_the_strokes_is_kept():
    clean = _scene()
    img = clean.copy()
    rect = _write(img, "Continue the journey", 60, 100)
    patch = erased_patch(img, rect, 1, 3)
    assert patch.shape == (rect.h + 6, rect.w + 6, 3)
    assert _error(patch, clean, rect, 3) < 0.5 * _error(
        background_patch(img, rect, inflate=3), clean, rect, 3
    )


def test_word_in_another_colour_is_erased_too():
    clean = np.full((120, 500, 3), 40, np.uint8)
    img = clean.copy()
    first = _write(img, "Take the", 40, 60)
    second = _write(img, "golden key", first.right + 8, 60, color=(40, 190, 250))
    rect = first.union(second)
    patch = erased_patch(img, rect, 1, 3)
    assert np.abs(patch.astype(int) - 40).max() <= 12


def test_dark_outline_is_erased():
    clean = np.full((120, 400, 3), 130, np.uint8)
    img = clean.copy()
    _write(img, "Old Tom", 40, 70, color=(0, 0, 0), thick=6)
    rect = _write(img, "Old Tom", 40, 70)
    patch = erased_patch(img, rect, 1, 4)
    assert np.abs(patch.astype(int) - 130).mean() < 4


def test_alpha_channel_is_ignored():
    img = np.dstack([_scene(), np.full((200, 500), 255, np.uint8)])
    rect = _write(img, "Load", 60, 100, color=(235, 240, 245, 255))
    assert erased_patch(img, rect, 1).shape[2] == 3


@pytest.mark.parametrize(
    ("rect", "rows"),
    [
        (Rect(60, 80, 200, 30), 0),  # chữ dọc, không biết số hàng
        (Rect(60, 80, 200, 6), 1),
        (Rect(700, 80, 200, 30), 1),  # ngoài khung hình
    ],
)
def test_gives_up(rect, rows):
    assert erased_patch(_scene(), rect, rows) is None


def test_rect_at_the_corner_of_the_frame():
    img = _scene()
    rect = _write(img, "Quit", 0, 20)
    assert erased_patch(img, rect, 1, 5) is not None


def test_soft_glow_around_the_text_is_left_to_the_other_way():
    img = np.full((120, 400, 3), 30, np.uint8)
    glow = img.copy()
    _write(glow, "New Journey", 40, 70, color=(255, 190, 90), thick=9)
    img = cv2.GaussianBlur(glow, (0, 0), 4)
    rect = _write(img, "New Journey", 40, 70)
    assert erased_patch(img, rect, 1, 3) is None


def test_large_paragraph():
    clean = _scene(400, 900)
    img = clean.copy()
    lines = ["the harvest was poor this year but we managed to"] * 8
    rects = [_write(img, t, 40, 60 + 34 * i) for i, t in enumerate(lines)]
    rect = rects[0].union(rects[-1])
    patch = erased_patch(img, rect, 8, 4)
    assert _error(patch, clean, rect, 4) < _error(
        background_patch(img, rect, inflate=4), clean, rect, 4
    )


@pytest.mark.parametrize("make", [erased_patch, None])
def test_letters_of_the_next_line_do_not_smear(make):
    img = np.full((160, 400, 3), 40, np.uint8)
    rects = [_write(img, t, 40, 40 + 25 * i) for i, t in enumerate(("Mira", "Old Tom", "Guard"))]
    middle, others = rects[1], [rects[0], rects[2]]
    if make is None:
        patch = background_patch(img, middle, inflate=4, avoid=others)
        assert np.abs(background_patch(img, middle, inflate=4).astype(int) - 40).max() > 25
    else:
        patch = make(img, middle, 1, 4, others)
    assert np.abs(patch.astype(int) - 40).max() <= 12


def test_all_four_sides_taken_by_other_text():
    img = np.full((100, 200, 3), 40, np.uint8)
    others = [Rect(0, 0, 200, 40), Rect(0, 60, 200, 40), Rect(0, 0, 60, 100), Rect(120, 0, 80, 100)]
    assert background_patch(img, Rect(60, 40, 60, 20), avoid=others) is None


def test_text_colour_measured_against_the_picture_below():
    # Nửa trái nền sáng, nửa phải nền tối: so với một màu nền chung thì nửa tối bị nhận là chữ.
    img = np.full((120, 400, 3), 170, np.uint8)
    img[:, 150:] = 25
    rect = _write(img, "Load a saved file", 40, 70, color=(60, 200, 250))
    patch = erased_patch(img, rect, 1, 3)
    r, g, b = text_color(img, rect, border_color(img, rect), patch, 3)
    assert abs(r - 250) + abs(g - 200) + abs(b - 60) < 90


@pytest.mark.parametrize(
    ("under", "fg", "want"),
    [
        ([30, 30, 30], (240, 240, 240), False),
        ([120, 120, 120], (150, 150, 150), False),  # chữ xám trên nút xám: kiểu của game
        ([30, 200, 30], (240, 240, 240), True),  # một mảng sáng trên nền tối
    ],
)
def test_outline_only_where_text_sinks_into_the_picture(under, fg, want):
    patch = np.zeros((30, 90, 3), np.uint8)
    for i, level in enumerate(under):
        patch[:, 30 * i : 30 * (i + 1)] = level
    assert needs_outline(patch, fg) is want
