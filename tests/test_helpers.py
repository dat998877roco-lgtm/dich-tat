import numpy as np
import pytest

from dichtat.core.metrics import cer, edit_distance, percentile
from dichtat.core.models import Rect
from dichtat.engines.ocr.windows_ocr import (
    _to_bgra,
    _words_rect,
    clean_cjk_spaces,
    upscale_factor,
)
from dichtat.render.style import border_color, text_color_for


def test_cer_and_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert cer("Hello", "Hello") == 0.0
    assert cer("Hel1o", "Hello") == pytest.approx(0.2)
    assert cer("", "") == 0.0 and cer("x", "") == 1.0


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)
    assert percentile([5], 90) == 5
    with pytest.raises(ValueError):
        percentile([], 50)


def test_border_color_ignores_text_inside():
    frame = np.zeros((50, 50, 4), np.uint8)
    frame[:, :, :3] = (200, 100, 50)  # BGR -> RGB (50, 100, 200)
    frame[20:30, 20:30, :3] = 255  # "chữ" trắng bên trong
    assert border_color(frame, Rect(20, 20, 10, 10)) == (50, 100, 200)


def test_border_color_at_image_edge():
    frame = np.full((10, 10, 3), 30, np.uint8)
    assert border_color(frame, Rect(0, 0, 10, 10)) == (30, 30, 30)


def test_text_color_contrast():
    assert text_color_for((0, 0, 0)) == (255, 255, 255)
    assert text_color_for((250, 250, 250)) == (0, 0, 0)


def test_windows_ocr_pure_helpers():
    assert clean_cjk_spaces("你 好 世 界 OK") == "你好世界 OK"
    assert upscale_factor(20, 48) == 3
    assert upscale_factor(60, 48) == 1
    assert upscale_factor(5, 48) == 4
    assert _to_bgra(np.zeros((2, 3, 3), np.uint8)).shape == (2, 3, 4)
    assert _to_bgra(np.zeros((2, 3), np.uint8)).shape == (2, 3, 4)
    with pytest.raises(ValueError):
        _to_bgra(np.zeros((2, 3), np.float32))


class _BR:
    def __init__(self, x, y, w, h):
        self.x, self.y, self.width, self.height = x, y, w, h


class _W:
    def __init__(self, *r):
        self.bounding_rect = _BR(*r)


def test_words_rect_scales_back():
    words = [_W(30, 60, 60, 30), _W(120, 60, 90, 36)]
    assert _words_rect(words, 3) == Rect(10, 20, 60, 12)


def test_strip_footnotes():
    from dichtat.context.normalize import strip_footnotes

    assert strip_footnotes("games[l and use") == "games and use"
    assert strip_footnotes("origins[1] in tabletop[12].") == "origins in tabletop."
    assert strip_footnotes("text [citation needed] here") == "text here"
    assert (
        strip_footnotes("Press [E] to talk, [Space] to skip")
        == "Press [E] to talk, [Space] to skip"
    )
    assert strip_footnotes("Level [10] boss") == "Level boss"
    assert strip_footnotes("no change") == "no change"
    assert strip_footnotes("experience.[ ] Usually") == "experience. Usually"
    assert strip_footnotes("a [] b") == "a b"
    # Trang Trung/Nhật: chú thích liền nhau ở cuối câu, viết liền chữ, ngoặc toàn chiều
    assert strip_footnotes("的关键。[1][2][3]") == "的关键。"
    assert strip_footnotes("概要[1]と[2]、[注 1]だ。") == "概要と、だ。"
    assert strip_footnotes("游戏（英语：RPG）［1］，是") == "游戏（英语：RPG），是"
    assert strip_footnotes("real-time[12][l.") == "real-time."
    assert strip_footnotes("[1]x") == "[1]x"  # ngay sau là chữ Latinh: không phải chú thích
