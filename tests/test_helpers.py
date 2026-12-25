import numpy as np
import pytest

from dichtat.core.metrics import cer, edit_distance, percentile
from dichtat.core.models import OcrLine, Rect
from dichtat.engines.ocr.windows_ocr import (
    _text_angle,
    _to_bgra,
    boxes_rect,
    clean_cjk_spaces,
    split_at_wide_gaps,
    unrotate_box,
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
    boxes = [
        (w.bounding_rect.x, w.bounding_rect.y, w.bounding_rect.width, w.bounding_rect.height)
        for w in words
    ]
    assert boxes_rect(boxes, 3) == Rect(10, 20, 60, 12)


def test_windows_ocr_line_is_cut_where_a_label_and_its_value_sit_far_apart():
    """Windows OCR đọc 'Currently Set' và 'Not Set' (Master Duel, cách nhau cả trăm điểm ảnh) thành
    một dòng: cắt ra hai mẩu, và bộ gom dòng không nối chúng lại. Chữ thường, dòng căn đều hai bên
    và chữ dọc giữ nguyên một dòng."""
    from dichtat.core.grouping import group_lines

    label_value = [(10, 20, 90, 22), (106, 20, 32, 22), (300, 20, 34, 22), (340, 20, 32, 22)]
    assert split_at_wide_gaps(label_value) == [[0, 1], [2, 3]]
    sentence = [(10, 20, 60, 22), (78, 22, 40, 20), (126, 20, 70, 24)]
    assert split_at_wide_gaps(sentence) == [[0, 1, 2]]
    justified = [(10, 20, 60, 22), (100, 20, 40, 22), (170, 20, 70, 22)]  # cách 30 điểm ảnh
    assert split_at_wide_gaps(justified) == [[0, 1, 2]]
    vertical = [(50, 10, 24, 24), (50, 36, 24, 24), (50, 62, 24, 24)]
    assert split_at_wide_gaps(vertical) == [[0, 1, 2]]
    assert split_at_wide_gaps([]) == []

    parts = [
        OcrLine("Currently Set", boxes_rect(label_value[:2], 1), lang="en"),
        OcrLine("Not Set", boxes_rect(label_value[2:], 1), lang="en"),
    ]
    assert [b.text for b in group_lines(parts)] == ["Currently Set", "Not Set"]


def test_windows_ocr_box_rotated_back_by_its_text_angle():
    """Laptop 24/12, Master Duel: ảnh cắt 720x336, Windows OCR cho góc chữ 6,5 độ và đặt 'Not Set'
    ở (27,39) trong ảnh cắt, chữ thật ở (43,8): xoay ngược quanh tâm ảnh ra khoảng (42,6)."""
    x, y, w, h = unrotate_box(27, 39, 70, 21, 6.5, 360, 168)
    assert abs(x - 42.3) < 1 and abs(y - 6.0) < 1 and (w, h) == (70, 21)
    assert unrotate_box(27, 39, 70, 21, 0.0, 360, 168) == (27, 39, 70, 21)

    class Result:
        text_angle = None

    assert _text_angle(Result()) == 0.0
    Result.text_angle = 6.5
    assert _text_angle(Result()) == 6.5
    assert _text_angle(object()) == 0.0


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


def test_text_color_reads_game_text_colour():
    """Bản dịch cùng màu chữ game (Master Duel: chữ vàng chanh trên nền tối)."""
    from dichtat.core.models import Rect
    from dichtat.render.style import text_color, text_color_for

    def frame_with(fg, bg, stroke=3):
        f = np.zeros((40, 120, 4), dtype=np.uint8)
        f[..., :3] = (bg[2], bg[1], bg[0])  # BGRA
        for x in range(10, 110, 9):  # các nét chữ dọc, viền khử răng cưa nửa màu
            f[8:32, x : x + stroke, :3] = (fg[2], fg[1], fg[0])
            mid = [(a + b) // 2 for a, b in zip(fg, bg, strict=True)]
            f[8:32, x + stroke, :3] = (mid[2], mid[1], mid[0])
        f[12:14, 10:110, :3] = (fg[2], fg[1], fg[0])
        return f

    rect = Rect(5, 5, 110, 30)
    lime, dark = (220, 235, 60), (25, 25, 30)
    assert text_color(frame_with(lime, dark), rect, dark) == lime
    black, yellow = (0, 0, 0), (210, 180, 40)
    assert text_color(frame_with(black, yellow), rect, yellow) == black
    # Không chắc chắn thì dùng đen/trắng như trước: chữ gần màu nền, vùng quá nhỏ, không có chữ
    near = (35, 35, 40)
    assert text_color(frame_with(near, dark), rect, dark) == text_color_for(dark)
    assert text_color(frame_with(lime, dark), Rect(5, 5, 3, 3), dark) == text_color_for(dark)
    blank = frame_with(dark, dark)
    assert text_color(blank, rect, dark) == text_color_for(dark)
    # Màu đo được không đủ tương phản với nền: đen/trắng
    grey = (120, 120, 120)
    assert text_color(frame_with((150, 150, 150), grey), rect, grey) == text_color_for(grey)
