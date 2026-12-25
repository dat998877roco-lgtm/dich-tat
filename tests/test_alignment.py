"""Chữ gốc căn trái, giữa, phải (core/alignment.py)."""

import pytest

from dichtat.core.alignment import CENTER, LEFT, RIGHT, column_aligns, lines_align, row_count
from dichtat.core.models import OcrLine, Rect


def lines(*spans, h=20, step=28):
    return [
        OcrLine(f"dòng {i}", Rect(x0, 100 + i * step, x1 - x0, h))
        for i, (x0, x1) in enumerate(spans)
    ]


@pytest.mark.parametrize(
    ("spans", "expected"),
    [
        (((100, 500), (200, 401)), CENTER),  # phụ đề hai dòng
        (((100, 500), (101, 320)), LEFT),
        (((140, 500), (100, 498), (100, 260)), LEFT),  # đoạn văn thụt đầu dòng
        (((140, 500), (100, 300)), LEFT),
        (((180, 400), (100, 398)), RIGHT),
        (((300, 500), (220, 501), (350, 499)), RIGHT),
        (((100, 500), (102, 498)), None),  # dài bằng nhau: không biết
        (((108, 500), (100, 508), (116, 492)), CENTER),  # so le ít nhưng ba dòng cùng tâm
        (((100, 500),), None),
        ((), None),
    ],
)
def test_lines_align(spans, expected):
    assert lines_align(lines(*spans)) == expected


def test_row_split_by_ocr_counts_as_one_row():
    parts = [
        OcrLine("The years of", Rect(100, 100, 180, 20)),
        OcrLine("isolation", Rect(300, 101, 200, 20)),
        OcrLine("stressor", Rect(220, 128, 160, 20)),
    ]
    assert lines_align(parts) == CENTER


def test_vertical_text_is_unknown():
    cols = [OcrLine("縦書き", Rect(200, 50, 20, 200)), OcrLine("の文", Rect(170, 80, 20, 100))]
    assert lines_align(cols) is None


def column(*spans, h=20, step=50):
    return [Rect(x0, 100 + i * step, x1 - x0, h) for i, (x0, x1) in enumerate(spans)]


def test_menu_column():
    left = column((100, 180), (101, 260), (100, 150))
    assert column_aligns(left, [None] * 3) == [LEFT] * 3
    middle = column((160, 240), (100, 300), (175, 226))
    assert column_aligns(middle, [None] * 3) == [CENTER] * 3
    right = column((220, 300), (140, 301), (250, 300))
    assert column_aligns(right, [None] * 3) == [RIGHT] * 3


def test_label_as_wide_as_its_neighbour_follows_the_column():
    rects = column((100, 180), (101, 206), (100, 202), (102, 300))
    assert column_aligns(rects[1:3], [None] * 2) == [None, None]
    assert column_aligns(rects, [None] * 4) == [LEFT] * 4


def test_no_evidence_stays_unknown():
    assert column_aligns(column((100, 200), (101, 201)), [None] * 2) == [None, None]
    assert column_aligns([Rect(100, 100, 80, 20)], [None]) == [None]
    tabs = [Rect(100, 100, 80, 20), Rect(300, 100, 120, 20)]  # cùng hàng
    assert column_aligns(tabs, [None] * 2) == [None, None]
    pair = column((220, 300), (140, 301))  # chỉ hai nhãn thẳng mép phải
    assert column_aligns(pair, [None] * 2) == [None, None]
    far = [Rect(100, 100, 80, 20), Rect(100, 600, 200, 20)]
    assert column_aligns(far, [None] * 2) == [None, None]


def test_known_align_is_kept_and_not_used_as_evidence():
    rects = column((100, 180), (100, 260))
    assert column_aligns(rects, [CENTER, None]) == [CENTER, None]


def test_row_count():
    assert row_count(lines((100, 500), (200, 401))) == 2
    assert row_count(lines((100, 500))) == 1
    assert row_count([]) == 0
    assert row_count([OcrLine("縦書き", Rect(200, 50, 20, 200))]) == 0
