"""Xuống dòng bản dịch: không cắt đôi từ ghép, chữ căn giữa thì các dòng dài đều."""

import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QFontMetricsF

from dichtat.render.overlay import OverlayItem, layout_ink, layout_replace
from dichtat.render.text_style import DEFAULT_FONT, make_font
from dichtat.render.tidy_wrap import (
    NBSP,
    compound_spans,
    even_width,
    keep_compounds,
    line_starts,
    plain,
)

TEXT = "Cơn bão khủng khiếp này phá hủy cả thành phố, dân làng không thể chịu đựng được nữa."


@pytest.fixture
def font(qapp):
    return make_font(DEFAULT_FONT, 20, False)


def _cuts(font, text, width):
    starts = line_starts(font, text, width)[1:]
    return [text[a:b] for a, b in compound_spans(text) if any(a < s < b for s in starts)]


def test_finds_compounds_and_names():
    def words(text):
        return [text[a:b] for a, b in compound_spans(text)]

    found = ["khủng khiếp", "phá hủy", "thành phố", "dân làng", "không thể", "chịu đựng"]
    assert words(TEXT) == found
    assert words("gặp Robert Turner, Lý Bạch") == ["Robert Turner", "Lý Bạch"]
    assert words("cả thành, phố nhỏ") == []  # dấu phẩy ở giữa: không phải một từ
    assert words("OK") == words("") == []


@pytest.mark.parametrize("width", range(150, 620, 23))
def test_fewer_cut_words_at_the_same_size(font, width):
    fm = QFontMetricsF(font)
    out = keep_compounds(font, TEXT, width)
    assert plain(out) == TEXT
    assert len(line_starts(font, out, width)) == len(line_starts(font, TEXT, width))
    assert len(_cuts(font, out, width)) <= len(_cuts(font, TEXT, width))
    assert fm.boundingRect(QRectF(0, 0, width, 1e6), 0x1000, out).width() <= width + 0.5


def test_keeps_the_words_that_fit_when_others_do_not(font):
    widths = [w for w in range(100, 620) if _cuts(font, TEXT, w)]
    fixed = [w for w in widths if not _cuts(font, keep_compounds(font, TEXT, w), w)]
    partly = [w for w in widths if w not in fixed and NBSP in keep_compounds(font, TEXT, w)]
    assert len(fixed) > 0.3 * len(widths) and partly


def test_even_width_keeps_the_number_of_lines(font):
    text = "Chúng ta phải rời khỏi đây trước khi trời sáng, nếu không thì muộn mất."
    fm = QFontMetricsF(font)
    width = fm.horizontalAdvance(text) * 0.9  # hai dòng, dòng dưới chỉ vài chữ
    narrow = even_width(font, text, width)
    assert len(line_starts(font, text, narrow)) == len(line_starts(font, text, width)) == 2
    assert narrow < 0.65 * fm.horizontalAdvance(text)
    assert even_width(font, "Một dòng", width) == width


@pytest.mark.parametrize("align", ["left", "center", "right", None])
def test_replace_layout_stays_in_the_box_with_whole_words(qapp, align):
    base = make_font(DEFAULT_FONT, 16, False)
    item = OverlayItem(40, 30, 330, 96, TEXT, (0, 0, 0), (255, 255, 255), align=align)
    lay = layout_replace(item, TEXT, base, 48)
    ink = layout_ink(lay)
    assert plain(lay.text) == TEXT and not lay.single
    assert ink.left() >= item.x - 1 and ink.right() <= item.x + item.w + 1
    assert ink.top() >= item.y - 1 and ink.bottom() <= item.y + item.h + 1
    if align == "center":
        assert lay.text_rect.center().x() == pytest.approx(item.x + item.w / 2, abs=0.6)
