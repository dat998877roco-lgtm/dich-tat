"""Chữ gốc đậm thì bản dịch cũng đậm (render/weight.py và phần chọn phông trong overlay.py)."""

from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath

from dichtat.core.models import Rect
from dichtat.render.overlay import OverlayItem, layout_replace_all
from dichtat.render.style import SourceInk, source_ink
from dichtat.render.weight import BOLD_SCORE, bold_score
from tests.test_overlay import _inside


def _draw(family, text, px, bold, fg="#f5f5f5", bg="#181c28", outline=False):
    """Một nhãn vẽ sẵn: khung hình BGRA và khung chữ quanh nó."""
    font = QFont(family)
    font.setPixelSize(px)
    font.setBold(bold)
    ink = QFontMetricsF(font).tightBoundingRect(text)
    image = QImage(700, 120, QImage.Format.Format_RGB32)
    image.fill(QColor(bg))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    at = QPointF(20, 80)
    if outline:
        path = QPainterPath()
        path.addText(at, font, text)
        pen = painter.pen()
        pen.setColor(QColor("black"))
        pen.setWidthF(4)
        painter.strokePath(path, pen)
    painter.setFont(font)
    painter.setPen(QColor(fg))
    painter.drawText(at, text)
    painter.end()
    frame = np.frombuffer(image.constBits(), np.uint8).reshape(120, 700, 4).copy()
    box = Rect(
        int(20 + ink.x()) - 4, int(80 + ink.y()) - 4, int(ink.width()) + 9, int(ink.height()) + 9
    )
    return frame, box


@pytest.mark.parametrize("outline", [False, True])
@pytest.mark.parametrize("px", [18, 28, 44])
def test_bold_score_tells_bold_from_normal(qapp, sans, px, outline):
    def score(text, bold):
        frame, box = _draw(sans, text, px, bold, outline=outline)
        return bold_score(text, source_ink(frame, box, text))

    words = ["Start Game", "Quest Log", "Exchange rewards"]
    normal, heavy = ([score(w, b) for w in words] for b in (False, True))
    if None in normal + heavy:
        pytest.skip("máy này thiếu phông mẫu có bản đậm")
    assert max(normal) < BOLD_SCORE < min(heavy)


def test_bold_score_without_a_measurement(qapp):
    assert bold_score("Start", None) is None
    assert bold_score("Start", SourceInk(20.0, 1, 1)) is None  # chưa đo bề dày nét
    assert bold_score("   ", SourceInk(20.0, 1, 1, 0.1)) is None


def _bold(items, base=None):
    lays = layout_replace_all(items, base or QFont("DejaVu Sans"), 48)
    return [lay.font.bold() for lay in lays]


def _menu(weights, x=100, src_px=20):
    words = ["Bắt đầu", "Tiếp tục", "Cài đặt", "Thoát", "Kho đồ"]
    return [
        OverlayItem(x, 100 + 60 * i, 260, 34, words[i], src_px=src_px, weight=w)
        for i, w in enumerate(weights)
    ]


def test_one_menu_has_one_weight(qapp):
    assert _bold(_menu([1.0, 0.9, 0.1, 1.1, None])) == [True] * 5
    assert _bold(_menu([0.1, 0.0, 0.9, -0.2, None])) == [False] * 5
    assert _bold(_menu([None, None])) == [False] * 2


def test_bold_title_over_a_normal_menu(qapp):
    title = OverlayItem(100, 20, 400, 60, "Cửa hàng", src_px=44, weight=1.0)
    assert _bold([title, *_menu([0.0, 0.1, 0.0])]) == [True, False, False, False]


def test_labels_linked_through_a_neighbour_agree(qapp):
    # Cỡ đo lệch dần 20, 22, 25: mục đầu và mục cuối không sát cỡ nhau nhưng vẫn là một menu.
    sizes = (20, 22, 25)
    items = [replace(it, src_px=px) for it, px in zip(_menu([1.0, 0.9, 0.2]), sizes, strict=True)]
    assert _bold(items) == [True] * 3


def test_paragraphs_and_the_users_own_choice(qapp):
    paragraph = OverlayItem(100, 100, 400, 90, "Một đoạn văn dài hơn một dòng", weight=1.0)
    assert _bold([paragraph]) == [False]  # chưa đo được cỡ chữ gốc thì vẽ như trước
    base = QFont("DejaVu Sans")
    base.setBold(True)
    assert _bold(_menu([0.0, 0.0]), base) == [True] * 2


def test_bold_translation_stays_inside_the_box(qapp):
    for text, w in (("Nhận phần thưởng hằng ngày", 90), ("Bắt đầu", 60), ("Kho đồ", 30)):
        item = OverlayItem(100, 100, w, 30, text, src_px=20, weight=1.0)
        lay = layout_replace_all([item], QFont("DejaVu Sans"), 48)[0]
        assert lay.font.bold() and _inside(item, lay)
