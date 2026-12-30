"""Chữ gốc có chân thì bản dịch cũng có chân (render/serif.py, chọn phông trong overlay.py)."""

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtCore import QPointF
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetricsF, QImage, QPainter

from dichtat.core.models import Rect
from dichtat.render import serif
from dichtat.render.overlay import OverlayItem, layout_replace_all
from dichtat.render.serif import SERIF_SCORE, serif_score, strips
from dichtat.render.text_style import DEFAULT_FONT, SERIF_FONTS, serif_font
from tests.test_overlay import _inside


def _draw(lines, family, px, fg="#f5f5f5", bg="#181c28"):
    """Vài dòng chữ vẽ sẵn: khung hình BGRA và khung chữ quanh chúng."""
    if family not in QFontDatabase.families():
        pytest.skip(f"máy này không có phông {family}")
    font = QFont(family)
    font.setPixelSize(px)
    fm = QFontMetricsF(font)
    pitch = round(px * 1.4)
    image = QImage(900, 300, QImage.Format.Format_RGB32)
    image.fill(QColor(bg))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.setFont(font)
    painter.setPen(QColor(fg))
    for i, line in enumerate(lines):
        painter.drawText(QPointF(20, 60 + i * pitch), line)
    painter.end()
    frame = np.frombuffer(image.constBits(), np.uint8).reshape(300, 900, 4).copy()
    first, last = (fm.tightBoundingRect(lines[i]) for i in (0, -1))
    top = int(60 + first.y()) - 3
    bottom = int(60 + (len(lines) - 1) * pitch + last.bottom()) + 4
    width = max(int(fm.horizontalAdvance(line)) for line in lines) + 8
    return frame, Rect(16, top, width, bottom - top)


FAMILIES = [
    ("DejaVu Serif", True),
    ("Liberation Serif", True),
    ("DejaVu Sans", False),
    ("Liberation Sans", False),
    ("Times New Roman", True),
    ("Cambria", True),
    ("Segoe UI", False),
    ("Arial", False),
]


@pytest.mark.parametrize("px", [18, 28, 44])
@pytest.mark.parametrize(("family", "footed"), FAMILIES)
def test_serif_score_tells_the_two_kinds_apart(qapp, family, footed, px):
    scores = []
    for text in ("Start Game", "Quest Log", "Exchange rewards"):
        for colors in ({}, {"fg": "#201810", "bg": "#e6dcc0"}):
            frame, box = _draw([text], family, px, **colors)
            scores.append(serif_score(frame, box, text))
    assert None not in scores
    middle = sorted(scores)[len(scores) // 2]
    assert middle > SERIF_SCORE if footed else middle < 0


@pytest.mark.parametrize(("family", "footed"), FAMILIES)
def test_paragraph_is_measured_line_by_line(qapp, family, footed):
    lines = ["The old king waited by the gate", "until the last torch went dark,", "then left."]
    frame, box = _draw(lines, family, 24)
    text = " ".join(lines)
    assert len(strips(frame, box, text, rows=3)) == 2
    assert (serif_score(frame, box, text, rows=3) > SERIF_SCORE) == footed


def test_nothing_to_measure(qapp):
    flat = np.full((60, 200, 4), 90, np.uint8)
    assert serif_score(flat, Rect(10, 10, 100, 30), "Start") is None
    assert serif_score(flat, Rect(190, 50, 100, 30), "Start") is None  # khung lòi ra ngoài ảnh
    frame, box = _draw(["Start"], "DejaVu Sans", 24)
    assert serif_score(frame, box, "5") is None  # một ký tự: không đủ để biết kiểu phông
    assert serif_score(frame, box, "...") is None


def test_subtitle_over_a_busy_scene_is_not_judged(qapp):
    frame, box = _draw(["Watch out, they are coming"], "DejaVu Serif", 28)
    assert serif_score(frame, box, "Watch out, they are coming") is not None
    blobs = np.random.default_rng(1).integers(0, 200, (30, 90, 3), np.uint8)
    scene = np.kron(blobs, np.ones((10, 10, 1), np.uint8))
    letters = frame[..., :3].min(axis=2) > 150
    busy = np.where(letters[..., None], frame[..., :3], scene)
    assert serif_score(busy, box, "Watch out, they are coming") is None


@pytest.fixture
def no_model(monkeypatch):
    monkeypatch.setattr(serif, "MODEL", Path("khong-co.onnx"))
    serif._session.cache_clear()
    yield
    serif._session.cache_clear()


def test_missing_model_keeps_the_plain_font(qapp, no_model):
    frame, box = _draw(["Start Game"], "DejaVu Serif", 28)
    assert serif_score(frame, box, "Start Game") is None


def _families(items, base=None):
    lays = layout_replace_all(items, base or QFont(DEFAULT_FONT), 48)
    return [lay.font.family() for lay in lays]


def _menu(scores, y=100, src_px=20):
    words = ["Bắt đầu", "Tiếp tục", "Cài đặt", "Thoát", "Kho đồ"]
    return [
        OverlayItem(100, y + 60 * i, 260, 34, words[i], src_px=src_px, serif=s)
        for i, s in enumerate(scores)
    ]


@pytest.fixture
def footed(qapp):
    if serif_font() is None:
        pytest.skip("máy này không có phông có chân đủ chữ tiếng Việt")
    return serif_font()


def test_one_menu_has_one_font(footed):
    assert footed in SERIF_FONTS
    assert _families(_menu([5.0, 4.0, -1.0, 6.0, None])) == [footed] * 5
    assert _families(_menu([-5.0, -4.0, 3.0, -6.0, None])) == [DEFAULT_FONT] * 5
    assert _families(_menu([None, None])) == [DEFAULT_FONT] * 2
    assert _families(_menu([0.5, 0.8])) == [DEFAULT_FONT] * 2  # chưa đủ chắc: giữ phông thường


def test_serif_title_over_a_plain_menu(footed):
    title = OverlayItem(100, 20, 400, 60, "Cửa hàng", src_px=44, serif=5.0)
    assert _families([title, *_menu([-4.0, -5.0, -3.0])]) == [footed] + [DEFAULT_FONT] * 3


def test_paragraph_decides_alone(footed):
    menu = _menu([-4.0, -5.0, -3.0])
    story = OverlayItem(100, 400, 500, 90, "Một đoạn văn dài hơn một dòng trong game", serif=4.0)
    assert _families([*menu, story]) == [DEFAULT_FONT] * 3 + [footed]


def test_the_users_own_font_is_kept(footed):
    own = QFont("Liberation Sans")
    assert _families(_menu([5.0, 5.0]), own) == ["Liberation Sans"] * 2


def test_serif_translation_stays_inside_the_box(footed):
    for text, w in (("Nhận phần thưởng hằng ngày", 90), ("Bắt đầu", 60), ("Kho đồ", 30)):
        item = OverlayItem(100, 100, w, 30, text, src_px=20, serif=5.0)
        lay = layout_replace_all([item], QFont(DEFAULT_FONT), 48)[0]
        assert lay.font.family() == footed and _inside(item, lay)
