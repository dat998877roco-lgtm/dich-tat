"""Cụm từ khác màu trong chữ game giữ màu trong bản dịch: nhận màu, tìm chỗ, vẽ."""

import numpy as np
import pytest
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QImage, QPainter

from dichtat.core.models import OcrLine, Rect, TextBlock, Translation
from dichtat.core.word_links import matching_spans
from dichtat.render.text_style import draw_text, make_font
from dichtat.render.tint_text import draw_tinted, moved_tints
from dichtat.render.word_colors import coloured_words

BACK, WHITE, GOLD, BLUE = (20, 24, 40), (240, 240, 240), (255, 200, 60), (90, 190, 255)
LINE = "Bring the Ancient Lantern to the smith for 500 gold."


def _pixels(image: QImage) -> np.ndarray:
    raw = np.frombuffer(bytes(image.constBits()), np.uint8)
    return raw.reshape(image.height(), image.width(), 4)


def _picture(family, text, tints):
    """Câu một dòng vẽ từng từ, từ nằm trong `tints` có màu riêng. Trả về (ảnh BGRA, khung nét)."""
    font = make_font(family, 24)
    fm = QFontMetricsF(font)
    image = QImage(int(fm.horizontalAdvance(text)) + 60, 60, QImage.Format.Format_RGB32)
    image.fill(QColor(*BACK))
    p = QPainter(image)
    p.setFont(font)
    x, at = 20.0, 0
    for word in text.split(" "):
        color = next((c for a, b, c in tints if a <= at < b), WHITE)
        p.setPen(QColor(*color))
        p.drawText(int(x), 40, word)
        x += round(fm.horizontalAdvance(word + " "))
        at += len(word) + 1
    p.end()
    frame = _pixels(image).copy()
    ink = np.abs(frame[..., :3].astype(int) - np.array(BACK[::-1])).sum(axis=2) > 60
    ys, xs = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
    return frame, Rect(int(xs[0]), int(ys[0]), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)


def _span(phrase, text=LINE):
    return text.index(phrase), text.index(phrase) + len(phrase)


def _clean(rect, pad=3):
    return np.full((rect.h + 2 * pad, rect.w + 2 * pad, 3), BACK, np.uint8), (
        rect.x - pad,
        rect.y - pad,
    )


def test_finds_the_coloured_phrases(sans):
    want = [(*_span("Ancient Lantern"), GOLD), (*_span("500 gold"), BLUE)]
    frame, rect = _picture(sans, LINE, want)
    base, tints = coloured_words(frame, [rect], LINE, *_clean(rect))
    assert max(abs(a - b) for a, b in zip(base, WHITE, strict=True)) < 25
    assert [(t.start, t.end) for t in tints] == [w[:2] for w in want]
    for tint, (_, _, color) in zip(tints, want, strict=True):
        assert max(abs(a - b) for a, b in zip(tint.color, color, strict=True)) < 40


def test_one_colour_or_wrong_word_count_gives_nothing(sans):
    frame, rect = _picture(sans, LINE, [])
    assert coloured_words(frame, [rect], LINE, *_clean(rect)) is None
    frame, rect = _picture(sans, LINE, [(*_span("500 gold"), GOLD)])
    assert coloured_words(frame, [rect], "Start game", *_clean(rect)) is None
    # OCR đọc sót một từ dài: độ rộng không khớp nữa, thà để một màu.
    assert coloured_words(frame, [rect], "I am in the Ancient", *_clean(rect)) is None


def test_row_outside_the_frame_is_ignored(sans):
    frame, rect = _picture(sans, LINE, [(*_span("500 gold"), GOLD)])
    out = Rect(-5, rect.y, rect.w, rect.h)
    assert coloured_words(frame, [out], LINE, *_clean(rect)) is None


def test_numbers_and_names_are_found_without_a_model():
    vi = "Mang đèn cho thợ rèn Hagen để nhận 500 vàng."
    source = "Bring it to Hagen for 500 gold."
    spans = [_span("Hagen", source), _span("500", source)]
    assert [vi[a:b] for a, b in matching_spans(source, spans, vi, None)] == ["Hagen", "500"]
    assert matching_spans(source, [_span("gold", source)], vi, None) == [None]
    # Hai chỗ giống nhau: không biết chỗ nào, không tô bừa.
    assert matching_spans("Get 5 of 5", [(4, 5)], "Lấy 5 trên 5", None) == [None]


def test_translated_phrase_follows_the_links():
    source, vi = "Take the Old Key now", "Lấy Chìa Khóa Cũ ngay."
    pairs = {0: 0, 1: 3, 2: 3, 3: 2, 4: 4}  # từ dịch -> từ gốc

    def links(src, dst):
        table = np.full((len(dst), len(src)), 0.02)
        for a, b in pairs.items():
            table[a, b] = 0.92
        return table

    [span] = matching_spans(source, [_span("Old Key", source)], vi, links)
    assert vi[slice(*span)] == "Chìa Khóa Cũ"
    flat = matching_spans(
        source, [_span("Old Key", source)], vi, lambda s, d: np.full((len(d), len(s)), 0.2)
    )
    assert flat == [None]


def test_tints_move_with_the_shown_text():
    text = "Nhận chìa khóa cũ ở làng"
    tints = [(5, 17, GOLD), (20, 24, BLUE)]
    assert moved_tints(text, tints, text.replace("chìa khóa", "chìa\u00a0khóa")) == tuple(tints)
    assert moved_tints(text, tints, "Nhận chìa khóa cũ…") == ((5, 17, GOLD),)
    assert moved_tints(text, tints, "Lấy chìa khóa cũ") == ((4, 16, GOLD),)


@pytest.mark.parametrize("width", [600, 150])
def test_drawing_changes_colour_but_not_shape(sans, width):
    text = "Nhận Chìa Khóa Cũ ở làng Đá"
    flags = int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignHCenter) | int(
        Qt.AlignmentFlag.AlignVCenter
    )
    layers = []
    for tinted in (False, True):
        image = QImage(width, 140, QImage.Format.Format_ARGB32)
        image.fill(0)
        p = QPainter(image)
        p.setFont(make_font(sans, 24))
        box = QRectF(5, 5, width - 10, 130)
        if tinted:
            draw_tinted(p, box, flags, text, QColor(*WHITE), [(5, 17, GOLD)])
        else:
            draw_text(p, box, flags, text, QColor(*WHITE))
        p.end()
        layers.append(_pixels(image).astype(int))
    plain, tinted = layers
    assert np.abs(plain[..., 3] - tinted[..., 3]).max() <= 40  # hình chữ y như cũ
    solid = tinted[..., 3] > 200
    gold = solid & (tinted[..., 0] < 120)
    assert 0.25 < gold.sum() / solid.sum() < 0.75


def test_window_view_carries_the_tints(sans, qapp):
    from dichtat.app.window_mode import WindowScanner

    frame, rect = _picture(sans, LINE, [(*_span("500 gold"), GOLD)])
    scanner = WindowScanner(lambda _: None, lambda _: None, lambda: None)
    region = scanner._tracker._add(TextBlock((OcrLine(LINE, rect),), rect, LINE))
    vi = "Mang Đèn Cổ cho thợ rèn lấy 500 vàng."
    scanner._tracker.accept(Translation(region.region_id, region.version, vi))
    scanner._frame = frame
    scanner._origin = Rect(0, 0, frame.shape[1], frame.shape[0])
    [view] = scanner.snapshot()
    assert view.tints == ()  # chưa có model nháp, "500 gold" không có nguyên trong bản dịch

    def links(src, dst):
        where = {"500": "500", "vàng.": "gold."}
        return np.array([[0.9 if where.get(d) == s else 0.0 for s in src] for d in dst])

    scanner.links_provider = lambda lang: links  # bản nháp tắt, model đã nạp sẵn
    [view] = scanner.snapshot()
    assert [vi[a:b] for a, b, _ in view.tints] == ["500 vàng"]
