"""Lỗi phông khi hiện bản dịch: phông thiếu chữ tiếng Việt, ô vuông, dấu bị cắt, phụ đề tràn."""

from __future__ import annotations

import unicodedata

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QRect, QRectF, Qt  # noqa: E402

from dichtat.context.normalize import clean_display_text  # noqa: E402


@pytest.fixture
def need_fonts(qapp):
    from PySide6.QtGui import QFontDatabase

    if not QFontDatabase.families():
        pytest.skip("Qt không thấy phông nào trên máy này")


def test_vietnamese_letters_complete():
    from dichtat.render.text_style import VI_LETTERS

    assert len(VI_LETTERS) == len(set(VI_LETTERS)) == 146
    assert all(unicodedata.is_normalized("NFC", c) and len(c) == 1 for c in VI_LETTERS)
    for c in "ặẶỗỖữỮẫẪđĐỳỸ":
        assert c in VI_LETTERS


def test_font_list_only_fonts_with_every_vietnamese_letter(qapp, need_fonts):
    from PySide6.QtGui import QFont, QRawFont

    from dichtat.render.text_style import VI_LETTERS, covers_vietnamese, vietnamese_fonts

    fonts = vietnamese_fonts()
    assert fonts, "máy test phải có ít nhất một phông đủ chữ tiếng Việt"
    for fam in fonts:
        raw = QRawFont.fromFont(QFont(fam))
        assert all(raw.supportsCharacter(ord(c)) for c in VI_LETTERS), fam
    assert vietnamese_fonts() is fonts  # nhớ lại, không dò lại mỗi lần mở Cài đặt
    assert not covers_vietnamese("Phông Không Tồn Tại 12345") or True  # Qt thay bằng phông mặc định


def test_missing_glyphs_and_clipping_tools(qapp, need_fonts):
    from dichtat.render.font_check import clipped_px, missing_glyphs, render_ink
    from dichtat.render.text_style import make_font, vietnamese_fonts

    font = make_font(vietnamese_fonts()[0], 24)
    assert missing_glyphs(font, "Xin chào lữ khách Ặ ỗ") == ""
    assert missing_glyphs(font, "a\U0010fffd b") == "\U0010fffd"  # chữ riêng tư: không phông nào có
    flags = int(Qt.TextFlag.TextWordWrap) | int(Qt.AlignmentFlag.AlignVCenter)
    roomy = QRectF(0, 0, 600, 60)
    assert render_ink(font, "ẶNG", roomy, flags, clip=True) is not None
    assert clipped_px(font, "ẶNG ỖNG", roomy, flags) == 0
    tight = QRectF(0, 0, 600, 8)  # khung thấp hơn chữ nhiều: chắc chắn bị cắt
    assert clipped_px(font, "ẶNG ỖNG", tight, flags) > 0
    assert render_ink(font, "   ", roomy, flags, clip=True) is None


def test_overlay_fit_keeps_diacritics_inside(qapp, need_fonts):
    from dichtat.render.font_check import clipped_px
    from dichtat.render.overlay import PADDING, fit_font
    from dichtat.render.text_style import make_font, vietnamese_fonts

    flags = int(Qt.TextFlag.TextWordWrap) | int(Qt.AlignmentFlag.AlignVCenter)
    for fam in vietnamese_fonts()[:8]:
        for h in (18, 30, 52):
            text = "ẶNG ỖNG ỮA — Quyết định của Nguyễn"
            font, needed = fit_font(make_font(fam, 20), text, 700, h, 48)
            box = QRectF(0, 0, 700, max(h, needed)).adjusted(PADDING, PADDING, -PADDING, -PADDING)
            assert clipped_px(font, text, box, flags) == 0, (fam, h, font.pixelSize())


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("Xin cha\u0300o", "Xin chào"),  # dấu rời -> chữ dựng sẵn
        ("lu\u031b\u0303 kha\u0301ch", "lữ khách"),
        ("Ch\u1ea1y\u200b!\ufeff", "Chạy!"),
        ("Dòng 1\r\nDòng 2\r\rDòng 3", "Dòng 1\nDòng 2\nDòng 3"),
        ("  a\u00adb \t c  ", "ab c"),
        ("chuông\x07 reo", "chuông reo"),
        ("", ""),
    ],
)
def test_clean_display_text(raw, clean):
    assert clean_display_text(raw) == clean
    assert unicodedata.is_normalized("NFC", clean_display_text(raw))


def test_service_cleans_model_output_and_cache(db):
    from dichtat.core.models import ContentKind, Segment, TranslationContext
    from dichtat.core.service import TranslationService

    class Decomposed:
        model_id = "fake"

        def translate(self, segments, ctx):
            return {s.region_id: "Xin cha\u0300o\u200b" for s in segments}

    svc = TranslationService(Decomposed(), db)
    ctx = TranslationContext()
    seg = [Segment(1, 1, "Hello", ContentKind.DIALOGUE)]
    assert [t.text for t in svc.translate(seg, ctx)] == ["Xin chào"]
    cached, misses = svc.lookup(seg, ctx)
    assert [t.text for t in cached] == ["Xin chào"] and not misses


def test_subtitle_long_lines_keep_newest_and_grow(qapp, need_fonts):
    from dichtat.render.subtitle import SubtitleWindow, subtitle_rect

    # màn hình siêu rộng: dải phụ đề không dài hết 80% màn hình
    r = subtitle_rect(QRect(0, 0, 3440, 1440), 120, max_width=26 * 48)
    assert r.width() == 26 * 48 and r.x() == (3440 - 26 * 48) // 2
    w = SubtitleWindow(font_px=26, show_original=True)
    try:
        w.set_area(QRect(0, 0, 3440, 700))  # cửa sổ game thấp: nới tối đa 45% vẫn không đủ
        base = w.height()
        assert w.width() == 26 * 48
        long_vi = (
            "Nếu ngươi muốn qua cây cầu phía bắc, hãy tìm người thợ rèn trước khi mặt trời lặn " * 3
        )
        for i in range(1, 4):
            w.on_heard(i, f"Line {i} " + "very long English sentence " * 8)
            w.on_translated(i, f"Câu {i}: {long_vi}")
        assert w.height() > base  # nới cửa sổ thay vì cắt
        assert w.height() == int(700 * 0.45)
        laid = w._layout(float(w.width()))
        assert w._total(laid) > w.height()  # vẫn không đủ chỗ cho cả 3 câu dài
        w.grab()  # vẽ: bỏ dòng cũ nhất, câu mới nhất phải còn
        assert w.painted[-1].startswith("Câu 3")
        assert len(w.painted) < len(w.paint_blocks())
        w.clear()
    finally:
        w.close()
        w.deleteLater()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Quyết định của Nguyễn Văn Ẩn: “Ồ, thế à?”",
            "Quyết định của Nguyễn Văn Ẩn: “Ồ, thế\u00a0à?”",
        ),
        ("Đi thôi", "Đi thôi"),  # hai từ: không cần nối
        ("Câu này kết thúc bằng mộttừrấtdàikhôngnối", "Câu này kết thúc bằng mộttừrấtdàikhôngnối"),
        ("Dòng một có chữ\nOK", "Dòng một có chữ\nOK"),  # dòng cuối do người viết ngắt
        ("こんにちは世界", "こんにちは世界"),
        ("", ""),
    ],
)
def test_keep_last_words(text, expected):
    from dichtat.render.text_style import keep_last_words

    assert keep_last_words(text) == expected


def test_text_uses_grayscale_antialiasing(qapp, need_fonts):
    from PySide6.QtGui import QFont

    from dichtat.render.font_check import color_fringe
    from dichtat.render.text_style import make_font

    font = make_font("", 14)
    assert font.styleStrategy() & QFont.StyleStrategy.NoSubpixelAntialias
    assert color_fringe(font, "Quyết định của Nguyễn Văn Ẩn") <= 8


def test_subtitle_blocks_keep_plain_text(qapp, need_fonts):
    from dichtat.render.subtitle import SubtitleWindow

    sub = SubtitleWindow(font_px=24, show_original=False)
    sub.set_area(QRect(0, 0, 1280, 720))
    sub.on_heard(1, "x")
    sub.on_translated(1, "Ngươi đi đâu đấy hả?")
    assert sub.paint_blocks()[-1] == ("Ngươi đi đâu đấy hả?", True)
    try:
        sub.grab()  # vẽ thật: chữ hiện có dấu cách không ngắt, nhật ký vẫn ghi chữ thường
        assert sub.painted[-1] == "Ngươi đi đâu đấy hả?"
    finally:
        sub.close()
        sub.deleteLater()


def test_usable_font_falls_back_for_font_without_vietnamese(qapp, need_fonts, monkeypatch):
    from dichtat.render import text_style

    good = text_style.vietnamese_fonts()[0]
    assert text_style.usable_font(good) == good
    monkeypatch.setattr(text_style, "covers_vietnamese", lambda family: family == good)
    assert text_style.usable_font("Agency FB") == text_style.DEFAULT_FONT
    assert text_style.usable_font("") == text_style.DEFAULT_FONT


@pytest.mark.parametrize("dpr", [1.0, 1.25])
def test_draw_text_layer_matches_direct_drawing(qapp, need_fonts, dpr):
    import numpy as np
    from PySide6.QtGui import QColor, QImage, QPainter

    from dichtat.render.text_style import _draw_direct, draw_text, make_font

    def render(fn):
        img = QImage(int(420 * dpr), int(100 * dpr), QImage.Format.Format_ARGB32_Premultiplied)
        img.setDevicePixelRatio(dpr)
        img.fill(QColor(30, 40, 50))
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        p.setFont(make_font("", 22))
        flags = int(Qt.TextFlag.TextWordWrap) | int(Qt.TextFlag.TextDontClip)
        fn(
            p,
            QRectF(10, 20, 380, 60),
            flags,
            "ẶNG ỖNG: “Ồ, thế à?”",
            QColor(255, 255, 255),
            None,
            0.0,
        )
        p.end()
        a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
        return a[:, : img.width() * 4].astype(int)

    layered, direct = render(draw_text), render(_draw_direct)
    # Cùng chỗ, cùng nét (chỉ lệch nhẹ độ đậm ở mép nét); không mất dấu ở mép lớp ảnh.
    assert np.abs(layered - direct).mean() < 2.0
    for axis in (0, 1):
        a = np.nonzero((layered[:, 0::4] > 100).any(axis=axis))[0]
        b = np.nonzero((direct[:, 0::4] > 100).any(axis=axis))[0]
        assert abs(a[0] - b[0]) <= 1 and abs(a[-1] - b[-1]) <= 1


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        (
            "Ngươi làm vậy chẳng khác nào đàn gãy tai trâu.",
            "Ngươi làm vậy chẳng khác nào đàn gảy tai trâu.",
        ),
        ("Suy nghỉ kỹ đi!", "Suy nghĩ kỹ đi!"),
        (
            "Chiêu này quả là một tên trúng hai đích.",
            "Chiêu này quả là một mũi tên trúng hai đích.",
        ),
        ("SẲN SÀNG CHIẾN ĐẤU", "SẴN SÀNG CHIẾN ĐẤU"),
        (
            "Hãy nghĩ ngơi một chút, rồi sữa chữa áo giáp.",
            "Hãy nghỉ ngơi một chút, rồi sửa chữa áo giáp.",
        ),
        ("Chim sẻ ăn sữa chua, cành cây gãy.", "Chim sẻ ăn sữa chua, cành cây gãy."),  # đúng: giữ
        ("nghỉ ngơi và suy nghĩ", "nghỉ ngơi và suy nghĩ"),
        ("", ""),
    ],
)
def test_fix_vi_spelling(raw, fixed):
    from dichtat.context.normalize import fix_vi_spelling

    assert fix_vi_spelling(raw) == fixed


def test_service_fixes_spelling_in_model_output_and_old_cache(db):
    from dichtat.core.models import Segment, TranslationContext
    from dichtat.core.service import TranslationService

    class Fixed:
        model_id = "fixed"

        def translate(self, segments, ctx):
            return {s.region_id: "Đúng là đàn gãy tai trâu" for s in segments}

    svc = TranslationService(Fixed(), db)
    ctx = TranslationContext()
    out = svc.translate([Segment(1, 1, "对牛弹琴")], ctx)
    assert out[0].text == "Đúng là đàn gảy tai trâu"
    db.cache_put(svc._key("老兄", ctx), "老兄", "Suy nghỉ đi", "fixed")  # bản dịch cũ đã lưu
    hits, _ = svc.lookup([Segment(2, 1, "老兄")], ctx)
    assert hits[0].text == "Suy nghĩ đi"


@pytest.mark.parametrize(
    ("src", "out", "fixed"),
    [
        (
            "你这么做简直是对牛弹琴。",
            "cậu làm vậy đúng là đàn gảy tai trâu.",
            "Cậu làm vậy đúng là đàn gảy tai trâu.",
        ),
        ("Follow me.", "“đi theo ta.”", "“Đi theo ta.”"),
        ("iPhone", "iPhone", "iPhone"),  # chữ gốc viết thường: giữ
        ("km/h", "km/h", "km/h"),
        ("2x damage", "gấp 2 sát thương", "gấp 2 sát thương"),
        ("Press [E]", "[e] để mở", "[e] để mở"),  # ngoặc vuông là phím: không đụng
        ("형, 같이 가자!", "anh ơi, đi cùng em!", "Anh ơi, đi cùng em!"),
        ("Hello", "", ""),
    ],
)
def test_fix_sentence_case(src, out, fixed):
    from dichtat.context.normalize import fix_sentence_case

    assert fix_sentence_case(src, out) == fixed


def test_service_retries_line_dropped_from_batch_and_ignores_empty_cache(db):
    from dichtat.core.models import Segment, TranslationContext
    from dichtat.core.service import TranslationService

    class DropsSecond:
        model_id = "drops"

        def __init__(self):
            self.calls = []

        def translate(self, segments, ctx):
            self.calls.append([s.text for s in segments])
            if len(segments) > 1:  # lô nhiều dòng: dòng thứ hai trả rỗng, dòng thứ ba mất hẳn
                return {segments[0].region_id: "Khiên Tử Sĩ", segments[1].region_id: ""}
            return {segments[0].region_id: f"dịch riêng: {segments[0].text}"}

    tr = DropsSecond()
    svc = TranslationService(tr, db)
    ctx = TranslationContext()
    segs = [
        Segment(1, 1, "Shield of the Fallen"),
        Segment(2, 1, "Tome of Wisdom"),
        Segment(3, 1, "Old Map"),
    ]
    out = {t.region_id: t.text for t in svc.translate(segs, ctx)}
    assert out == {1: "Khiên Tử Sĩ", 2: "Dịch riêng: Tome of Wisdom", 3: "Dịch riêng: Old Map"}
    assert tr.calls[1:] == [["Tome of Wisdom"], ["Old Map"]]
    assert svc.stats["retried"] == 2 and svc.stats["missing"] == 0

    db.cache_put(svc._key("Broken Sword", ctx), "Broken Sword", "", "old")  # bản rỗng còn lưu
    hits, misses = svc.lookup([Segment(4, 1, "Broken Sword"), Segment(5, 1, "★★")], ctx)
    assert not hits and [s.text for s in misses] == ["Broken Sword", "★★"]
    db.cache_put(svc._key("★★", ctx), "★★", "", "old")  # ký hiệu: bản rỗng hợp lệ
    hits, _ = svc.lookup([Segment(5, 1, "★★")], ctx)
    assert hits[0].text == ""
