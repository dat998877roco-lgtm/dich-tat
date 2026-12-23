"""Phông, chữ viền, kiểu song ngữ không nền, phụ đề trên/dưới."""

from __future__ import annotations

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QRect, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter  # noqa: E402


@pytest.fixture
def need_fonts(qapp):
    from PySide6.QtGui import QFontDatabase

    if not QFontDatabase.families():
        pytest.skip("Qt không thấy phông nào trên máy này")


def test_vietnamese_fonts_and_make_font(qapp, need_fonts):
    from dichtat.render.text_style import (
        PREFERRED_FONTS,
        make_font,
        outline_color_for,
        vietnamese_fonts,
    )

    fonts = vietnamese_fonts()
    assert fonts, "máy test phải có ít nhất một phông tiếng Việt"
    assert len(fonts) == len(set(fonts)) and not any(f.startswith("@") for f in fonts)
    known = [f for f in fonts if f in PREFERRED_FONTS]
    assert fonts[: len(known)] == known  # phông quen đứng đầu
    f = make_font(fonts[0], 20, bold=True)
    assert f.pixelSize() == 20 and f.bold() and f.family()
    assert make_font("", 0).pixelSize() == 1
    assert outline_color_for(QColor(255, 255, 255)).red() == 0
    assert outline_color_for(QColor(10, 10, 10)).red() == 255


def _render(widget):
    img = QImage(widget.size(), QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    widget.render(img)
    return img


def test_draw_text_outline_paints_around_glyphs(qapp, need_fonts):
    from dichtat.render.text_style import draw_text, make_font

    def paint(outline_px):
        img = QImage(200, 60, QImage.Format.Format_ARGB32)
        img.fill(QColor(128, 128, 128))
        p = QPainter(img)
        p.setFont(make_font("", 28))
        draw_text(
            p, QRectF(0, 0, 200, 60), 0, "Lữ", QColor(255, 255, 255), QColor(0, 0, 0), outline_px
        )
        p.end()
        dark = sum(1 for x in range(200) for y in range(60) if img.pixelColor(x, y).red() < 60)
        return dark

    assert paint(0) == 0
    assert paint(2) > 50


def test_overlay_outline_style_has_no_box(qapp, need_fonts):
    from dichtat.render.overlay import DisplayMode, OverlayItem, OverlayWindow

    w = OverlayWindow(mode=DisplayMode.BILINGUAL)
    try:
        w.resize(400, 200)
        item = OverlayItem(10, 10, 300, 30, "Xin chào lữ khách", bg=(200, 0, 0))
        w.set_items([item])
        w.set_font("", bold=True)
        assert w.base_font.bold()
        boxed = _render(w)
        # nền đỏ của khung song ngữ nằm dưới dòng gốc
        assert boxed.pixelColor(295, 45).red() > 150
        w.text_style = "outline"
        outlined = _render(w)
        assert outlined.pixelColor(295, 45).alpha() == 0  # không còn nền
        assert any(
            outlined.pixelColor(x, y).alpha() > 0 for x in range(10, 300) for y in range(42, 70)
        )
        w.mode = DisplayMode.REPLACE  # che chữ gốc thì luôn có nền dù chọn kiểu viền
        assert _render(w).pixelColor(300, 12).red() > 150
    finally:
        w.close()
        w.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_subtitle_position_and_style(qapp):
    from dichtat.render.subtitle import SubtitleWindow, subtitle_rect

    area = QRect(0, 0, 1000, 800)
    assert subtitle_rect(area, 100, "top").y() == 64
    assert subtitle_rect(area, 100, "bottom").y() == 800 - 100 - 64
    w = SubtitleWindow()
    try:
        w.apply_style(
            30, False, family="", bold=False, text_style="box", bg_opacity_pct=80, position="top"
        )
        w.set_area(area)
        assert w.y() == 64 and w.font_px == 30 and w.bg_opacity == 0.8
        w.on_heard(1, "Run")
        w.on_translated(1, "Chạy đi")
        img = _render(w)
        assert img.pixelColor(5, 12).alpha() > 150  # nền bám đỉnh khi phụ đề ở trên
        assert img.pixelColor(5, w.height() - 3).alpha() == 0
        w.apply_style(30, False, text_style="outline", position="giua")
        assert w.position == "bottom"
        img = _render(w)
        assert img.pixelColor(5, w.height() - 5).alpha() == 0  # không nền
        w.apply_style(99, True, bg_opacity_pct=500)
        assert w.font_px == 60 and w.bg_opacity == 1.0
    finally:
        w.close()
        w.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_settings_dialog_display_fields(qapp):
    from dichtat.app.settings import Settings
    from dichtat.app.settings_dialog import SettingsDialog

    dlg = SettingsDialog(Settings(overlay_font="Phông Lạ", text_style="outline"))
    try:
        assert dlg.tabs.count() == 4
        assert dlg.font_box.currentData() == "Phông Lạ"  # phông không có trên máy: giữ nguyên
        assert dlg.style_box.currentData() == "outline"
        dlg.font_box.setCurrentIndex(0)
        dlg.bold_box.setChecked(True)
        assert dlg.preview.font().bold()
        dlg.sub_position.setCurrentIndex(dlg.sub_position.findData("top"))
        dlg.sub_opacity.setValue(30)
        dlg.bg_box.setCurrentIndex(dlg.bg_box.findData("solid"))
        s = dlg.collect()
        assert s.overlay_font == dlg.font_box.itemData(0) and s.overlay_bold
        assert s.overlay_bg == "solid"
        assert (s.subtitle_position, s.subtitle_opacity_pct, s.text_style) == ("top", 30, "outline")
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_controller_applies_display_settings(qapp):
    from dataclasses import replace

    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import SnipController
    from dichtat.storage.db import Database
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map

    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(translator="mock"),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda s: None,
        db_factory=lambda: Database(":memory:"),
    )
    try:
        c.reset_translators = lambda: None
        c.apply_settings(
            replace(
                c.settings,
                overlay_bold=True,
                text_style="outline",
                subtitle_position="top",
                subtitle_opacity_pct=20,
            )
        )
        assert c.overlay.base_font.bold() and c.overlay.text_style == "outline"
        assert c.subtitles.position == "top" and c.subtitles.bg_opacity == 0.2
        assert c.subtitles.text_style == "outline"
    finally:
        c.stop()
        c.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
