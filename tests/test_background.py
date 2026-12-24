"""Nền "hoà theo ảnh gốc": dựng lại nền dưới chữ và vẽ lên lớp phủ."""

from __future__ import annotations

import numpy as np
import pytest

from dichtat.core.models import Rect
from dichtat.render.style import _median_filter, background_patch, mean_rgb


def gradient_frame(h=200, w=400):
    f = np.zeros((h, w, 4), np.uint8)
    f[..., 0] = np.linspace(0, 255, w)[None, :].astype(np.uint8)  # B theo chiều ngang
    f[..., 1] = np.linspace(50, 200, h)[:, None].astype(np.uint8)  # G theo chiều dọc
    f[..., 2] = 80
    return f


def test_patch_rebuilds_gradient_under_text():
    truth = gradient_frame()
    frame = truth.copy()
    frame[80:110, 100:300, :3] = 255  # chữ trắng
    p = background_patch(frame, Rect(100, 80, 200, 30), ring=3, inflate=2)
    assert p.shape == (34, 204, 3) and p.dtype == np.uint8
    expected = truth[78:112, 98:302, 2::-1].astype(int)  # BGR -> RGB
    assert np.abs(p.astype(int) - expected).max() <= 3


def test_patch_ignores_glyphs_poking_out_of_box():
    frame = np.full((100, 300, 3), 200, np.uint8)
    frame[40:60, 50:250] = 20  # chữ
    frame[37:40, 120:124] = 20  # nét chữ thò lên trên khung OCR
    frame[60:63, 200:203] = 20  # và thò xuống dưới
    p = background_patch(frame, Rect(50, 40, 200, 20))
    assert p.min() >= 190  # không có vệt tối


def test_patch_at_edges_and_empty():
    frame = gradient_frame(60, 80)
    assert background_patch(frame, Rect(0, 0, 30, 10)).shape == (13, 33, 3)
    assert background_patch(frame, Rect(70, 50, 30, 30)).shape == (13, 13, 3)
    assert background_patch(frame, Rect(500, 500, 5, 5)) is None
    whole = background_patch(frame, Rect(0, 0, 80, 60))  # không còn viền nào
    assert whole is None
    side = background_patch(frame, Rect(-5, 10, 100, 20))  # chỉ còn viền trên/dưới
    assert side is not None and side.shape[1] == 80
    assert mean_rgb(np.full((2, 2, 3), (10, 20, 30), np.uint8)) == (10, 20, 30)


def test_median_filter_shapes():
    v = np.zeros((20, 3))
    v[5:7] = 255
    assert _median_filter(v).max() == 0
    assert _median_filter(np.ones((2, 3))).shape == (2, 3)
    assert _median_filter(np.arange(12.0).reshape(4, 3)).shape == (4, 3)


def test_ocr_result_and_items_carry_patches(qapp):
    from dichtat.app.ocr_worker import lines_to_result
    from dichtat.app.overlay_items import build_overlay_items
    from dichtat.core.models import OcrLine
    from tests.test_snip_app import screen_map

    img = np.full((60, 300, 4), 230, np.uint8)
    img[20:40, 10:200, :3] = 30
    res = lines_to_result([OcrLine("Hello there", Rect(10, 20, 190, 20), 0.9)], "en", 1.0, img)
    assert len(res.block_patches) == 1 and res.block_patches[0].shape[2] == 3
    m = screen_map(qapp)
    items = build_overlay_items(res, ["Xin chào"], Rect(m.physical.x, m.physical.y, 300, 60), m)
    assert items[0].bg_image is res.block_patches[0]
    merged = build_overlay_items(res, ["a", "b"], Rect(m.physical.x, m.physical.y, 300, 60), m)
    assert merged[0].bg_image is None  # khung gộp dùng màu trơn
    no_img = lines_to_result([OcrLine("Hi", Rect(0, 0, 10, 10), 0.9)], "en", 1.0)
    assert no_img.block_patches == ()
    assert build_overlay_items(no_img, ["Chào"], Rect(0, 0, 10, 10), m)[0].bg_image is None


def test_overlay_draws_blend_background(qapp):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QImage

    from dichtat.render.overlay import DisplayMode, OverlayItem, OverlayWindow

    patch = np.zeros((20, 100, 3), np.uint8)
    patch[..., 0] = np.linspace(0, 250, 100).astype(np.uint8)[None, :]
    item = OverlayItem(0, 0, 100, 20, "x", bg=(0, 200, 0), fg=(255, 255, 255), bg_image=patch)
    assert item == OverlayItem(0, 0, 100, 20, "x", bg=(0, 200, 0), fg=(255, 255, 255))
    w = OverlayWindow(mode=DisplayMode.REPLACE, opacity=1.0)
    try:
        w.resize(120, 60)
        w.set_items([item])

        def render():
            img = QImage(w.size(), QImage.Format.Format_ARGB32)
            img.fill(Qt.GlobalColor.transparent)
            w.render(img)
            return img

        img = render()
        assert img.pixelColor(95, 2).red() > 200 and img.pixelColor(95, 2).green() < 30
        w.bg_mode = "solid"
        assert render().pixelColor(95, 2).green() == 200
        w.bg_mode = "blend"
        w.mode = DisplayMode.BILINGUAL  # song ngữ: không dùng ảnh nền
        assert render().pixelColor(95, 2).red() < 30
    finally:
        w.close()
        w.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_flat_fill_for_speech_bubble_but_not_text_on_art():
    """Truyện tranh: lòng bong bóng nền trơn thì dùng một màu, không dựng nền từ dải viền (góc
    khung chạm viền đen và tranh bên ngoài: vệt nhiều màu, laptop 24/12)."""
    from dichtat.render.style import flat_fill

    frame = np.zeros((120, 200, 4), np.uint8)
    frame[..., :3] = (40, 90, 160)  # tranh (BGR)
    frame[20:100, 30:170, :3] = (250, 250, 252)  # lòng bong bóng gần trắng
    for x in range(50, 150, 12):  # nét chữ đen phủ khoảng 30% khung chữ
        frame[45:75, x : x + 4, :3] = 10
    frame[45:50, 50:150, :3] = 10
    assert flat_fill(frame, Rect(45, 40, 110, 40), inflate=3) == (252, 250, 250)
    rng = np.random.default_rng(1)
    art = rng.integers(0, 256, (120, 200, 4), dtype=np.uint8)
    assert flat_fill(art, Rect(45, 40, 110, 40)) is None
    assert flat_fill(frame, Rect(500, 500, 10, 10)) is None
