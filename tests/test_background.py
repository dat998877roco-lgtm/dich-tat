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


def test_bubble_patch_fills_only_inside_round_bubble():
    """Nền bản dịch trong bong bóng tròn: lòng bong bóng và nét chữ tô màu trơn, góc khung vẽ (72%
    bong bóng) lòi ra ngoài thì giữ viền đen và tranh, không thành hình chữ nhật trắng (laptop
    25/12, truyện Hàn: '이게 뭐야?!!')."""
    import cv2

    from dichtat.core.comic import ComicBox, drawing_room
    from dichtat.render.style import bubble_patch, flat_fill

    frame = np.zeros((300, 400, 4), np.uint8)
    frame[..., :3] = (40, 90, 160)  # tranh (BGR)
    bubble = Rect(60, 40, 280, 200)
    center, axes = (200, 140), (140, 100)
    cv2.ellipse(frame, center, axes, 0, 0, 360, (250, 250, 252, 255), -1)
    cv2.ellipse(frame, center, axes, 0, 0, 360, (0, 0, 0, 255), 3)
    cv2.putText(frame, "HEY!", (130, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (10, 10, 10, 255), 6)
    text = Rect(130, 115, 150, 50)
    rect = drawing_room(ComicBox(text, 1.0, True, bubble))
    pad = 3
    fill = flat_fill(frame, rect, pad)
    assert fill == (252, 250, 250)
    patch = bubble_patch(frame, rect, fill, pad)
    x0, y0 = rect.x - pad, rect.y - pad
    assert patch.shape == (rect.h + 2 * pad, rect.w + 2 * pad, 3)

    def at(x, y):
        return tuple(int(v) for v in patch[y - y0, x - x0])

    # Nét chữ gốc bị che hết.
    assert at(150, 150) == fill and all(
        at(x, y) == fill for x in range(text.x, text.right) for y in range(text.y, text.bottom)
    )
    # Góc trên trái của khung vẽ nằm ngoài elip: tranh và viền giữ nguyên.
    assert at(x0, y0) == (160, 90, 40)
    outside = [
        (x, y)
        for x in range(x0, x0 + 25)
        for y in range(y0, y0 + 25)
        if ((x - 200) / 143) ** 2 + ((y - 140) / 103) ** 2 > 1
    ]
    assert outside and all(at(x, y) == (160, 90, 40) for x, y in outside)
    ring = [
        (x, y)
        for x in range(x0, x0 + 40)
        for y in range(y0, y0 + 40)
        if tuple(int(v) for v in frame[y, x, :3]) == (0, 0, 0)
    ]
    assert ring and all(at(x, y) == (0, 0, 0) for x, y in ring)
    assert bubble_patch(frame, Rect(900, 900, 10, 10), fill) is None
    # Chỗ đặt chữ: nằm trọn trong lòng bong bóng (bốn góc trong elip), vẫn rộng hơn chữ gốc.
    from dichtat.render.style import bubble_room

    room = bubble_room(frame, rect, fill, pad)
    assert room is not None and room.w > text.w and room.area >= 0.4 * rect.area
    inside = frame[room.y : room.bottom, room.x : room.right, :3]
    assert not (inside == (40, 90, 160)).all(axis=2).any()  # không chạm tranh ngoài bong bóng
    assert not (inside == (0, 0, 0)).all(axis=2).any()  # không chạm viền
    assert room.x <= 200 <= room.right and room.y <= 140 <= room.bottom
    # Không phải bong bóng (tâm khung không có màu nền đó): None.
    assert bubble_room(frame, Rect(0, 0, 40, 30), fill) is None


def test_bubble_patch_erases_text_crossing_a_lighter_patch_of_a_see_through_bubble():
    """Laptop 25/12, truyện Hàn: bong bóng trong mờ nằm trên cửa sổ sáng. Lòng bong bóng
    (202,235,186), mảng sáng trong lòng (233,251,211) lệch 31 > FLAT_TOL. Nét chữ đè lên chỗ giáp
    hai màu dính vào mảng sáng, mảng sáng chạm mép vùng nhìn nên nét không được tô: lòi chữ gốc.
    Nét phải bị xoá hết, phần nằm trên mảng sáng vá theo màu mảng sáng; bong bóng trắng như cũ."""
    import cv2

    from dichtat.render.style import bubble_patch, bubble_room, flat_fill

    fill_bgr, bright_bgr = (186, 235, 202), (211, 251, 233)
    frame = np.zeros((300, 400, 4), np.uint8)
    frame[..., :3] = (40, 90, 160)
    cv2.ellipse(frame, (200, 140), (140, 100), 0, 0, 360, (*fill_bgr, 255), -1)
    frame[135:185, 230:400, :3] = bright_bgr  # cửa sổ sáng sau bong bóng, chạy ra ngoài
    cv2.putText(frame, "HEY!", (130, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (10, 10, 10, 255), 4)
    text = Rect(130, 115, 150, 50)
    rect = Rect(128, 112, 160, 56)
    pad = 3
    fill = flat_fill(frame, rect, pad)
    assert fill == (202, 235, 186)
    patch = bubble_patch(frame, rect, fill, pad)
    x0, y0 = rect.x - pad, rect.y - pad
    area = patch[text.y - y0 : text.bottom - y0, text.x - x0 : text.right - x0].astype(int)
    near = np.minimum(np.abs(area - fill).max(axis=2), np.abs(area - bright_bgr[::-1]).max(axis=2))
    assert near.max() <= 40  # không còn điểm mực nào: chỉ còn màu lòng, màu mảng sáng
    left = patch[150 - y0, 140 - x0 : 210 - x0]
    assert (left == fill).all()  # nét nằm gọn trong lòng bong bóng: tô đúng màu lòng như cũ
    assert bubble_room(frame, rect, fill, pad) is not None


def test_bubble_room_off_centre_when_box_runs_past_the_bubble():
    """Laptop 25/12, '당근아!' khung 4: khung vẽ dài quá đáy bong bóng, hình đối xứng quanh tâm
    khung quá nhỏ nên chữ dịch dùng cả khung và đè lên tranh. Lấy hình lớn nhất trong lòng bong
    bóng liền với tâm khung, không lấy phần giấy trắng ngoài viền."""
    import cv2

    from dichtat.render.style import bubble_room

    frame = np.zeros((360, 400, 4), np.uint8)
    frame[..., :3] = 250  # giấy trắng cùng màu lòng bong bóng
    frame[230:, :, :3] = (40, 90, 160)  # tranh phía dưới
    center, axes = (200, 120), (150, 95)
    cv2.ellipse(frame, center, axes, 0, 0, 360, (250, 250, 250, 255), -1)
    cv2.ellipse(frame, center, axes, 0, 0, 360, (0, 0, 0, 255), 3)
    rect = Rect(95, 60, 210, 250)  # tâm khung (200, 185) còn trong bong bóng, đáy khung trên tranh
    fill = (250, 250, 250)
    room = bubble_room(frame, rect, fill, 3)
    assert room is not None and room.area >= 0.35 * (rect.w + 6) * (rect.h + 6)
    inside = frame[room.y : room.bottom, room.x : room.right, :3]
    assert (inside == 250).all()  # toàn lòng bong bóng: không viền, không tranh
    assert ((room.x - 200) / 150) ** 2 + ((room.y - 120) / 95) ** 2 < 1  # trong elip, không ra giấy
    assert ((room.right - 1 - 200) / 150) ** 2 + ((room.bottom - 1 - 120) / 95) ** 2 < 1
