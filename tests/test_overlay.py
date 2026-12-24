import pytest

from dichtat.core.models import Rect
from dichtat.render.coords import ScreenInfo, physical_to_logical, screen_for

pyside = pytest.importorskip("PySide6")


def test_physical_to_logical_two_screens():
    s1 = ScreenInfo(0, 0, 1920, 1080, 1.0)
    s2 = ScreenInfo(1920, 0, 1280, 720, 1.5)  # vật lý 1920x1080, scale 150%
    assert screen_for(Rect(2000, 100, 10, 10), [s1, s2]) is s2
    lr = physical_to_logical(Rect(2220, 150, 300, 60), [s1, s2])
    assert (lr.x, lr.y, lr.w, lr.h) == (2120.0, 100.0, 200.0, 40.0)
    lr1 = physical_to_logical(Rect(100, 100, 50, 20), [s1, s2])
    assert (lr1.x, lr1.w) == (100.0, 50.0)


def test_fit_font_shrinks_long_text(qapp):
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import MIN_FONT_PX, fit_font

    base = QFont("DejaVu Sans")
    short_font, short_h = fit_font(base, "Xin chào", 200, 30)
    long_text = "Hãy tìm thanh kiếm bị mất trong hang động phía bắc ngôi làng " * 2
    long_font, long_h = fit_font(base, long_text, 200, 30)
    assert long_font.pixelSize() < short_font.pixelSize()
    assert short_h <= 30
    assert long_font.pixelSize() >= MIN_FONT_PX
    # Cỡ tối thiểu 12 px: không co nhỏ hơn, khung cần cao hơn (nới khung thay vì chữ tí hon)
    min_font, min_h = fit_font(base, long_text, 200, 30, 48, 12)
    assert min_font.pixelSize() == 12 and min_h > long_h
    assert fit_font(base, long_text, 200, 30, 10, 12)[0].pixelSize() == 10  # tối đa thắng


def test_fit_font_picks_largest_whole_size(qapp):
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QFont, QFontMetricsF

    from dichtat.render.overlay import PADDING, fit_font
    from dichtat.render.text_style import tune_font

    def needed(px, text, w):
        f = QFont("DejaVu Sans")
        f.setPixelSize(px)
        tune_font(f)
        flags = int(Qt.TextFlag.TextWordWrap)
        r = QFontMetricsF(f).boundingRect(QRectF(0, 0, w - 2 * PADDING, 1e6), flags, text)
        return r.height() + 2 * PADDING

    base = QFont("DejaVu Sans")
    for text, w, h in (("Kỹ năng đặc biệt", 160, 22), ("Nhật ký nhiệm vụ", 64, 40), ("Ặ", 50, 30)):
        font, got = fit_font(base, text, w, h, 48, 12)
        px = font.pixelSize()
        assert got == pytest.approx(needed(px, text, w)) and got <= h
        if px < int(h * 0.8):
            assert needed(px + 1, text, w) > h  # cỡ lớn hơn 1 px đã tràn: đúng cỡ lớn nhất


def test_widen_short_label_instead_of_growing_down(qapp):
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, fit_font, widen_for_overflow

    base = QFont("DejaVu Sans")
    label = OverlayItem(100, 200, 60, 20, "Nhật ký nhiệm vụ")  # "Quest Log" trong menu
    below = OverlayItem(100, 222, 60, 20, "Túi đồ")
    assert fit_font(base, label.text, 60, 20, 48, 12)[1] > 20  # khung gốc: phải nới xuống
    wide = widen_for_overflow(label, label.text, base, 48, 12, [label, below], 1920)
    assert wide is not None
    font, x, width, needed = wide
    assert x == 100 and needed <= 20.5 and 60 < width <= 60 * 2.5 and font.pixelSize() >= 12
    # căn giữa: nới đều hai bên, giữ tâm khung gốc
    font, x, width, needed = widen_for_overflow(
        label, label.text, base, 48, 12, [label, below], 1920, center=True
    )
    assert x < 100 and abs((x + width / 2) - 130) < 0.01 and needed <= 20.5
    # khung khác cùng hàng bên phải chặn lại: không nới đè lên nó
    right = OverlayItem(170, 200, 60, 20, "Bản đồ")
    assert widen_for_overflow(label, label.text, base, 48, 12, [label, right], 1920) is None
    # sát mép phải lớp phủ: không có chỗ
    edge = OverlayItem(1860, 200, 60, 20, label.text)
    assert widen_for_overflow(edge, edge.text, base, 48, 12, [edge], 1920) is None
    # câu quá dài so với chỗ nới được: giữ cách cũ (nới xuống)
    long_text = "Hãy tìm thanh kiếm bị mất trong hang động phía bắc ngôi làng cổ"
    assert widen_for_overflow(label, long_text, base, 48, 12, [label], 1920) is None


def test_layout_replace_matches_original_size_and_centers(qapp):
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, fit_font, layout_replace

    base = QFont("DejaVu Sans")
    # Nút một dòng cao 34 px: chữ to gần bằng chữ gốc, căn giữa, khung nới đều trên dưới
    button = OverlayItem(300, 300, 330, 34, "Tên của lá bài này là gì?")
    old = fit_font(base, button.text, 330, 34, 48, 12)[0].pixelSize()
    font, box, center = layout_replace(button, button.text, base, 48, 12, [], 1920, 1080)
    assert center and font.pixelSize() > old and font.pixelSize() >= 0.7 * 30
    assert box.height() <= 34 + 0.3 * 34 + 0.5
    assert abs(box.center().y() - (300 + 17)) < 0.5 and box.x() == 300
    # Đoạn nhiều dòng (khung thoại): căn trái
    para = OverlayItem(100, 600, 500, 90, "Hãy tìm thanh kiếm bị mất trong hang động phía bắc " * 2)
    _, pbox, pcenter = layout_replace(para, para.text, base, 48, 12, [], 1920, 1080)
    assert not pcenter and pbox.x() == 100
    # Menu xếp sát (cách 2 px): không nới chiều cao lấn sang mục trên/dưới
    menu = [OverlayItem(20, 20 + 24 * i, 64, 22, t) for i, t in enumerate(("A", "Túi đồ", "B"))]
    _, mbox, _ = layout_replace(menu[1], menu[1].text, base, 48, 12, menu, 1920, 1080)
    assert mbox.top() >= menu[0].y + menu[0].h and mbox.bottom() <= menu[2].y
    # Sát đáy màn hình: không vẽ ra ngoài
    low = OverlayItem(300, 1060, 200, 20, "Tiếp")
    _, lbox, _ = layout_replace(low, low.text, base, 48, 12, [], 1920, 1080)
    assert lbox.bottom() <= 1080


@pytest.mark.parametrize("mode", ["replace", "bilingual"])
def test_overlay_paints_items(qapp, mode):
    from dichtat.render.overlay import DisplayMode, OverlayItem, OverlayWindow

    w = OverlayWindow(mode=DisplayMode(mode))
    w.resize(300, 120)
    w.set_items([OverlayItem(10, 10, 200, 24, "Nhiệm vụ: Tìm chìa khóa", bg=(0, 0, 128))])
    img = w.grab().toImage()
    y = 15 if mode == "replace" else 40
    assert img.pixelColor(12, y).blue() > 60
    w.clear()
    assert w._items == []


def test_place_box_stays_on_screen():
    from dichtat.render.overlay import DisplayMode, OverlayItem, place_box

    mid = OverlayItem(100, 300, 400, 30, "x")
    low = OverlayItem(100, 1040, 400, 30, "x")  # phụ đề game sát đáy màn hình 1080
    b = place_box(mid, 50, DisplayMode.BILINGUAL, 1080)
    assert (b.y(), b.height()) == (332, 50)  # bình thường: ngay dưới chữ gốc
    b = place_box(low, 50, DisplayMode.BILINGUAL, 1080)
    assert b.bottom() <= 1080 and b.y() == 1040 - 50 - 2  # không đủ chỗ: lên trên chữ gốc
    tall = OverlayItem(100, 20, 400, 30, "x")
    b = place_box(tall, 1200, DisplayMode.BILINGUAL, 1080)
    assert b.y() == 0  # dài hơn cả màn hình: bám đỉnh
    b = place_box(mid, 20, DisplayMode.REPLACE, 1080)
    assert (b.y(), b.height()) == (300, 30)  # vừa khung: đè đúng chỗ
    b = place_box(low, 70, DisplayMode.REPLACE, 1080)
    assert b.height() == 70 and b.bottom() == 1080  # tràn khung sát đáy: đẩy lên
    assert b.x() == 100 and b.width() == 400
