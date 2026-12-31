import numpy as np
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


def _inside(item, lay):
    from PySide6.QtCore import QRectF

    from dichtat.render.overlay import layout_ink

    box = QRectF(item.x, item.y, item.w, item.h)
    return lay.box == box and box.adjusted(-0.5, -0.5, 0.5, 0.5).contains(layout_ink(lay))


def test_layout_replace_stays_inside_original_box(qapp):
    """Che chữ gốc: chữ dịch luôn nằm gọn trong khung chữ gốc (thử Master Duel 24/12)."""
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import REPLACE_MIN_PX, OverlayItem, fit_font, layout_replace

    base = QFont("DejaVu Sans")
    # Nút một dòng cao 34 px: một dòng căn giữa, cỡ đo theo nét chữ nên to hơn cách đo theo
    # chiều cao dòng (trước đây chữ dịch chỉ bằng 2/3 chữ game)
    button = OverlayItem(300, 300, 330, 34, "Tên của lá bài này là gì?")
    lay = layout_replace(button, button.text, base, 48)
    by_line = fit_font(base, button.text, 330, 34, 48, 8)[0].pixelSize()
    assert lay.single and _inside(button, lay)
    assert lay.font.pixelSize() > by_line and lay.font.pixelSize() >= 0.75 * 30
    # Nhãn menu dịch ra dài hơn nhiều: co chữ, không nới ngang, không nới xuống
    label = OverlayItem(100, 200, 60, 20, "Nhật ký nhiệm vụ")
    lay = layout_replace(label, label.text, base, 48)
    assert _inside(label, lay) and lay.text.replace("\u00a0", " ") == label.text
    assert REPLACE_MIN_PX <= lay.font.pixelSize() < 16
    # Đoạn nhiều dòng (khung thoại): tự xuống dòng, căn trái, trong khung
    para = OverlayItem(100, 600, 500, 90, "Hãy tìm thanh kiếm bị mất trong hang động phía bắc " * 2)
    lay = layout_replace(para, para.text.strip(), base, 48)
    assert not lay.single and _inside(para, lay)
    # Khung quá chật: rút gọn bằng "…", vẫn trong khung
    tiny = OverlayItem(10, 10, 40, 12, "Nhận phần thưởng nhiệm vụ hằng ngày")
    lay = layout_replace(tiny, tiny.text, base, 48)
    assert lay.text.endswith("…") and lay.font.pixelSize() == REPLACE_MIN_PX
    assert _inside(tiny, lay)
    tall = OverlayItem(10, 10, 60, 40, "Nhận phần thưởng nhiệm vụ hằng ngày của tuần này")
    lay = layout_replace(tall, tall.text, base, 48)
    assert _inside(tall, lay)  # 8 px, 4 dòng: vừa đủ, không phải rút gọn
    two = OverlayItem(10, 10, 60, 22, "Nhận phần thưởng nhiệm vụ hằng ngày của tuần này " * 2)
    lay = layout_replace(two, two.text.strip(), base, 48)
    assert lay.text.endswith("…") and not lay.single and _inside(two, lay)


def test_layout_replace_single_line_ink_centred(qapp):
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, layout_ink, layout_replace

    base = QFont("DejaVu Sans")
    for text in ("TIẾP", "Tiếp tục", "Ổn", "gg"):
        item = OverlayItem(50, 80, 200, 30, text)
        ink = layout_ink(layout_replace(item, text, base, 48))
        assert abs(ink.center().y() - 95) <= 1.0, text
        assert abs(ink.center().x() - 150) <= 2.0, text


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


def test_menu_labels_in_one_column_get_even_sizes(qapp):
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, layout_replace, layout_replace_all

    base = QFont("DejaVu Sans")
    texts = ["Vé", "Vé vàng", "Danh sách nhiệm vụ", "Phần thưởng", "Thoát"]
    menu = [OverlayItem(100, 100 + 60 * i, 190, 30, t) for i, t in enumerate(texts)]
    alone = [layout_replace(it, it.text, base, 48).font.pixelSize() for it in menu]
    lays = layout_replace_all(menu, base, 48)
    sizes = [lay.font.pixelSize() for lay in lays]
    median = sorted(alone)[len(alone) // 2]
    assert max(sizes) == median and all(s <= a for s, a in zip(sizes, alone, strict=True))
    assert all(_inside(it, lay) for it, lay in zip(menu, lays, strict=True))
    # Khác cột hoặc khác cỡ: không bị kéo theo
    other = OverlayItem(900, 100, 190, 30, "Vé")
    lays = layout_replace_all([*menu, other], base, 48)
    assert lays[-1].font.pixelSize() == layout_replace(other, "Vé", base, 48).font.pixelSize()


def test_tabs_in_one_row_get_even_sizes(qapp):
    """Các tab nằm ngang (Missions: Tất cả nhiệm vụ / Hàng ngày / Đăng nhập / Trọn đời) cùng cỡ
    chữ (soi ảnh Master Duel 24/12: 'Hàng ngày' nhỏ hơn hẳn tab bên cạnh)."""
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, layout_replace, layout_replace_all

    base = QFont("DejaVu Sans")
    labels = ["Tất cả", "Hàng ngày", "Đăng nhập", "Trọn đời"]
    widths = [90, 150, 110, 200]
    x, tabs = 50, []
    for t, w in zip(labels, widths, strict=True):
        tabs.append(OverlayItem(x, 300, w, 28, t))
        x += w + 20
    alone = [layout_replace(it, it.text, base, 48).font.pixelSize() for it in tabs]
    sizes = [lay.font.pixelSize() for lay in layout_replace_all(tabs, base, 48)]
    assert max(sizes) == sorted(alone)[len(alone) // 2] < max(alone)


def test_web_paragraphs_in_one_column_get_even_sizes(qapp):
    """Trang truyện trên web: các đoạn cùng cột cùng cỡ chữ gốc thì bản dịch cũng gần cùng cỡ,
    không đoạn 25 px cạnh đoạn 20 px."""
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, layout_replace, layout_replace_all

    base = QFont("DejaVu Sans")
    texts = [
        "Bà Bennet nói với chồng rằng Netherfield cuối cùng đã có người thuê, và bà muốn ông "
        "biết ngay.",
        "Ông Bennet trả lời rằng ông chưa nghe. Bà bảo ông rằng chắc chắn đã có người thuê, vì "
        "bà Long vừa ở đó và kể lại cho bà nghe mọi chuyện về người đàn ông trẻ giàu có ấy.",
        "Ông không đáp lại một lời nào, chỉ tiếp tục đọc tờ báo buổi sáng của mình, còn bà "
        "thì ngồi im chờ.",
        "Bà nói tiếp, giọng sốt ruột, rằng ông không muốn biết ai đã thuê sao, và ông đáp rằng "
        "bà muốn kể thì ông nghe.",
    ]
    heights = [72, 120, 48, 72]  # 24 px mỗi dòng chữ gốc
    y, paras = 80, []
    for i, (text, h) in enumerate(zip(texts, heights, strict=True)):
        paras.append(OverlayItem(120 + (i % 2), y, 640 - 2 * (i % 2), h, text))
        y += h + 20
    alone = [layout_replace(it, it.text, base, 48) for it in paras]
    # Máy Windows không có DejaVu Sans (Qt thay bằng Tahoma): chỉ cần mọi đoạn tự xuống dòng
    # và cỡ khác nhau, không phụ thuộc cỡ cụ thể.
    assert not any(lay.single for lay in alone) and len({a.font.pixelSize() for a in alone}) > 1
    lays = layout_replace_all(paras, base, 48)
    sizes = [lay.font.pixelSize() for lay in lays]
    lower = sorted(a.font.pixelSize() for a in alone)[(len(alone) - 1) // 2]
    assert max(sizes) == lower and max(sizes) - min(sizes) < max(
        alone_px := [a.font.pixelSize() for a in alone]
    ) - min(alone_px)
    assert all(s <= a.font.pixelSize() for s, a in zip(sizes, alone, strict=True))
    assert all(_inside(it, lay) for it, lay in zip(paras, lays, strict=True))
    # Đoạn ở cột khác (khung bên lề) không bị kéo theo
    side = OverlayItem(900, 80, 200, 96, texts[2])
    lays = layout_replace_all([*paras, side], base, 48)
    assert lays[-1].font.pixelSize() == layout_replace(side, side.text, base, 48).font.pixelSize()


def test_layout_replace_long_word_shrinks_instead_of_spilling_sideways(qapp):
    """Laptop 24/12, truyện Hàn: "Komona!" cỡ 48 px trong bong bóng rộng 60 px chỉ thấy "Komo"
    (Qt không ngắt giữa từ, chỉ đo chiều cao thì tưởng vừa)."""
    from PySide6.QtGui import QFont, QFontMetricsF

    from dichtat.render.overlay import OverlayItem, fit_font, layout_replace

    base = QFont("DejaVu Sans")
    bubble = OverlayItem(100, 100, 60, 80, "Komona!")
    lay = layout_replace(bubble, bubble.text, base, 48)
    assert lay.text == "Komona!" and _inside(bubble, lay)
    assert lay.font.pixelSize() >= 12
    font, needed = fit_font(base, "Komona!", 60, 80, 48, 8)
    # Cả từ nằm gọn trong bề ngang (máy Windows không có DejaVu Sans nên không so cỡ cụ thể).
    assert needed <= 80 and QFontMetricsF(font).horizontalAdvance("Komona!") <= 60 + 0.5
    mixed = OverlayItem(100, 100, 70, 120, "Komona! Thị trưởng đến rồi kìa!")
    assert _inside(mixed, layout_replace(mixed, mixed.text, base, 48))
    narrow = OverlayItem(100, 100, 30, 60, "Supercalifragilistic tuyệt vời")
    lay = layout_replace(narrow, narrow.text, base, 48)
    assert lay.text.endswith("…") and _inside(narrow, lay)


def test_layout_replace_condenses_long_translation_before_shrinking(qapp):
    """Bản dịch dài hơn tên nút: nén ngang 88% để chữ gần cỡ chữ game hơn, vẫn trong khung;
    chữ vừa sẵn thì không nén."""
    from PySide6.QtGui import QFont, QFontDatabase

    from dichtat.render.overlay import (
        CONDENSE_STRETCH,
        OverlayItem,
        _layout_replace,
        layout_replace,
    )

    # Máy Windows không có DejaVu Sans; Qt offscreen thay bằng Agency FB, phông mà đặt độ rộng 88%
    # lại làm chữ RỘNG hơn (laptop 25/12: 159 -> 182 px), nên không bao giờ nén. Dùng phông có thật.
    families = QFontDatabase.families()
    base = QFont(next((f for f in ("DejaVu Sans", "Segoe UI", "Arial") if f in families), ""))
    # Nút hẹp so với chữ để bề ngang (không phải chiều cao) giới hạn cỡ chữ với mọi phông.
    button = OverlayItem(300, 300, 240, 34, "Tên của lá bài này là gì?")
    plain = _layout_replace(button, button.text, base, 48)
    lay = layout_replace(button, button.text, base, 48)
    assert lay.font.stretch() == CONDENSE_STRETCH and _inside(button, lay)
    assert lay.font.pixelSize() >= plain.font.pixelSize() * 1.08
    short = OverlayItem(300, 300, 240, 34, "Xong")
    assert layout_replace(short, short.text, base, 48).font.stretch() in (0, 100)
    para = OverlayItem(100, 600, 500, 90, "Hãy tìm thanh kiếm bị mất trong hang động phía bắc " * 2)
    lay = layout_replace(para, para.text.strip(), base, 48)
    assert _inside(para, lay)
    narrow_base = QFont(base)
    narrow_base.setStretch(75)  # phông đã đặt độ rộng riêng: không đổi
    assert layout_replace(button, button.text, narrow_base, 48).font.stretch() == 75


def test_layout_uses_text_box_inside_round_bubble(qapp):
    """Truyện tranh: nền che cả khung vẽ, nhưng chữ dịch chỉ đặt trong chỗ nằm trọn trong lòng bong
    bóng (laptop 25/12: dòng cuối nằm đè lên tranh ngoài bong bóng)."""
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, layout_replace_all, text_item

    base = QFont("DejaVu Sans")
    text = "Cậu sẽ đưa tớ đến địa điểm thi đấu à?"
    item = OverlayItem(100, 100, 200, 140, text, text_box=(130, 125, 140, 90))
    (lay,) = layout_replace_all([item], base, 48)
    inner = text_item(item)
    assert (inner.x, inner.y, inner.w, inner.h) == (130, 125, 140, 90) and inner.text == text
    assert _inside(inner, lay)
    plain = OverlayItem(100, 100, 200, 140, text)
    assert text_item(plain) is plain and _inside(plain, layout_replace_all([plain], base, 48)[0])


@pytest.mark.parametrize("align", ["left", "center", "right", None])
def test_translation_follows_source_alignment(qapp, sans, align):
    """Câu dịch hai dòng và nhãn ngắn hơn khung đều sát mép (hoặc tâm) mà chữ gốc thẳng theo."""
    from PySide6.QtGui import QFont, QImage

    from dichtat.render.overlay import OverlayItem, OverlayWindow

    para = OverlayItem(
        50, 20, 300, 60, "Tôi đã đợi cậu ở đây suốt cả buổi chiều.", (0, 0, 0), align=align
    )
    label = OverlayItem(50, 120, 300, 30, "Chơi", (0, 0, 0), align=align)
    win = OverlayWindow()
    win.base_font = QFont(sans)
    win.max_font_px = 20
    win.resize(400, 200)
    win.set_items([para, label])
    image = QImage(400, 200, QImage.Format.Format_ARGB32)
    image.fill(0)
    win.render(image)

    def ink(y0, y1):
        xs = [
            x
            for y in range(y0, y1)
            for x in range(50, 350)
            if image.pixelColor(x, y).red() > 128 and image.pixelColor(x, y).alpha() > 128
        ]
        return min(xs), max(xs)

    last_line = ink(52, 80)  # dòng cuối ngắn hơn khung
    short = ink(120, 150)
    middle = (last_line[0] + last_line[1]) / 2
    if align in ("left", None):
        assert last_line[0] < 60 and last_line[1] < 330
    elif align == "right":
        assert last_line[1] > 340 and last_line[0] > 70
    else:
        assert abs(middle - 200) <= 3
    if align == "left":
        assert short[0] < 60
    elif align == "right":
        assert short[1] > 340
    else:  # chưa biết: nhãn một dòng vẫn nằm giữa khung như trước
        assert abs((short[0] + short[1]) / 2 - 200) <= 3


def test_menu_labels_with_same_source_size_ignore_uneven_ocr_boxes(qapp):
    """Bốn mục menu cùng cỡ chữ gốc mà khung OCR cao 26-40 px: chữ dịch vẫn cùng một cỡ, không to
    hơn chữ gốc. Tiêu đề to hơn ở cùng cột giữ cỡ của nó."""
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, layout_replace_all

    base = QFont("DejaVu Sans")
    rows = [("Mời", 26), ("Rất dễ", 40), ("Hết hàng", 32), ("Chơi", 36)]

    def menu(src_px):
        return [
            OverlayItem(100, 100 + 60 * i, 260, h, t, src_px=src_px and src_px + i % 2)
            for i, (t, h) in enumerate(rows)
        ]

    loose = [lay.font.pixelSize() for lay in layout_replace_all(menu(None), base, 48)]
    assert max(loose) > 1.3 * min(loose)
    title = OverlayItem(100, 20, 400, 60, "Cửa hàng", src_px=44)
    lays = layout_replace_all([title, *menu(20)], base, 48)
    sizes = [lay.font.pixelSize() for lay in lays]
    assert max(sizes[1:]) - min(sizes[1:]) <= 1 and max(sizes[1:]) <= 21
    assert sizes[0] > 1.5 * sizes[1]


def test_source_ink_reads_font_size_from_ink(qapp, sans):
    """Cùng cỡ chữ thì ra cùng số, dù chữ có đuôi, chữ thường hay khung OCR rộng hẹp khác nhau."""
    from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter

    from dichtat.core.models import Rect
    from dichtat.render.style import source_ink

    font = QFont(sans)
    font.setPixelSize(40)
    found = []
    for i, text in enumerate(["Guild", "Multiplayer", "menu", "PLAY", "easy"]):
        image = QImage(500, 120, QImage.Format.Format_RGB32)
        image.fill(QColor(30, 34, 48))
        painter = QPainter(image)
        painter.setFont(font)
        painter.setPen(QColor(240, 240, 240))
        painter.drawText(40, 70, text)
        painter.end()
        frame = np.frombuffer(image.constBits(), np.uint8).reshape(120, 500, 4).copy()
        ink = QFontMetricsF(font).tightBoundingRect(text)
        slack = 2 + 2 * (i % 3)
        rect = Rect(
            int(40 + ink.x()) - 2,
            int(70 + ink.y()) - slack,
            int(ink.width()) + 6,
            int(ink.height()) + 2 * slack,
        )
        source = source_ink(frame, rect, text)
        assert 1 <= source.left <= 4 and 3 <= source.right <= 6
        found.append(source.px)
    assert all(34 <= size <= 46 for size in found)
    assert max(found) <= 1.12 * min(found)
    assert source_ink(frame, rect, "...") is None
    assert source_ink(np.zeros_like(frame), rect, "easy") is None
    assert source_ink(frame, Rect(600, 0, 40, 20), "easy") is None


def test_left_labels_start_where_the_source_text_starts(qapp):
    """Khung OCR của các mục rộng hẹp khác nhau: chữ dịch vẫn thẳng mép trái với chữ gốc."""
    from PySide6.QtGui import QFont

    from dichtat.render.overlay import OverlayItem, layout_ink, layout_replace

    base = QFont("DejaVu Sans")
    for box_x, inset in ((90, 10), (96, 4), (80, 20)):
        item = OverlayItem(
            box_x, 50, 200, 40, "Đấu lại", src_px=20, insets=(inset, 9), align="left"
        )
        assert layout_ink(layout_replace(item, item.text, base, 20)).x() == pytest.approx(
            100, abs=1
        )
    tight = OverlayItem(90, 50, 60, 40, "Đấu lại", src_px=20, insets=(10, 9), align="left")
    assert _inside(tight, layout_replace(tight, tight.text, base, 20))


def test_box_corners_are_rounded_but_small_boxes_stay_square():
    from PySide6.QtCore import QRectF

    from dichtat.render.overlay import corner_radius

    assert corner_radius(QRectF(0, 0, 200, 40)) == 6.0
    assert corner_radius(QRectF(0, 0, 200, 12)) == 3.0
    assert corner_radius(QRectF(0, 0, 3, 3)) < 1.0


def test_rounded_box_leaves_the_corner_pixel_clear(qapp):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter

    from dichtat.render.overlay import fill_rounded

    img = QImage(100, 40, QImage.Format.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    fill_rounded(p, QRectF(0, 0, 100, 40), QColor(20, 20, 20))
    p.end()
    assert QColor.fromRgba(img.pixel(0, 0)).alpha() < 128
    assert QColor.fromRgba(img.pixel(50, 20)).alpha() == 255


def test_blend_background_is_drawn_with_rounded_corners(qapp):
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QColor, QImage, QPainter

    from dichtat.render.overlay import draw_image_rounded

    src = QImage(100, 40, QImage.Format.Format_ARGB32)
    src.fill(QColor(200, 30, 30))
    img = QImage(100, 40, QImage.Format.Format_ARGB32)
    img.fill(0)
    p = QPainter(img)
    draw_image_rounded(p, QRectF(0, 0, 100, 40), src)
    p.end()
    assert QColor.fromRgba(img.pixel(0, 0)).alpha() < 128
    assert QColor.fromRgba(img.pixel(50, 20)).alpha() == 255
