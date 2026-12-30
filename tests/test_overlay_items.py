import numpy as np
import pytest

pytest.importorskip("PySide6")

from dichtat.app.ocr_worker import OcrResult, lines_to_result  # noqa: E402
from dichtat.app.overlay_items import (  # noqa: E402
    ChangeWatcher,
    build_overlay_items,
    frame_signature,
    signature_diff,
)
from dichtat.core.models import OcrLine, Rect  # noqa: E402
from dichtat.render.screens import ScreenMap  # noqa: E402

# Màn 125%: logic 1536x864 tại (-1536, 0), vật lý 1920x1080 tại (-1920, 0)
SCREEN = ScreenMap("laptop", Rect(-1536, 0, 1536, 864), Rect(-1920, 0, 1920, 1080), "name")


def ocr_with(rects, colors=()):
    blocks = tuple(f"b{i}" for i in range(len(rects)))
    return OcrResult("\n\n".join(blocks), blocks, len(rects), 1.0, tuple(rects), tuple(colors))


def test_items_scaled_to_logical():
    region = Rect(-1920 + 500, 200, 600, 300)
    ocr = ocr_with(
        [Rect(0, 0, 100, 50), Rect(50, 100, 200, 25)], [((1, 2, 3), (255, 255, 255))] * 2
    )
    items = build_overlay_items(ocr, ["Một", "Hai"], region, SCREEN)
    assert len(items) == 2
    a = items[0]
    # vật lý (-1420, 200) -> logic (-1136, 160) -> trong màn (400, 160), nới 2 px
    assert (a.x, a.y) == (400 - 2, 160 - 2)
    assert (a.w, a.h) == (80 + 4, 40 + 4)
    assert a.text == "Một" and a.bg == (1, 2, 3)


def test_items_merge_when_counts_differ_and_skip_empty():
    region = Rect(0, 0, 100, 100)
    screen = ScreenMap("s", Rect(0, 0, 100, 100), Rect(0, 0, 100, 100), "name")
    ocr = ocr_with([Rect(10, 10, 20, 10), Rect(10, 40, 50, 10)])
    items = build_overlay_items(ocr, ["Đã sửa thành một đoạn"], region, screen)
    assert len(items) == 1
    assert (items[0].x, items[0].y, items[0].w, items[0].h) == (8, 8, 54, 44)
    assert build_overlay_items(ocr, ["", "x"], region, screen)[0].text == "x"
    assert len(build_overlay_items(ocr, ["", "x"], region, screen)) == 1
    assert build_overlay_items(ocr, ["  ", ""], region, screen) == []
    assert build_overlay_items(ocr_with([]), ["x"], region, screen) == []


def test_lines_to_result_colors():
    img = np.zeros((60, 120, 4), dtype=np.uint8)
    img[:, :, :3] = (200, 100, 50)  # BGR -> nền RGB (50, 100, 200)
    lines = [OcrLine("Hello", Rect(10, 10, 50, 20))]
    res = lines_to_result(lines, "en", 1.0, img)
    assert res.block_rects == (Rect(10, 10, 50, 20),)
    assert res.block_colors == (((50, 100, 200), (255, 255, 255)),)
    assert lines_to_result(lines, "en", 1.0).block_colors == ()


def test_signature_and_watcher():
    a = np.zeros((40, 40, 4), dtype=np.uint8)
    b = np.full((40, 40, 4), 100, dtype=np.uint8)
    sa, sb = frame_signature(a), frame_signature(b)
    assert sa.shape == (10, 10)
    assert signature_diff(sa, sb) == 100.0
    assert signature_diff(sa, None) == 255.0
    assert signature_diff(sa, frame_signature(np.zeros((20, 40, 4), dtype=np.uint8))) == 255.0

    w = ChangeWatcher()
    assert w.should_read(sa) is False  # lần đầu: chưa đứng yên
    assert w.should_read(sa) is True  # chưa đọc lần nào, đã đứng yên
    w.mark_read(sa)
    assert w.should_read(sa) is False
    assert w.should_read(sb) is False  # vừa đổi
    assert w.should_read(sb) is True  # đứng yên
    w.mark_read(sb)
    w.reset()
    assert w.should_read(sb) is False


def test_source_size_is_scaled_to_the_screen():
    """Cỡ chữ gốc đo bằng pixel vật lý, vẽ ở màn hình 125% thì đổi sang đơn vị logic."""
    from dichtat.app.overlay_items import items_for_regions
    from dichtat.app.window_mode import RegionView
    from dichtat.render.style import SourceInk

    look = ((0, 0, 0), (255, 255, 255), None)
    label = RegionView(
        1, Rect(-1420, 200, 100, 50), "Mời", *look, pad=5, ink=SourceInk(40.0, 5, 10), weight=0.9
    )
    plain = RegionView(2, Rect(-1420, 400, 100, 50), "Chơi", *look)
    items = items_for_regions([label, plain], SCREEN)
    assert items[0].src_px == pytest.approx(32.0, abs=0.6)
    assert items[0].insets == pytest.approx((8.0, 12.0), abs=0.6)
    assert items[1].src_px is None and items[1].insets is None
    assert [it.weight for it in items] == [0.9, None]
