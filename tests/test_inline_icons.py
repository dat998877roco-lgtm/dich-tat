"""Hình phím nằm giữa câu: tìm hình, nối câu, giữ hình qua bản dịch, vẽ lại đúng chỗ."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QRectF
from PySide6.QtGui import QFont, QImage

from dichtat.core.inline_icons import (
    ICON,
    find_icons,
    join_icons,
    keep_icons,
    number_icons,
    split_marks,
)
from dichtat.core.models import OcrLine, Rect, TextBlock, TextRegion
from dichtat.core.pipeline import ScreenPipeline
from dichtat.render.icon_text import icon_rects, place_icons
from dichtat.render.overlay import (
    BG_BLEND,
    OverlayItem,
    OverlayWindow,
    layout_replace,
    tune_font,
)

GROUND = (40, 30, 24)
KEY = Rect(150, 44, 34, 34)


def _frame(key: Rect | None = KEY, w: int = 640, h: int = 120) -> np.ndarray:
    """Hàng chữ giả (nét cao 20) với một phím trắng có chữ E ở giữa."""
    frame = np.full((h, w, 3), GROUND, np.uint8)
    for x in range(60, 420, 14):
        if key is None or x + 9 < key.x - 4 or x > key.right + 4:
            cv2.rectangle(frame, (x, 51), (x + 8, 70), (235, 235, 235), 2)
    if key is not None:
        cv2.rectangle(frame, (key.x, key.y), (key.right - 1, key.bottom - 1), (250, 250, 250), -1)
        cv2.putText(frame, "E", (key.x + 9, key.y + 25), 0, 0.7, (20, 20, 20), 2)
    return frame


def _read(_crop: np.ndarray) -> list[OcrLine]:
    raise AssertionError("không được đọc lại")


def test_finds_the_key_and_nothing_in_plain_text() -> None:
    row = Rect(56, 47, 368, 28)
    (found,) = find_icons(_frame(), row)
    assert found.iou(KEY) > 0.8
    assert find_icons(_frame(None), row) == []


def _drawn(text: str, px: int, soft: bool = False) -> tuple[np.ndarray, Rect]:
    """Dòng chữ thật và khung ôm sát nét như Windows OCR trả về."""
    frame = np.full((140, 900, 3), GROUND, np.uint8)
    cv2.putText(frame, text, (60, 80), cv2.FONT_HERSHEY_DUPLEX, px / 22, (235, 235, 235), 2, 16)
    if soft:
        frame = cv2.GaussianBlur(frame, (0, 0), 1.0)
    ys, xs = np.nonzero(np.abs(frame.astype(int) - GROUND).max(axis=2) > 90)
    x, y = int(xs.min()), int(ys.min())
    return frame, Rect(x, y, int(xs.max()) - x + 1, int(ys.max()) - y + 1)


@pytest.mark.parametrize("soft", [False, True])
@pytest.mark.parametrize("px", [18, 28, 40])
@pytest.mark.parametrize(
    "text",
    ["Recommended", "Game Settings", "Tutorial", "Submenu", "You can change your Player Name"],
)
def test_letters_in_a_tight_box_are_not_icons(text: str, px: int, soft: bool) -> None:
    frame, row = _drawn(text, px, soft)
    assert find_icons(frame, row) == []


def test_cut_that_eats_letters_is_undone() -> None:
    whole = OcrLine("Open Settings now", Rect(56, 47, 366, 28))
    texts = iter(["Open", "ettings now"])

    def read(crop: np.ndarray) -> list[OcrLine]:
        return [OcrLine(next(texts), Rect(0, 0, crop.shape[1], crop.shape[0]))]

    assert join_icons([whole], _frame(), read) == [whole]


def test_words_misread_on_the_small_crop_keep_the_first_reading() -> None:
    def cut(whole: str, *pieces: str) -> str:
        texts = iter(pieces)

        def read(crop: np.ndarray) -> list[OcrLine]:
            return [OcrLine(next(texts), Rect(0, 0, crop.shape[1], crop.shape[0]))]

        lines = join_icons([OcrLine(whole, Rect(56, 47, 366, 28))], _frame(), read)
        return " ".join(ln.text for ln in lines)

    assert cut("Press E to CONNECTING", "Press", "to CONNECTINB") == f"Press {ICON} to CONNECTING"
    assert cut("Press E to CONNECTING", "Press", "to CONNECTIN") == f"Press {ICON} to CONNECTING"
    # Mất hẳn một từ viết hoa: khối đã cắt là chữ, giữ bản đọc đầu.
    assert cut("Press CONTINUE now", "Press", "now") == "Press CONTINUE now"


def test_no_search_over_a_busy_scene() -> None:
    noise = np.random.default_rng(3).integers(0, 255, (120, 640, 3), dtype=np.uint8)
    noise[KEY.y : KEY.bottom, KEY.x : KEY.right] = 255
    assert find_icons(noise, Rect(56, 47, 368, 28)) == []


def test_pieces_on_both_sides_become_one_line_in_order() -> None:
    pieces = [
        OcrLine("to open the map", Rect(192, 47, 230, 28)),
        OcrLine("Press", Rect(56, 48, 86, 27)),
    ]
    (line,) = join_icons(pieces, _frame(), _read)
    assert line.text == f"Press {ICON} to open the map" and len(line.icons) == 1
    assert line.rect.x == 56 and line.rect.right == 422


def test_icon_misread_as_a_letter_is_read_again_without_it() -> None:
    texts = iter(["按下", "打开地图"])

    def read(crop: np.ndarray) -> list[OcrLine]:
        return [OcrLine(next(texts), Rect(0, 0, crop.shape[1], crop.shape[0]))]

    whole = OcrLine("按下回打开地图", Rect(56, 47, 366, 28))
    (line,) = join_icons([whole], _frame(), read)
    assert line.text == f"按下{ICON}打开地图"


def test_failed_second_reading_keeps_the_first() -> None:
    whole = OcrLine("Press E to open the map", Rect(56, 47, 366, 28))
    assert join_icons([whole], _frame(), lambda _crop: []) == [whole]


def test_icon_beside_a_button_name_is_left_alone() -> None:
    key = Rect(60, 44, 34, 34)
    label = OcrLine("Interact", Rect(110, 47, 100, 28))
    assert join_icons([label], _frame(key), _read) == [label]


def test_a_button_with_its_own_label_is_not_an_icon() -> None:
    key = Rect(200, 44, 90, 34)
    row = [
        OcrLine("未下载的模型文件", Rect(56, 47, 138, 28)),
        OcrLine("下载", Rect(215, 47, 60, 28)),
    ]
    assert join_icons(row, _frame(key), _read) == row


def test_label_painted_on_a_solid_badge_is_not_lost() -> None:
    badge = Rect(60, 44, 60, 34)
    line = OcrLine("HP", Rect(66, 47, 40, 28))
    assert join_icons([line], _frame(badge), lambda _crop: []) == [line]


def test_marks_are_numbered_and_the_block_covers_the_icons() -> None:
    icons = (Rect(50, 5, 30, 40), Rect(150, 5, 30, 40))
    line = OcrLine(f"Press {ICON} or {ICON}", Rect(0, 10, 200, 28), icons=icons)
    block = number_icons(TextBlock((line,), line.rect, line.text))
    assert block.text == "Press [K1] or [K2]" and block.rect == Rect(0, 5, 200, 40)


def test_changed_key_picture_replaces_the_old_one() -> None:
    line = OcrLine(f"Press {ICON} now", Rect(56, 44, 366, 34), icons=(KEY,))
    block = number_icons(TextBlock((line,), line.rect, line.text))
    region = TextRegion(1, block.rect, block.text)
    at = Rect(0, 0, 640, 120)
    frame = _frame()
    keep_icons(region, [block], frame, at)
    first = region.icons
    keep_icons(region, [block], frame.copy(), at)
    assert region.icons is first
    frame[KEY.y : KEY.bottom, KEY.x : KEY.right] = (30, 60, 220)
    keep_icons(region, [block], frame, at)
    assert region.icons is not first and len(region.icons) == 1


def test_translation_keeps_every_key() -> None:
    assert split_marks("Nhấn [K1] để mở", 1) == ["Nhấn", 0, "để mở"]
    assert split_marks("[K2]nhấn, rồi [ k1 ]", 2) == [1, "nhấn, rồi", 0]
    assert split_marks("Nhấn K1 để mở, K2 để đóng", 2) == ["Nhấn", 0, "để mở,", 1, "để đóng"]
    assert split_marks("Mua AK12 hay K100?", 1) == [0, "Mua AK12 hay K100?"]
    assert split_marks("Nghỉ bên đống lửa", 1) == [0, "Nghỉ bên đống lửa"]
    assert split_marks("Nhấn [K1] hay [K1] hay [K7]", 1) == ["Nhấn", 0, "hay", "hay"]


def test_picture_is_drawn_into_the_gap(qapp) -> None:  # noqa: ANN001
    picture = np.zeros((30, 30, 4), np.uint8)
    picture[...] = (0, 200, 0, 255)
    text, icons = place_icons(
        "Nhấn [K1] để mở bản đồ và xem đường đi tới thành phố kế bên", [picture]
    )
    assert "[K1]" not in text and icons == (picture,)
    bg = np.full((60, 300, 3), 20, np.uint8)
    item = OverlayItem(10, 10, 300, 60, text, bg_image=bg, icons=icons, align="left")
    window = OverlayWindow()
    window.resize(330, 90)
    window.bg_mode = BG_BLEND
    window.set_items([item])
    image = QImage(330, 90, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(0)
    window.render(image)
    px = np.frombuffer(image.constBits(), np.uint8).reshape(90, 330, 4).astype(int)
    green = (px[..., 1] > 150) & (px[..., 0] < 60) & (px[..., 2] < 60)
    ys, xs = np.nonzero(green)
    lay = layout_replace(item, text, window.base_font, window.max_font_px)
    (room,) = icon_rects(lay.text, lay.font, lay.text_rect, lay.flags)
    assert room.left() - 1 <= xs.min() and xs.max() <= room.right() + 1
    assert room.top() - 1 <= ys.min() and ys.max() <= room.bottom() + 1
    white = (px[..., :3].min(axis=2) > 150)[ys.min() : ys.max(), xs.min() - 1 : xs.max() + 2]
    assert not white.any()  # chữ không đè lên hình


def test_gap_follows_the_wrapped_line(qapp) -> None:  # noqa: ANN001
    font = tune_font(QFont())
    font.setPixelSize(16)
    picture = np.zeros((30, 30, 4), np.uint8)
    text, _ = place_icons("Đứng cạnh đống lửa rồi nhấn phím này [K1] để nghỉ", [picture])
    (room,) = icon_rects(text, font, QRectF(0, 0, 150, 200), 0x1000)
    assert room.top() > 16 and room.right() <= 151


class _Ocr:
    name = "giả"

    def __init__(self) -> None:
        self.calls = 0

    def recognize(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:  # noqa: ARG002
        self.calls += 1
        if image.shape[1] > 500:
            return [OcrLine("Press E to open the map", Rect(56, 47, 366, 28))]
        text = "Press" if image.shape[1] < 150 else "to open the map"
        return [OcrLine(text, Rect(14, 14, image.shape[1] - 28, 28))]


def test_game_scan_sends_the_mark_and_reads_pieces_once() -> None:
    ocr, at = _Ocr(), Rect(0, 0, 640, 120)
    pipeline = ScreenPipeline(ocr, ocr_lang="en")
    pipeline.scan(_frame(), at)
    assert [r.source_text for r in pipeline.tracker.regions()] == ["Press [K1] to open the map"]
    (region,) = pipeline.tracker.regions()
    assert len(region.icons) == 1 and region.icons[0].picture.shape[2] == 4
    calls = ocr.calls
    pipeline._prev = None
    pipeline.scan(_frame(), at)
    assert ocr.calls == calls + 1  # chỉ đọc lại cả khung, mẩu cạnh hình dùng lại


def test_web_pages_are_not_searched_for_keys() -> None:
    pipeline = ScreenPipeline(_Ocr(), ocr_lang="en", follow_scroll=True)
    pipeline.scan(_frame(), Rect(0, 0, 640, 120))
    assert [r.source_text for r in pipeline.tracker.regions()] == ["Press E to open the map"]


def test_weight_and_serif_are_not_measured_beside_a_key(qapp, monkeypatch) -> None:  # noqa: ANN001
    # Chữ có "[K1]" không so được với ảnh: đo ra "đậm" dù chữ gốc mảnh.
    from dichtat.app import window_mode
    from dichtat.core.models import InlineIcon, Translation
    from tests.test_window_mode import MockTranslator, Scene, make_scanner

    monkeypatch.setattr(window_mode, "bold_score", lambda *_a: 1.0)
    monkeypatch.setattr(window_mode, "serif_score", lambda *_a: 1.0)
    scanner, _db = make_scanner(Scene(), MockTranslator())
    tracker = scanner._tracker
    boxes = {"Press [K1] to open": Rect(56, 40, 360, 40), "Open the map": Rect(56, 200, 200, 30)}
    lines = [OcrLine(text, rect) for text, rect in boxes.items()]
    tracker.update([TextBlock((ln,), ln.rect, ln.text) for ln in lines], [Rect(0, 0, 640, 400)])
    for region in tracker.regions():
        tracker.accept(Translation(region.region_id, region.version, "Nhấn [K1] để mở"))
        if "[K1]" in region.source_text:
            region.icons = (InlineIcon(Rect(94, 4, 34, 34), np.zeros((34, 34, 4), np.uint8)),)
    scanner._frame, scanner._origin = np.full((400, 640, 4), 30, np.uint8), Rect(0, 0, 640, 400)
    views = {bool(v.icons): v for v in scanner.snapshot()}
    assert views[True].weight is None and views[True].serif is None
    assert views[False].weight == 1.0 and views[False].serif == 1.0


def test_bullet_row_counts_as_latin():
    from dichtat.core.inline_icons import _is_latin

    assert _is_latin("• Discovery")
    assert _is_latin("Yu—Gi—Oh! TCG")
    assert not _is_latin("アイテム • 回復")


def test_a_line_that_lost_its_icon_is_read_again_in_full(monkeypatch) -> None:  # noqa: ANN001
    """Laptop 31/12: "• Main Deck" bỏ dấu chấm, lần quét sau cắt mất chữ M ("ain Deck")."""
    whole, cut = Rect(200, 47, 160, 28), Rect(223, 47, 137, 28)
    crops: list[tuple[int, int]] = []

    class Ocr:
        name = "giả"

        def recognize(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:  # noqa: ARG002
            crops.append(image.shape[:2])
            if image.shape[1] == 640:
                return [OcrLine("• Main Deck", whole)]
            return [OcrLine("• Main Deck", Rect(0, 0, whole.w, whole.h))]

    def without_bullet(lines, _frame, _read):  # noqa: ANN001, ANN202
        return [OcrLine("Main Deck", Rect(ln.rect.x + 23, ln.rect.y, 137, 28)) for ln in lines]

    monkeypatch.setattr("dichtat.core.pipeline.join_icons", without_bullet)
    pipeline = ScreenPipeline(Ocr(), ocr_lang="en")
    at = Rect(0, 0, 640, 120)
    pipeline.scan(_frame(None), at)
    (region,) = pipeline.tracker.regions()
    assert (region.source_text, region.rect) == ("Main Deck", cut)

    inside = Rect(240, 50, 10, 10)
    (area,) = pipeline._expand_to_known_regions([inside], at, 640, 120)
    assert area == whole
    far = Rect(500, 0, 10, 10)
    assert pipeline._expand_to_known_regions([far], at, 640, 120) == [far]

    pipeline.reset()
    assert pipeline._whole == []
