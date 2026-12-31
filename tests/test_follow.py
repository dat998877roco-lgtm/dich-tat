"""Bản dịch trong game bám theo chữ vừa dời chỗ (core/follow.py)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from dichtat.app.window_mode import MOVING_HOLD_S, MOVING_TICK_S, WindowScanner
from dichtat.core.follow import altered, find, find_all, take_look, to_gray
from dichtat.core.models import OcrLine, Rect, TextBlock
from dichtat.core.pipeline import ScreenPipeline

SIZE = (500, 800)


def screen(*texts: tuple[str, int, int], shade: int = 30) -> np.ndarray:
    img = np.full((*SIZE, 3), shade, np.uint8)
    for text, x, y in texts:
        cv2.putText(img, text, (x, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2)
    return img


def box(text: str, x: int, y: int) -> Rect:
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    return Rect(x - 2, y + 24 - h - 2, w + 4, h + 10)


def look_for(text: str, x: int, y: int):
    return take_look(to_gray(screen((text, x, y))), box(text, x, y), text)


@pytest.mark.parametrize("step", [(0, -64), (37, 0), (-150, 121), (3, -7)])
def test_finds_moved_text(step):
    dx, dy = step
    look = look_for("Track the white stag", 200, 200)
    after = to_gray(screen(("Track the white stag", 200 + dx, 200 + dy), ("Win a duel", 40, 420)))
    assert find(look, after, box("Track the white stag", 200, 200))[1:] == step


@pytest.mark.parametrize(
    "others",
    [
        [],
        [("Brew a healing potion", 200, 150)],
        [("Potion x3", 200, 130), ("Potion x3", 200, 270)],  # hai chỗ như nhau: không đoán
        [("Potion x3", 200, 460)],  # quá xa
    ],
)
def test_does_not_guess(others):
    look = look_for("Potion x3", 200, 200)
    assert find(look, to_gray(screen(*others)), box("Potion x3", 200, 200)) is None


def test_nothing_to_look_for():
    flat = to_gray(screen())
    assert take_look(flat, Rect(100, 100, 200, 30)) is None  # không có nét
    assert take_look(flat, Rect(-5, 100, 200, 30)) is None  # vắt qua mép
    assert find_all({}, flat, [(1, Rect(100, 100, 200, 30))]) == {}


def test_twin_lines_follow_their_group():
    """Hai dòng giống hệt nhau: độ dời của dòng khác trong cùng danh sách cho biết dòng nào."""
    rows = [("Obtained a wolf fang", 100, 150), ("Rusty key", 100, 210), ("Rusty key", 100, 270)]
    before, after = (to_gray(screen(*[(t, x, y - d) for t, x, y in rows])) for d in (0, 60))
    spots = [(i, box(*row)) for i, row in enumerate(rows)]
    looks = {i: take_look(before, rect) for i, rect in spots}
    assert find_all(looks, after, spots) == {0: (0, -60), 1: (0, -60), 2: (0, -60)}


def test_numbered_line_only_moves_with_others():
    looks = {1: look_for("Potion x3", 100, 150), 2: look_for("Healing herb", 100, 210)}
    spots = [(1, box("Potion x3", 100, 150)), (2, box("Healing herb", 100, 210))]
    alone = to_gray(screen(("Potion x5", 100, 190)))
    assert find_all(looks, alone, spots) == {}
    both = to_gray(screen(("Potion x3", 100, 190), ("Healing herb", 100, 250)))
    assert find_all(looks, both, spots) == {1: (0, 40), 2: (0, 40)}


def test_two_lines_never_share_one_place():
    """ "Potion x3" cuộn mất, "Potion x5" còn: chỗ đó là của "Potion x5"."""
    rows = [("Potion x3", 100, 150), ("Potion x5", 100, 210), ("Healing herb", 100, 270)]
    looks = {i: look_for(*row) for i, row in enumerate(rows)}
    spots = [(i, box(*row)) for i, row in enumerate(rows)]
    after = to_gray(screen(("Potion x5", 100, 130), ("Healing herb", 100, 190)))
    assert find_all(looks, after, spots) == {1: (0, -80), 2: (0, -80)}


class ScriptedOcr:
    def __init__(self) -> None:
        self.rows: list[tuple[str, int, int]] = []

    def recognize(self, image, lang=None):  # noqa: ANN001, ANN201, ARG002
        # Ảnh cắt là một phần của khung hình: tính ra chỗ cắt để trả về đúng các dòng nằm trong đó.
        whole = image if image.base is None else image.base
        start = image.__array_interface__["data"][0] - whole.__array_interface__["data"][0]
        top, left = start // image.strides[0], start % image.strides[0] // image.strides[1]
        part = Rect(left, top, image.shape[1], image.shape[0])
        lines = [(t, box(t, x, y)) for t, x, y in self.rows]
        return [
            OcrLine(t, r.offset(-left, -top), 1.0, "en") for t, r in lines if r.intersection(part)
        ]


def pipeline_with(rows, **kwargs) -> tuple[ScreenPipeline, Rect]:
    ocr = ScriptedOcr()
    ocr.rows = rows
    pipe = ScreenPipeline(ocr, ocr_lang="en", **kwargs)
    pipe.follow_moves = True
    origin = Rect(1000, 50, SIZE[1], SIZE[0])
    pipe.scan(screen(*rows), origin)
    return pipe, origin


ROWS = [("Repair the broken bridge", 60, 200), ("Light the northern beacon", 60, 300)]


def test_quick_check_moves_regions_with_their_text():
    pipe, origin = pipeline_with(ROWS)
    before = {r.region_id: r.rect for r in pipe.tracker.regions()}
    assert len(before) == 2
    gone = pipe.quick_check(screen(*[(t, x, y - 70) for t, x, y in ROWS]), origin)
    assert gone == [] and set(pipe.followed) == set(before)
    assert {r.region_id: r.rect for r in pipe.tracker.regions()} == {
        rid: rect.offset(0, -70) for rid, rect in before.items()
    }
    # Chỗ cũ có thể đã là dòng mới lộ ra: lần quét tới phải đọc lại.
    assert any(f.intersection(box(*ROWS[1])) for f in pipe._force)
    # Đứng yên ở chỗ mới: không còn gì để dời.
    pipe.quick_check(screen(*[(t, x, y - 70) for t, x, y in ROWS]), origin)
    assert pipe.followed == []


def test_quick_check_removes_text_that_left():
    pipe, origin = pipeline_with(ROWS)
    gone = pipe.quick_check(screen(("Repair the broken bridge", 60, 130)), origin)
    assert len(gone) == 1 and len(pipe.followed) == 1
    assert [r.source_text for r in pipe.tracker.regions()] == ["Repair the broken bridge"]


def test_web_reading_keeps_its_own_way():
    pipe, origin = pipeline_with(ROWS, follow_scroll=True)
    pipe.quick_check(screen(("Repair the broken bridge", 160, 130)), origin)
    assert pipe.followed == [] and not pipe._looks


def test_reset_forgets_looks():
    pipe, _ = pipeline_with(ROWS)
    assert pipe._looks
    pipe.reset()
    assert not pipe._looks and pipe.followed == []


def test_full_scan_follows_too_and_drops_a_wrong_move():
    pipe, origin = pipeline_with(ROWS)
    moved = [(t, x, y - 70) for t, x, y in ROWS]
    pipe._ocr.rows = moved
    result = pipe.scan(screen(*moved), origin)
    assert result.segments == [] and result.removed == () and len(pipe.followed) == 2
    # OCR đọc chỗ mới không ra chữ của vùng: dời nhầm, bỏ vùng.
    again = [(t, x, y - 140) for t, x, y in ROWS]
    pipe._ocr.rows = []
    result = pipe.scan(screen(*again), origin)
    assert len(result.removed) == 2 and pipe.tracker.regions() == []


def test_full_scan_does_not_count_as_a_quick_look():
    pipe, origin = pipeline_with(ROWS)
    pipe._low_ncc = {1: 1}
    pipe._follow_lost(screen(*ROWS), origin)
    assert pipe._low_ncc == {1: 1}


def scanner_at(now: list[float]) -> WindowScanner:
    return WindowScanner(
        lambda _: None, lambda _: None, lambda: None, settle_s=0.5, clock=lambda: now[0]
    )


def test_looks_more_often_while_text_moves(qapp):
    scanner = scanner_at([10.0])
    assert scanner._tick(0.25, 10.0) == 0.25
    scanner._followed_t = 9.8
    assert scanner._tick(0.25, 10.0) == MOVING_TICK_S
    assert scanner._tick(0.25, 11.0) == 0.25


def test_lines_scrolling_in_are_sent_together(qapp):
    """Dòng đầu vừa đứng yên, dòng sau còn đang lộ ra: đợi nhau, nhưng không đợi mãi."""
    scanner = scanner_at([10.0])
    blocks = [TextBlock((), Rect(0, 0, 200, 30), "Find the lost key before the gate closes")]
    blocks.append(
        TextBlock((), Rect(0, 200, 200, 30), "Close the gate behind you and light the fire")
    )
    scanner._tracker.update(blocks, scanned_areas=[Rect(0, 0, 400, 400)])
    first, second = (r.region_id for r in scanner._tracker.regions())
    scanner._settle = {first: (1, 9.4), second: (1, 9.8)}
    assert {rid for rid, _ in scanner._ready_segments(10.0)[1]} == {first}
    scanner._followed_t = 9.8
    _, settled, due = scanner._ready_segments(10.0)
    assert settled == set() and due == pytest.approx(10.3)
    assert len(scanner._ready_segments(10.3)[1]) == 2
    scanner._settle[first] = (1, 10.0 - MOVING_HOLD_S)
    assert {rid for rid, _ in scanner._ready_segments(10.0)[1]} == {first}


def test_small_shift_keeps_the_box_still():
    pipe, origin = pipeline_with(ROWS)
    before = [r.rect for r in pipe.tracker.regions()]
    ids = [r.region_id for r in pipe.tracker.regions()]
    pipe._follow_moved(screen(*[(t, x + 2, y) for t, x, y in ROWS]), origin, ids)
    assert pipe.followed == [] and [r.rect for r in pipe.tracker.regions()] == before
    # Trôi chậm: độ lệch tính từ khung nên cộng dồn, đủ xa thì khung theo.
    pipe._follow_moved(screen(*[(t, x + 6, y) for t, x, y in ROWS]), origin, ids)
    assert pipe.followed == ids
    assert [r.rect.x for r in pipe.tracker.regions()] == [r.x + 6 for r in before]


def zoomed_screen(text: str, x: int, y: int, zoom: float) -> np.ndarray:
    """Chữ phồng to quanh tâm khung của nó."""
    rect = box(text, x, y)
    middle = (rect.x + rect.w / 2, rect.y + rect.h / 2)
    turn = cv2.getRotationMatrix2D(middle, 0, zoom)
    frame = screen((text, x, y))
    return cv2.warpAffine(frame, turn, SIZE[::-1], borderMode=cv2.BORDER_REPLICATE)


@pytest.mark.parametrize("zoom", [0.95, 1.03, 1.06])
def test_pulsing_button_keeps_its_place(zoom):
    text, x, y = "Ranked tournament", 200, 200
    looks = {1: look_for(text, x, y)}
    steps = find_all(looks, to_gray(zoomed_screen(text, x, y, zoom)), [(1, box(text, x, y))])
    assert max(map(abs, steps[1])) <= 2
    other = to_gray(zoomed_screen("Ranked tradements", x, y, zoom))
    assert find_all(looks, other, [(1, box(text, x, y))]) == {}


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("Sound: On", "Sound: Off"),
        ("Volume 50", "Volume 60"),
        ("Wolves 3/10", "Wolves 4/10"),
        ("Save Game", "Load Game"),
        ("Buy card", "Buy cards"),
    ],
)
def test_part_of_a_line_changed_in_place(before, after):
    look, rect = look_for(before, 200, 200), box(before, 200, 200)
    assert altered(look, to_gray(screen((after, 200, 200))), rect)
    assert not altered(look, to_gray(screen((before, 200, 200))), rect)
    dimmed = (screen((before, 200, 200)) * 0.6).astype(np.uint8)
    assert not altered(look, to_gray(dimmed), rect)


def test_line_changed_in_place_is_read_again():
    now = [0.0]
    pipe, origin = pipeline_with([("Volume 50", 60, 200)])
    pipe.clock = lambda: now[0]
    calls = []
    read = pipe._ocr.recognize
    pipe._ocr.recognize = lambda image, lang=None: calls.append(1) or read(image, lang)
    pipe._diff_threshold = 1e9  # cả ô chỉ đổi rất ít: phép so độ sáng không thấy
    pipe._ocr.rows = [("Volume 60", 60, 200)]
    for _ in range(3):
        now[0] += 0.5
        pipe.scan(screen(("Volume 60", 60, 200)), origin)
    assert [r.source_text for r in pipe.tracker.regions()] == ["Volume 60"]
    # Trông khác mà đọc ra vẫn chữ cũ: không đọc đi đọc lại mỗi lần quét.
    pipe._ocr.recognize = lambda image, lang=None: calls.append(1) or []
    calls.clear()
    for _ in range(20):
        now[0] += 0.5
        pipe.scan(screen(("Volume 80", 60, 200)), origin)
    assert 1 <= len(calls) <= 4


def test_following_is_off_until_it_passes_on_real_games():
    pipe, origin = pipeline_with(ROWS)
    pipe.follow_moves = False
    ids = [r.region_id for r in pipe.tracker.regions()]
    before = [r.rect for r in pipe.tracker.regions()]
    moved = screen(*[(t, x + 40, y) for t, x, y in ROWS])
    assert pipe._follow_moved(moved, origin, ids) == [] and pipe.followed == []
    pipe._follow_lost(moved, origin)
    assert [r.rect for r in pipe.tracker.regions()] == before
    assert ScreenPipeline(ScriptedOcr(), ocr_lang="en").follow_moves is False
