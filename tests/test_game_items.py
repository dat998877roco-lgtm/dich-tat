"""Chế độ game: tên người nói, tên món đồ không dính vào lời thoại, mô tả bên dưới."""

from __future__ import annotations

import numpy as np

from dichtat.core.grouping import group_lines, line_ink
from dichtat.core.models import OcrLine, Rect

WHITE, GOLD = (255, 255, 255), (74, 210, 255)  # B, G, R


def _line(text: str, y: int, w: int, h: int = 18) -> OcrLine:
    return OcrLine(text, Rect(100, y, w, h))


def _texts(lines: list[OcrLine], colors: dict[str, tuple[int, int, int] | None]) -> list[str]:
    return [b.text for b in group_lines(lines, ink=lambda ln: colors.get(ln.text, WHITE))]


def test_speaker_name_in_another_colour_is_its_own_block():
    lines = [
        _line("老商人", 100, 60),
        _line("你终于来了，我等了", 126, 180),
        _line("很久。", 152, 60),
    ]
    assert _texts(lines, {"老商人": GOLD}) == ["老商人", "你终于来了，我等了很久。"]
    assert len(_texts(lines, {"老商人": None})) == 1  # không đo được màu: như cũ


def test_labels_and_plain_latin_names():
    body = _line("You came back after all these years.", 126, 330)
    for name in ("【ユキ】", "???", "Captain Roe:", "Old Merchant"):
        assert _texts([_line(name, 100, 100), body], {}) == [name, body.text]


def test_bigger_title_above_the_description():
    title, body = (
        _line("竜の盾", 100, 90, 28),
        _line("このカードは戦闘では破壊されない。", 134, 306),
    )
    assert _texts([title, body], {}) == [title.text, body.text]


def test_dialogue_broken_by_hand_stays_whole():
    lines = [
        _line("I never said", 100, 110),
        _line("that you could take the sword with you.", 126, 350),
    ]
    assert len(_texts(lines, {})) == 1


def test_line_ink_reads_text_colour_and_gives_up_on_faint_text():
    frame = np.full((60, 200, 4), 30, np.uint8)
    frame[20:40, 10:190:6, :3] = GOLD
    frame[20:40, 11:190:6, :3] = GOLD
    assert line_ink(frame, Rect(8, 16, 184, 28)) == GOLD
    faint = np.full((60, 200, 3), 30, np.uint8)
    faint[20:40, 10:190:6] = 60
    assert line_ink(faint, Rect(8, 16, 184, 28)) is None
    assert line_ink(frame, Rect(300, 16, 50, 20)) is None
