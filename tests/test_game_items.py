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
    # Không đo được màu: dòng đầu còn trống hơn nửa mà câu đã xuống dòng, nên nó là một cái tên.
    assert _texts(lines, {"老商人": None}) == ["老商人", "你终于来了，我等了很久。"]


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


def test_status_value_under_its_label_stands_alone():
    """Laptop 25/12, Master Duel vết B khung f000119: Windows OCR trả 'Currently Set' (1175,128,
    133x20) và 'Not Set' (1176,158,74x16), cùng màu. App gom thành 'Currently Set Not Set'."""
    label = OcrLine("Currently Set", Rect(1175, 128, 133, 20))
    value = OcrLine("Not Set", Rect(1176, 158, 74, 16))
    next_label = OcrLine("Deck Name", Rect(1175, 186, 110, 20))
    assert _texts([label, value, next_label], {}) == ["Currently Set", "Not Set", "Deck Name"]
    for word in ("ON", "Off", "None", "Locked"):
        assert _texts([_line("Auto-Skip", 100, 90), _line(word, 126, 40)], {}) == [
            "Auto-Skip",
            word,
        ]
    # Dòng cuối của câu bị ngắt (chữ thường, có dấu câu) vẫn dính với câu.
    wrapped = [_line("Remember to turn the light", 100, 240), _line("on.", 126, 30)]
    assert len(_texts(wrapped, {})) == 1


def test_line_ink_reads_text_colour_and_gives_up_on_faint_text():
    frame = np.full((60, 200, 4), 30, np.uint8)
    frame[20:40, 10:190:6, :3] = GOLD
    frame[20:40, 11:190:6, :3] = GOLD
    assert line_ink(frame, Rect(8, 16, 184, 28)) == GOLD
    faint = np.full((60, 200, 3), 30, np.uint8)
    faint[20:40, 10:190:6] = 60
    assert line_ink(faint, Rect(8, 16, 184, 28)) is None
    assert line_ink(frame, Rect(300, 16, 50, 20)) is None
