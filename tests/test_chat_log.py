"""Khung chat trong game: mỗi tin nhắn là một đoạn (core/chat_log.py)."""

import pytest

from dichtat.core.chat_log import message_head
from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect


def _white(line):
    return (240, 240, 240)


def _chat(texts, lang="en", x=40, step=26, h=18, ink=_white, wide=9):
    """Khung chat: mỗi phần tử một dòng, chữ Hán, Kana, Hangul rộng gấp đôi chữ Latin."""
    lines = []
    for i, text in enumerate(texts):
        w = sum(2 * wide if ord(ch) > 0x2E80 else wide for ch in text)
        lines.append(OcrLine(text, Rect(x, 100 + i * step, w, h), 0.99, lang))
    return [b.text for b in group_lines(lines, lang=lang, ink=ink)]


@pytest.mark.parametrize(
    ("text", "head"),
    [
        ("[Team] Kira: hi", "[Team] Kira:"),
        ("World] Kira: hi", "World] Kira:"),  # OCR bỏ sót ngoặc mở
        ("(All) Kira (Ahri): hi", "(All) Kira (Ahri):"),
        ("[21:05] Kira: hi", "[21:05] Kira:"),
        ("[21:05][Team] Kira: hi", "[21:05][Team] Kira:"),
        ("<Kira> hi", "<Kira> "),
        ("Old Tom: hi", "Old Tom:"),
        ("【队伍】小明：来", "【队伍】小明："),
        ("하늘 : 안녕", "하늘 :"),
        ("Kira says hi", None),
        ("see http://a.com now", None),
        ("(from the dead) he rose", None),
        ("He said that the king: no", None),
        ("Kira:", None),
        ("", None),
    ],
)
def test_message_head(text, head):
    assert message_head(text) == head


@pytest.mark.parametrize(
    ("lang", "texts"),
    [
        ("en", ["[Team] Kira: need healer", "[Team] Old Tom: ok", "[All] Zed: good game"]),
        ("en", ["Kira: anyone selling iron ore", "Mira: brb", "Kira: thanks"]),
        ("en", ["<Kira> need healer", "<Zed> ok", "<Kira> thanks"]),
        ("en", ["21:05 Kira need healer", "21:06 Zed ok", "21:06 Kira thanks"]),
        ("ja", ["[全体]黒猫：回復お願いします", "[全体]ユウキ：了解", "[全体]さくら：草"]),
        ("ko", ["[파티] 하늘: 힐러 구합니다", "[파티] 민수: 고마워요", "[길드] 별빛: 어디예요?"]),
        ("zh", ["小明：来个奶妈", "夜色：谢谢大家", "小明：好的"]),
    ],
)
def test_each_message_is_its_own_block(lang, texts):
    assert _chat(texts, lang) == texts


def test_long_message_keeps_its_second_line():
    texts = [
        "[Team] Kira: need healer for the last",
        "boss",
        "[Team] Zed: ok",
        "[Team] Mira: stop pushing alone, they",
        "have three people near the river",
    ]
    assert _chat(texts) == [
        "[Team] Kira: need healer for the last boss",
        "[Team] Zed: ok",
        "[Team] Mira: stop pushing alone, they have three people near the river",
    ]


def test_name_in_another_colour_does_not_cut_the_message():
    def ink(line):
        return (90, 200, 90) if ":" in line.text else (240, 240, 240)

    texts = ["Kira: stop pushing alone, they have", "three people near the river", "Zed: ok"]
    assert _chat(texts, ink=ink) == [" ".join(texts[:2]), texts[2]]


def test_system_notice_without_a_name_stands_alone():
    texts = [
        "Kira: ok",
        "Mira has joined the party",
        "Zed: who wants to do the swamp quest now",
        "Kira: me",
    ]
    assert _chat(texts) == texts


def test_line_that_starts_with_the_widened_dash():
    # Khung của dòng mở đầu bằng "一" được bộ đọc nới sang trái.
    lines = [
        OcrLine("[队伍]阿宝：右边草丛里藏着三个人小心", Rect(40, 100, 340, 18), 0.99, "zh"),
        OcrLine("一点不要单独过去", Rect(26, 126, 158, 18), 0.99, "zh"),
        OcrLine("[队伍]小明：好的", Rect(40, 152, 150, 18), 0.99, "zh"),
    ]
    blocks = group_lines(lines, lang="zh", ink=_white)
    assert [len(b.lines) for b in blocks] == [2, 1]


def test_one_named_line_is_still_dialogue():
    texts = ["Aria: You came back. I waited", "for you at the old bridge."]
    assert _chat(texts) == [" ".join(texts)]


def test_two_chat_boxes_side_by_side():
    left = [
        OcrLine(t, Rect(40, 100 + 26 * i, 160, 18)) for i, t in enumerate(["Kira: a b", "Zed: c"])
    ]
    right = [
        OcrLine(t, Rect(640, 100 + 26 * i, 160, 18)) for i, t in enumerate(["Mira: d", "Tom: e"])
    ]
    texts = {b.text for b in group_lines([*left, *right], lang="en", ink=_white)}
    assert texts == {"Kira: a b", "Zed: c", "Mira: d", "Tom: e"}


def test_reading_mode_is_unchanged():
    lines = [
        OcrLine("Note: the ferry leaves at noon and", Rect(40, 100, 330, 18)),
        OcrLine("then: nothing until the evening.", Rect(40, 126, 300, 18)),
    ]
    assert len(group_lines(lines, lang="en", reading=True)) == 1
