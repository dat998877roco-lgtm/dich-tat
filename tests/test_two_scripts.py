"""Phụ đề hai thứ tiếng: chỉ nửa thuộc tiếng đang đọc được đem dịch, hai dòng là một đoạn."""

import pytest

from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect
from dichtat.core.page_layout import text_units
from dichtat.core.tracker import RegionTracker
from dichtat.core.two_scripts import own_half, script_of


def _stack(*rows, size=30, gap=8, centre=640):
    """Các dòng canh giữa, xếp từ trên xuống. rows: chữ, hoặc (chữ, cỡ)."""
    out, y = [], 900
    for row in rows:
        text, h = row if isinstance(row, tuple) else (row, size)
        w = round(text_units(text) * h)
        out.append(OcrLine(text, Rect(centre - w // 2, y, w, h)))
        y += h + gap
    return out


def _group(lines, lang):
    return group_lines(lines, lang=lang, ink=lambda ln: (255, 255, 255))


@pytest.mark.parametrize(
    ("lang", "own", "other"),
    [
        ("zh", "你带来我要的东西了吗？", "Did you bring what I asked for?"),
        ("en", "Did you bring what I asked for?", "你带来我要的东西了吗？"),
        ("ja", "頼んだものは持ってきたか？", "Did you bring what I asked for?"),
        ("ja", "動くな、まだ外にいる。", "别动，他们还在外面。"),
        ("zh", "别动，他们还在外面。", "動くな、まだ外にいる。"),
        ("ko", "다시 만날 줄은 몰랐어.", "I never thought we would meet again."),
    ],
)
@pytest.mark.parametrize("own_first", [True, False])
@pytest.mark.parametrize("other_size", [30, 20])
def test_one_block_with_only_the_half_being_read(lang, own, other, own_first, other_size):
    rows = [(own, 30), (other, other_size)]
    lines = _stack(*(rows if own_first else rows[::-1]))
    (block,) = _group(lines, lang)
    assert block.text == own
    assert block.rect == lines[0].rect.union(lines[1].rect)
    assert [ln.text for ln in block.read] == [own]


def test_halves_of_several_lines():
    lines = _stack(
        "如果你真的相信我，就把钥匙留在桌上，",
        "然后马上离开这座城市。",
        "If you really trust me, leave the key on the table",
        "and get out of this city right away.",
    )
    (block,) = _group(lines, "zh")
    assert block.text == "如果你真的相信我，就把钥匙留在桌上，然后马上离开这座城市。"


@pytest.mark.parametrize(
    ("lang", "rows"),
    [
        ("zh", ["继续上次游戏", "Discord"]),  # tên ứng dụng, không phải bản dịch
        ("zh", ["击败敌人二十名", "Level 5 required to enter"]),  # dài tương xứng
        ("zh", ["攻击力提高 24 点", "Requires character level 20"]),  # số khác nhau
        ("zh", ["他在骗你。", "I " + "really " * 12 + "mean it."]),
        ("ja", ["東京都立図書館前", "停留所はこの先を右です"]),  # đều là tiếng Nhật
        ("zh", ["你带来我要的东西了吗？", "2024"]),
    ],
)
def test_not_the_same_sentence(lang, rows):
    lines = _stack(*rows)
    if rows[1].startswith("Level 5"):
        lines[1] = OcrLine(lines[1].text, Rect(40, lines[1].rect.y, 300, 30))  # không thẳng lề
    assert own_half(lines, lang) is None


def test_chinese_sentence_with_an_english_name_inside():
    lines = _stack("请先打开 Windows Media Player", "然后再点击右上角的设置按钮。")
    (block,) = _group(lines, "zh")
    assert block.read == ()
    assert "Windows Media Player" in block.text and "设置" in block.text


@pytest.mark.parametrize(
    ("text", "script"),
    [
        ("打开 Windows", "han"),
        ("設定を変える", "kana"),
        ("설정 OK", "hangul"),
        ("Không sao đâu", "latin"),
        ("12:30", None),
        ("The word 道 means way", "latin"),
    ],
)
def test_script_of(text, script):
    assert script_of(text) == script


def test_misread_letters_in_the_other_half_do_not_translate_again():
    tracker = RegionTracker()
    first = _stack("你带来我要的东西了吗？", "Did you bring what I asked for?")
    again = _stack("你带来我要的东西了吗？", "Did you brlng what l asked f0r?")
    tracker.update(_group(first, "zh"))
    (region,) = tracker.regions()
    version = region.version
    for _ in range(3):
        tracker.update(_group(again, "zh"))
    (region,) = tracker.regions()
    assert region.version == version
    assert region.source_text == "你带来我要的东西了吗？"
