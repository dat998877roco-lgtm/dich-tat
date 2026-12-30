"""Menu, nhật ký nhặt đồ trong game tách từng mục; câu thoại ngắt dòng vẫn là một câu."""

from __future__ import annotations

import pytest

from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect
from dichtat.core.page_layout import text_units

SIZE = 26


def _blocks(texts: list[str], step: float = 1.4, lang: str | None = None, **kw) -> list[str]:
    lines = [
        OcrLine(t, Rect(300, round(200 + i * step * SIZE), round(text_units(t) * SIZE), 36))
        for i, t in enumerate(texts)
    ]
    kw.setdefault("ink", lambda ln: (255, 255, 255))  # noqa: ARG005
    return [b.text for b in group_lines(lines, lang=lang, **kw)]


@pytest.mark.parametrize(
    "items",
    [
        ["获得治疗草药", "获得生锈的钥匙"],
        ["获得狼牙", "等级提升"],
        ["薬草を手に入れた", "錆びた鍵を手に入れた"],
        ["약초를 획득했습니다", "녹슨 열쇠를 획득했습니다"],
        ["Obtained Healing Herb", "Obtained Rusty Key"],
        ["はじめから", "つづきから", "設定", "ゲーム終了"],
        ["New Game", "Load Game", "Settings", "Quit"],
        ["Attack 120", "Defense 85", "Speed 40"],
        ["好的，我来帮你。", "现在不行。", "你是谁？"],
    ],
)
def test_items_are_separate(items):
    assert _blocks(items) == items


@pytest.mark.parametrize(
    "lines",
    [
        ["旧桥去年冬天塌了，", "我们得另找一条路过去。"],
        ["この先の洞窟には", "恐ろしい魔物が", "住んでいるという。"],
        ["앞쪽 동굴에는", "무서운 괴물이", "살고 있대."],
        ["Tell Master Hiro that the", "Dragon Temple has fallen."],
        ["I never said", "that you could take the sword with you."],
        ["NOBODY HAS RETURNED", "FROM THE SILENT", "FOR"],  # chữ hoa, đang hiện dần
        ["今晚我们可以在村里", "休息，天亮之前再出", "发"],
    ],
)
def test_wrapped_sentences_stay_whole(lines):
    assert len(_blocks(lines)) == 1


def test_widely_spaced_lines_are_items():
    menu = ["대장장이와 대화하기", "낡은 다리를 고치기"]
    assert len(_blocks(menu, step=1.4)) == 1  # sát nhau, không có dấu hiệu nào: để nguyên
    assert _blocks(menu, step=2.3) == menu


def test_only_for_games():
    pick = ["获得治疗草药", "获得生锈的钥匙"]
    assert len(_blocks(pick, ink=None)) == 1
    assert len(_blocks(pick, reading=True)) == 1


def _at(*lines: tuple[str, int, int, int, int]) -> list[str]:
    ocr = [OcrLine(t, Rect(x, y, w, h)) for t, x, y, w, h in lines]
    blocks = group_lines(ocr, lang="en", ink=lambda ln: (255, 255, 255))  # noqa: ARG005
    return [b.text for b in blocks]


@pytest.mark.parametrize(
    "lines",
    [
        # Vị trí đo trong game thật (Master Duel, 25/12): nhãn nút ngắt dòng, căn giữa.
        [("CARD", 1071, 863, 80, 21), ("DECODER", 1042, 895, 138, 22)],
        [("CARP", 1071, 863, 80, 21), ("OFcoDER", 1042, 895, 138, 22)],
        [("Cannot", 276, 882, 64, 15), ("Dismantle", 264, 905, 89, 14)],
        [("Dark", 278, 698, 38, 14), ("Idier", 264, 717, 33, 14)],
        [
            ('Extended art cards are here! "Magician of Dark', 299, 698, 379, 17),
            ('Chaos — Black Chaos" "Black Luster Soldier', 299, 717, 359, 14),
            ('Soldier of Light and Darkness"', 299, 736, 242, 17),
        ],
    ],
)
def test_button_labels_and_notices_stay_whole(lines):
    assert len(_at(*lines)) == 1


def test_centred_menu_is_still_a_list():
    menu = [
        ("New Game", 460, 300, 120, 24),
        ("Load Game", 455, 336, 130, 24),
        ("Settings", 470, 372, 100, 24),
        ("Quit", 495, 408, 50, 24),
    ]
    assert _at(*menu) == [t for t, *_ in menu]


def _tooltip(texts, lang="en", x=60, step=30, size=20):
    """Ô mô tả món đồ: các dòng thẳng lề, cùng cỡ, cùng màu."""
    lines = []
    for i, text in enumerate(texts):
        w = round(text_units(text) * size)
        lines.append(OcrLine(text, Rect(x, 100 + i * step, w, 22), 0.99, lang))
    return [b.text for b in group_lines(lines, lang=lang, ink=lambda ln: (240, 240, 240))]


def test_tooltip_name_description_and_stats_are_apart():
    assert _tooltip(
        [
            "Moonlit Dagger",
            "Rare",
            "A thin blade forged under a",
            "full moon. Strikes from behind",
            "deal double damage.",
            "Attack +24",
            "Critical rate +8%",
            "Requires level 20",
        ]
    ) == [
        "Moonlit Dagger",
        "Rare",
        "A thin blade forged under a full moon. Strikes from behind deal double damage.",
        "Attack +24",
        "Critical rate +8%",
        "Requires level 20",
    ]
    assert _tooltip(
        [
            "月光匕首",
            "稀有",
            "在满月之下锻造的薄刃，从背后攻击",
            "时造成双倍伤害。",
            "攻击力 +24",
            "暴击率 +8%",
        ],
        "zh",
    ) == [
        "月光匕首",
        "稀有",
        "在满月之下锻造的薄刃，从背后攻击时造成双倍伤害。",
        "攻击力 +24",
        "暴击率 +8%",
    ]


def test_quest_steps_with_progress():
    texts = ["Find the broken wagon 0/1", "Collect scattered goods 3/8", "Return to the merchant"]
    assert _tooltip(texts) == texts
    assert _tooltip(["与磨坊主交谈", "击败老鼠 5/12"], "zh") == ["与磨坊主交谈", "击败老鼠 5/12"]


def test_column_of_values_is_not_a_sentence():
    texts = ["128", "64", "12%", "+5", "2,400"]
    assert _tooltip(texts) == texts


def test_settings_with_the_value_on():
    texts = ["Resolution 1920 x 1080", "Subtitles On", "Difficulty Hard"]
    assert _tooltip(texts) == texts


@pytest.mark.parametrize(
    ("lang", "texts"),
    [
        (
            "en",
            ["Fire spells cast with this staff", "cost less mana and deal more", "damage by 20%"],
        ),
        ("en", ["Raises your attack power by", "+24 for a short time after a kill."]),
        ("en", ["I was there in the winter of", "1984 when it happened"]),
        ("ja", ["背後から攻撃すると敵の防御力を", "20%", "下げる短剣。"]),
        ("zh", ["使用后立即恢复生命值，并且使攻击力提高", "20%"]),
        ("ko", ["뒤에서 공격하면 적의 방어력을", "20% 낮추는 단검이다."]),
    ],
)
def test_numbers_inside_a_sentence_do_not_cut_it(lang, texts):
    assert len(_tooltip(texts, lang)) == 1


def test_first_line_cut_early_by_a_long_word():
    texts = ["You met", "Bartholomew-Featherstonehaugh", "at the harbor last night."]
    assert len(_tooltip(texts)) == 1


def test_settings_rows_with_a_choice_at_the_end():
    texts = ["글자 속도 빠름", "자동 저장 사용", "조준 보정 끄기", "창 모드 전체 화면"]
    assert _tooltip(texts, "ko") == texts


def test_rows_with_a_wide_gap_between_name_and_value():
    rows = [("Window", "Borderless view"), ("Language", "English only"), ("Voice", "Japanese dub")]
    lines = []
    for i, (name, value) in enumerate(rows):
        y, w = 100 + i * 30, round(text_units(name) * 20)
        lines.append(OcrLine(name, Rect(60, y, w, 22), 0.99, "en"))
        x = 60 + w + 24
        lines.append(OcrLine(value, Rect(x, y, round(text_units(value) * 20), 22), 0.99, "en"))
    blocks = group_lines(lines, lang="en", ink=lambda ln: (240, 240, 240))
    assert [b.text for b in blocks] == [f"{a} {b}" for a, b in rows]


def _centred(texts: list[str], step: float) -> list[str]:
    widths = [round(text_units(t) * SIZE) for t in texts]
    lines = [
        OcrLine(t, Rect(300 + (max(widths) - w) // 2, round(200 + i * step * SIZE), w, SIZE))
        for i, (t, w) in enumerate(zip(texts, widths, strict=True))
    ]
    return [b.text for b in group_lines(lines, ink=lambda ln: (255, 255, 255))]  # noqa: ARG005


@pytest.mark.parametrize(
    "items",
    [
        ["Resume", "Settings", "Main Menu"],
        ["START", "OPTIONS", "EXIT"],
        ["Items", "Skills"],
        ["つづきから", "オプション", "終了"],
        ["저장", "불러오기", "종료"],
        ["开始游戏", "选项", "退出游戏"],
    ],
)
def test_centred_menu_of_known_words_is_split(items):
    assert _centred(items, 1.5) == items


@pytest.mark.parametrize("label", [["New", "Game"], ["Item", "Shop"], ["Event", "Quests"]])
def test_tight_centred_label_stays_whole(label):
    assert _centred(label, 1.2) == [" ".join(label)]
