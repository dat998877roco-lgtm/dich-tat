"""Tên riêng tiếng Trung, tiếng Nhật bị nghe sai, viết lại theo từ điển hồ sơ."""

from __future__ import annotations

import pytest

from dichtat.context.heard_names_cjk import HeardHanNames, HeardKanaNames, kana_key
from dichtat.core.models import TranslationContext
from tests.test_voice import FakeEngine, FakeSource, make_voice

HAN = HeardHanNames(
    ["许玮甯", "阮经天", "周云露", "宋芳", "萧炎", "布赖恩科再奇", "石昊", "李星云", "叶凡"]
    + ["Vinson", "龙", ""]
)
KANA = HeardKanaNames(
    [
        "ヴィンソン",
        "カタルーニャ",
        "マリー・アントワネット",
        "デイビッド",
        "テレーズ",
        "リナ",
        "桜",
        "",
    ]
)


@pytest.mark.parametrize(
    ("heard", "fixed"),
    [
        # Câu SenseVoice nghe được từ AISHELL.
        ("阮今天和徐伟宁交往8年", "阮经天和许玮甯交往8年"),
        ("警方证实，周云录遇害。", "警方证实，周云露遇害。"),
        ("该信托出资购入宋方的房产。", "该信托出资购入宋芳的房产。"),
        ("布莱恩科在奇在一份声明中说。", "布赖恩科再奇在一份声明中说。"),
        ("小言你来了", "萧炎你来了"),  # không chung chữ nào, đúng âm
        ("宋芳和周云露", "宋芳和周云露"),
    ],
)
def test_misheard_chinese_name(heard, fixed):
    assert HAN.fix(heard) == fixed


@pytest.mark.parametrize(
    "text",
    [
        "这里是好的。",  # "是好" cùng âm "石昊", nhưng 是 là chữ công cụ
        "我也烦了。",  # "也烦" cùng âm "叶凡"
        "祝你幸运",
        "今天和徐州",
        "宋，方先生",  # không nối qua dấu câu
        "hello 123",
        "",
    ],
)
def test_ordinary_chinese_stays(text):
    assert HAN.fix(text) == text


def test_common_word_is_not_a_name():
    names = HeardHanNames(["士实"])
    assert names.fix("事实证明") == "事实证明"  # "事实" là từ thường
    assert HeardHanNames(["王京"]).fix("网经理") == "网经理"  # cắt ngang "经理"


@pytest.mark.parametrize(
    ("heard", "fixed"),
    [
        ("最高峰のビンソン山", "最高峰のヴィンソン山"),
        ("カタルーニア語", "カタルーニャ語"),
        ("王妃マリー・アントアネットと", "王妃マリー・アントワネットと"),
        ("ヴィンソン山", "ヴィンソン山"),
    ],
)
def test_misheard_katakana_name(heard, fixed):
    assert KANA.fix(heard) == fixed


@pytest.mark.parametrize(
    "text",
    [
        "きれいなドレスを着ていました。",  # từ thường, gần giống "テレーズ"
        "カタルーニャアルバム",  # không cắt ngang một từ katakana
        "桜がきれい",
        "",
    ],
)
def test_ordinary_japanese_stays(text):
    assert KANA.fix(text) == text


def test_kana_key():
    assert kana_key("ヴェルサイユ") == kana_key("ベルサイユ") == "berusaiyu"
    assert kana_key("ティー") == kana_key("てぃ") == "ti"
    assert kana_key("東") == ""


def test_empty_glossary_does_nothing():
    assert HeardHanNames([]).fix("徐伟宁") == "徐伟宁"
    assert HeardKanaNames(["Anna"]).fix("ビンソン") == "ビンソン"


def test_voice_picks_the_fixer_of_the_language(qapp):
    voice, _ = make_voice(FakeSource([]), FakeEngine([]))
    voice.set_context(
        TranslationContext(glossary={"许玮甯": "Hứa Vĩ Ninh", "ヴィンソン": "Vinson"})
    )
    assert voice._right_names("徐伟宁来了", "zh") == "许玮甯来了"
    assert voice._right_names("ビンソン山", "ja") == "ヴィンソン山"
    assert voice._right_names("徐伟宁来了", "zh") == "许玮甯来了"  # đổi tiếng qua lại
    assert voice._right_names("徐伟宁来了", "ko") == "徐伟宁来了"
    assert voice._right_names("徐伟宁来了", None) == "徐伟宁来了"
