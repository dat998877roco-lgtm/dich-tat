"""Thành ngữ và câu nói quen trong bản nháp."""

import re

import pytest

from dichtat.engines.translate import idioms_cjk, idioms_en, phrases
from dichtat.engines.translate.idioms_cjk import plain_source
from dichtat.engines.translate.idioms_en import plain_english
from dichtat.engines.translate.phrases import phrase, radio_calls, translate_with_phrases


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("He kicked the bucket.", "He died."),
        ("It's on the house.", "It's free of charge."),
        ("Cut to the chase, boys.", "Get to the point, boys."),
        ("You're getting on my nerves.", "You're annoying me."),
        ("CUT TO THE CHASE!", "GET TO THE POINT!"),
    ],
)
def test_english_idiom_keeps_tense_and_case(text, plain):
    assert plain_english(text) == plain


@pytest.mark.parametrize(
    "text",
    [
        "He sat on the house roof.",
        "You better watch your back.",
        "The kids play ball in the park.",
        "She broke her leg yesterday.",
        "Press E to open the door.",
        "Accept this small man's toast.",
        "But I have a heart... full of love.",
        "Her heart is glowing before you cut it out.",
        "Capote wrote In Cold Blood.",
        "",
    ],
)
def test_ordinary_english_is_untouched(text):
    assert plain_english(text) == text


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("彼は首になった。", "彼は仕事を失った。"),
        ("今日はついてない。", None),
        ("足を引っ張るな！", None),
    ],
)
def test_japanese_idiom(text, plain):
    out = plain_source(text, "ja")
    assert out != text
    if plain:
        assert out == plain


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("途中ずっと足元を見なければいけません。", "ja"),
        ("首が痛い。", "ja"),
        ("タイルをクリックして人口を割り当てます。", "ja"),
        ("手首にする。", "ja"),
        ("그녀에게서 손 떼.", "ko"),
        ("손을 씻었어요.", "ko"),
        ("彼は首になった。", "ko"),
        ("你好", "zh"),
    ],
)
def test_ordinary_cjk_is_untouched(text, lang):
    assert plain_source(text, lang) == text


def test_every_rule_in_the_tables_is_read():
    assert len(idioms_en._rules()) > 250
    # Vế phải không còn ký hiệu nào sót lại trong câu gửi cho model.
    for text in ("I blew it.", "Get off my back.", "I had your back."):
        assert not re.search(r"[<>{}^$]", plain_english(text))


def test_phrase_keeps_marks_and_case():
    assert phrase("行ってきます！", "ja") == "Tôi đi đây!"
    assert phrase("다녀오겠습니다.", "ko") == "Tôi đi đây."
    assert phrase("「どういたしまして。」", "ja") == '"Không có gì."'
    assert phrase("BE MY GUEST.", "en") == "CỨ TỰ NHIÊN."
    assert phrase("行ってきますと言った。", "ja") is None
    assert phrase("Be my guest.", "zh") is None


def test_mixed_line_sends_only_the_rest_to_the_model():
    sent = []

    def model(texts):
        sent.append(list(texts))
        return [f"<{t}>" for t in texts]

    out = translate_with_phrases(["Fair enough. Let's go north.", "Hello there."], "en", model)
    assert out == ["Cũng phải. <Let's go north.>", "<Hello there.>"]
    assert sent == [["Let's go north.", "Hello there."]]


def test_model_is_not_called_when_all_is_known():
    def model(texts):
        raise AssertionError(texts)

    assert translate_with_phrases(["Be my guest."], "en", model) == ["Cứ tự nhiên."]


def test_tables_ship_with_the_app():
    from pathlib import Path

    spec = (Path(__file__).parent.parent / "packaging/dichtat.spec").read_text(encoding="utf-8")
    for module in (idioms_en, idioms_cjk, phrases):
        assert module._TABLE.is_file()
        assert module._TABLE.name in spec


def test_main_local_model_gets_plain_source_but_not_the_draft_only_rules():
    assert plain_source("足を引っ張るな。", "ja", draft=False) == "邪魔をするな。"
    assert plain_source("濡れ衣だ。", "ja") != "濡れ衣だ。"
    assert plain_source("濡れ衣だ。", "ja", draft=False) == "濡れ衣だ。"


def test_korean_not_my_business_keeps_its_meaning():
    # "상관없는 일이 아니야" (hai lần phủ định) từng làm câu này ra nghĩa ngược lại.
    assert plain_source("그건 내 알 바 아니야.", "ko") == "그건 내가 상관할 일이 아니야."


def test_calls_in_a_fight():
    assert phrase("Two down.", "en") == "Hạ hai tên."
    assert phrase("HOLD YOUR FIRE!", "en") == "ĐỪNG BẮN!"
    assert phrase("Do you copy?", "en") == "Nghe rõ không?"
    assert phrase("December 24th.", "en") == "Ngày 24 tháng 12."


def test_copy_without_a_mark_is_a_button():
    assert phrase("Copy.", "en") == "Đã rõ."
    assert phrase("Copy", "en") is None
    assert phrase("Clear", "en") is None
    assert phrase("Copy?", "en") is None


def test_radio_calls_need_every_sentence():
    assert radio_calls("Reloading! Cover me!") == "Đang thay đạn! Yểm trợ tôi!"
    assert radio_calls("Reloading! Where are you?") is None
    assert radio_calls("Be my guest.") is None  # câu nói quen khác: để bộ dịch chính lo
    assert radio_calls("") is None
