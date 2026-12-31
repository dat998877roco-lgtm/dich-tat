"""Thành ngữ và câu nói quen trong bản nháp."""

import re

import pytest

from dichtat.engines.translate import idioms_cjk, idioms_en, phrases
from dichtat.engines.translate.idioms_cjk import plain_source
from dichtat.engines.translate.idioms_en import plain_english
from dichtat.engines.translate.phrases import phrase, translate_with_phrases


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
