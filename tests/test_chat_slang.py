"""Tiếng lóng trong khung chat game (context/chat_slang.py)."""

import json

import pytest

from dichtat.context.chat_slang import explain_slang, is_chat, slang_translation
from dichtat.context.prompt import build_user_message
from dichtat.core.models import Segment, TranslationContext


def full(text, **kw):
    return explain_slang([text], **kw)[0][0]


@pytest.mark.parametrize(
    ("text", "vi"),
    [("GG WP", "trận hay, chơi tốt lắm"), ("brb!", "quay lại ngay"), ("ㅈㅅ", "xin lỗi")],
)
def test_line_of_only_slang_uses_the_table(text, vi):
    assert slang_translation(text) == vi


def test_profile_glossary_wins():
    assert slang_translation("gg", {"GG": "GG"}) is None
    assert full("gg guys", skip=["gg"]) == "gg guys"


def test_short_forms_are_written_out():
    assert full("oom, wait") == "out of mana, wait"
    assert full("gg wp all") == "good game, well played all"  # không thành "good game wp"


@pytest.mark.parametrize(
    "text",
    [
        "He is throwing a rock at the top window.",
        "Stop feeding the dog!",
        "lf you want to live, come with me.",
        "Ty, open the door.",
        "[All] sovereignty that day is his",
        "おつりです",
        "よろしくお願いします",
        "別に、野良猫だよ",
        "你别送了，回去吧",
    ],
)
def test_ordinary_lines_are_left_alone(text):
    assert not is_chat(text)
    assert explain_slang([text]) == ([text], [])
    assert slang_translation(text) is None


def test_words_with_an_ordinary_meaning_need_a_chat_line():
    assert "losing on purpose" in full("[Team] Bob: he is throwing")
    assert "losing on purpose" in full("Bob: he is throwing", around=["Ann: gg => trận hay lắm"])
    assert full("Bob: he is throwing") == "Bob: he is throwing"


def test_channel_name_is_not_changed():
    assert full("[Whisper] Ann: ty").startswith("[Whisper] Ann: thank")


def test_words_without_a_full_form_are_explained():
    text, notes = explain_slang(["快推塔"])
    assert text == ["快推塔"]
    assert notes == ["推塔 => đẩy trụ"]


def _body(message):
    return json.loads(message.split("\n\n", 1)[1])


def test_prompt_gets_the_full_words_and_the_notes():
    seg = Segment(3, 1, "smh oom")
    body = _body(build_user_message([seg], TranslationContext(source_lang="en")))
    assert body["segments"][0]["text"] == "smh out of mana"
    assert body["chat_slang"] == ["smh => bó tay"]


@pytest.mark.parametrize("change", [{"comic": True}, {"target_lang": "en"}])
def test_prompt_is_unchanged_in_comics_and_other_languages(change):
    ctx = TranslationContext(source_lang="en", **change)
    body = _body(build_user_message([Segment(3, 1, "smh oom")], ctx))
    assert body["segments"][0]["text"] == "smh oom"
    assert "chat_slang" not in body
