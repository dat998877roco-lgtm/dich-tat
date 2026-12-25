"""Tên riêng tiếng Anh bị nghe sai, viết lại theo từ điển hồ sơ (context/heard_names.py)."""

from __future__ import annotations

import numpy as np
import pytest

from dichtat.context.heard_names import HeardNames, distance, sound_key
from dichtat.core.models import TranslationContext
from tests.test_voice import FakeEngine, FakeSource, make_voice, wait_for

NAMES = HeardNames(
    ["Vinson Massif", "Kundalini Yoga", "Ogarzynska", "Lakkha Singh", "Javanese", "Niigata",
     "Bible", "Amazon", "Martelly", "リナ", "deck", "Bo"]
)  # fmt: skip


@pytest.mark.parametrize(
    ("heard", "fixed"),
    [
        # Câu SenseVoice nghe được từ FLEURS.
        ("We did Kundalni yoga first.", "We did Kundalini Yoga first."),
        ("I met Anna Ogar Sinka there.", "I met Anna Ogarzynska there."),
        ("Then lock a sing took the lead.", "Then Lakkha Singh took the lead."),
        ("It was Martelli's fifth council.", "It was Martelly's fifth council."),
        ("Vinson Massif, the highest", "Vinson Massif, the highest"),
    ],
)
def test_misheard_name_is_written_right(heard, fixed):
    assert NAMES.fix(heard) == fixed


@pytest.mark.parametrize(
    "text",
    [
        "The Japanese team won.",  # từ thường, dù gần giống "Javanese"
        "I may not be able to come tonight.",
        "My son is home.",
        "I shuffled the deck.",
        "",
    ],
)
def test_ordinary_words_stay(text):
    assert NAMES.fix(text) == text


def test_names_do_not_cross_punctuation():
    names = HeardNames(["Kundalini Yoga"])
    assert names.fix("It is kundalni, yoga is next.") == "It is kundalni, yoga is next."


def test_sound_distance():
    assert sound_key("Vinson Massif") == sound_key("vinson masif")
    assert distance(sound_key("Phoebe"), sound_key("Foebe")) == 0
    assert distance("abc", "abc") == 0 and distance("kunda", "zzzzz") == 1.0
    assert distance("", "") == 0


def test_voice_fixes_names_before_showing_and_translating(qapp):
    source = FakeSource([np.ones(8000, dtype=np.float32)])
    voice, _ = make_voice(source, FakeEngine(["We climbed the Vinsen Masif."]))
    heard, done = [], []
    voice.line_heard.connect(lambda _i, t: heard.append(t))
    voice.line_translated.connect(lambda _i, t: done.append(t))
    voice.start("mock", TranslationContext(glossary={"Vinson Massif": "khối núi Vinson"}), "en")
    try:
        assert wait_for(qapp, lambda: done)
    finally:
        voice.stop()
    assert heard == ["We climbed the Vinson Massif."] and voice.stats["names_fixed"] == 1
    assert done == ["[vi] We climbed the khối núi Vinson."]
    # Tiếng chưa có bộ sửa, hoặc hồ sơ không có từ điển: giữ nguyên.
    assert voice._right_names("Vinsen Masif", "ko") == "Vinsen Masif"
    voice.set_context(TranslationContext())
    assert voice._right_names("Vinsen Masif", "en") == "Vinsen Masif"
