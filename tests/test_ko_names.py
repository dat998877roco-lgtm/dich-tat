"""Nhận tên người Hàn (context/names_ko.py) và đưa cách viết cho bộ dịch nhanh."""

import pytest

from dichtat.context import names_ko
from dichtat.context.names_ko import find_ko_names, romanize
from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from dichtat.storage.db import Database


@pytest.mark.parametrize(
    ("name", "want"),
    [("태혁", "Tae-hyuk"), ("수현", "Soo-hyun"), ("영호", "Young-ho"), ("은실", "Eun-sil")],
)
def test_romanize(name, want):
    assert romanize(name) == want


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("모두가 강태혁을 기다리고 있었다.", ("강태혁", "Kang Tae-hyuk")),
        ("그만해 박민수", ("박민수", "Park Min-soo")),
        ("김하늘은 어디 있어?", ("김하늘", "Kim Ha-neul")),
        ("윤지은은 가수다.", ("윤지은", "Yoon Ji-eun")),
        ("김정은에 대해서", ("김정은", "Kim Jong-un")),
        ("창배야!", ("창배", "Chang-bae")),
        ("수현아, 밥 먹어.", ("수현", "Soo-hyun")),
        ("서연 씨, 놀라지 말아요.", ("서연", "Seo-yeon")),
        ("화옥이는 집에 갔어.", ("화옥", "Hwa-ok")),
    ],
)
def test_finds_people(text, want):
    assert want in find_ko_names([text])


@pytest.mark.parametrize(
    "text",
    [
        "조금만 기다려.",
        "주인은 어디 갔지?",
        "이상한 고양이가 있어.",
        "정말이야!",
        "강아지는 귀여워.",
        "바보야!",
        "여기야.",
        "한국인이 아주 많다.",
        "연구는 오늘 끝난다.",
        "안하길 바라요.",
        "이안은 어디 있어?",
        "",
    ],
)
def test_ignores_everyday_words(text):
    assert find_ko_names([text]) == []


def test_name_is_remembered_once_it_was_certain():
    seen: dict[str, str] = {}
    assert find_ko_names(["영호는 뭐하니?"], seen) == []
    find_ko_names(["영호야!"], seen)
    assert ("영호", "Young-ho") in find_ko_names(["영호는 뭐하니?"], seen)


def test_missing_word_list_only_turns_the_lookup_off(monkeypatch, tmp_path):
    names_ko._everyday.cache_clear()
    monkeypatch.setattr(names_ko, "_WORDS", tmp_path / "khong-co.txt")
    try:
        assert find_ko_names(["창배야!"]) == []
    finally:
        names_ko._everyday.cache_clear()


def test_service_sends_korean_names_only_to_the_fast_translator():
    class Recorder(MockTranslator):
        name_reading_langs: tuple[str, ...] = ("ja", "ko")

        def translate(self, segments, ctx):
            self.known = list(ctx.known_names)
            return super().translate(segments, ctx)

    ctx = TranslationContext(learn_names=True)
    tr = Recorder()
    TranslationService(tr, Database(":memory:")).translate([Segment(1, 1, "창배야!")], ctx)
    assert tr.known == ["창배 => Chang-bae"]
    tr = Recorder()
    tr.name_reading_langs = ("ja",)
    TranslationService(tr, Database(":memory:")).translate([Segment(1, 1, "창배야!")], ctx)
    assert tr.known == []
