"""Tra cách đọc tên người Nhật (context/names_ja.py) và gửi kèm cho model trên máy."""

import pytest

from dichtat.context import names_ja
from dichtat.context.names_ja import find_ja_names, romaji
from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from dichtat.storage.db import Database


@pytest.mark.parametrize(
    ("kana", "kanji", "want"),
    [
        ("ソウタ", "颯太", "Sota"),
        ("イノウエ", "井上", "Inoue"),
        ("マツウラ", "松浦", "Matsuura"),
        ("オオヤマ", "大山", "Oyama"),
        ("ハットリ", "服部", "Hattori"),
        ("キョウコ", "京子", "Kyoko"),
        ("トモオ", "智夫", "Tomoo"),
        ("リュウザキ", "龍崎", "Ryuzaki"),
    ],
)
def test_romaji_drops_long_vowels_but_not_separate_kanji(kana, kanji, want):
    assert romaji(kana, kanji) == want


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("その手紙は如月千早が書いた。", [("如月千早", "Kisaragi Chihaya")]),
        ("昨日、駅で桐谷に会った。", [("桐谷", "Kiritani")]),
        ("蓮くん、待って!", [("蓮", "Ren")]),
        ("武部沙織さんの本", [("武部沙織", "Takebe Saori")]),
        ("田中先生が来た。", [("田中", "Tanaka")]),
        ("遠藤部長、おはようございます。", [("遠藤", "Endo")]),
    ],
)
def test_finds_people(text, want):
    assert find_ja_names([text]) == want


@pytest.mark.parametrize(
    "text",
    [
        "光が差し込んだ。",  # ánh sáng
        "桜が咲いている。",
        "2010年の大西洋ハリケーン",
        "中国の北京市は寒い。",
        "皆様、お客様、姫様に同様の二名様",
        "店長さんとお姉さん",
        "世界チャンピオン",  # "チャン" ở đây không phải kính ngữ
        "2本目の爪",
        "お家行きたい",
        "華氏90度",
        "",
    ],
)
def test_ignores_everyday_words(text):
    assert find_ja_names([text]) == []


def test_given_name_is_remembered_after_the_full_name():
    seen: dict[str, str] = {}
    assert find_ja_names(["颯太が来た。"], seen) == []
    find_ja_names(["一ノ瀬颯太が来た。"], seen)
    assert find_ja_names(["颯太が来た。"], seen) == [("颯太", "Sota")]


def test_missing_table_only_turns_the_lookup_off(monkeypatch, tmp_path):
    names_ja._table.cache_clear()
    monkeypatch.setattr(names_ja, "_TABLE", tmp_path / "khong-co.gz")
    try:
        assert find_ja_names(["田中結衣"]) == []
    finally:
        names_ja._table.cache_clear()


class Recorder(MockTranslator):
    def __init__(self, needs):
        super().__init__()
        self.needs_name_readings = needs
        self.known = []

    def translate(self, segments, ctx):
        self.known.append(list(ctx.known_names))
        return super().translate(segments, ctx)


def _known(text, needs=True, learned=(), **ctx):
    db = Database(":memory:")
    for src, vi in learned:
        db.names_add("default", src, vi)
    tr = Recorder(needs)
    TranslationService(tr, db).translate(
        [Segment(1, 1, text)], TranslationContext(**{"learn_names": True, **ctx})
    )
    return tr.known[0]


def test_service_sends_readings_only_to_translators_that_need_them():
    line = "昨日、駅で桐谷に会った。"
    assert _known(line, source_lang="ja") == ["桐谷 => Kiritani"]
    assert _known(line) == ["桐谷 => Kiritani"]  # chưa rõ tiếng nguồn nhưng có kana
    assert _known(line, needs=False, source_lang="ja") == []
    assert _known(line, source_lang="ja", learn_names=False) == []
    assert _known(line, source_lang="ja", target_lang="en") == []
    assert _known("桐谷来了。") == []  # có thể là tiếng Trung
    assert _known("桐谷来了。", source_lang="zh") == []


def test_learned_and_glossary_names_win_over_the_table():
    line = "昨日、駅で桐谷に会った。"
    assert _known(line, learned=[("桐谷", "Kiriya")]) == ["桐谷 => Kiriya"]
    assert _known(line, glossary={"桐谷": "Kiriya"}) == []
