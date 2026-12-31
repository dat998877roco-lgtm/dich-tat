"""Chữ Nhật nhìn giống nhau được chọn lại theo chữ đứng cạnh (engines/ocr/look_alike.py)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from dichtat.engines.ocr import look_alike, rapid_ocr
from dichtat.engines.ocr.look_alike import fix_look_alikes


@pytest.mark.parametrize(
    ("read", "right"),
    [
        # 一 và ー
        ("そのスーツケースのーつは空っぽだ。", "そのスーツケースの一つは空っぽだ。"),
        ("万ーの場合に備えて", "万一の場合に備えて"),
        ("スト一リーを進める", "ストーリーを進める"),
        # katakana và chữ Hán
        ("コードを入カしてください", "コードを入力してください"),
        ("人ロが多い", "人口が多い"),
        ("第ニ章", "第二章"),
        ("力メラを買う", "カメラを買う"),
        # hiragana và katakana
        ("へビを見て足がすくんだ", "ヘビを見て足がすくんだ"),
        ("このべッドは固い", "このベッドは固い"),
        ("あリ、海岸から", "あり、海岸から"),
        # chọn bằng bảng đếm cụm chữ
        ("新レいカメラを買うよ", "新しいカメラを買うよ"),
        ("君は目分の安全に気を配るべきだ。", "君は自分の安全に気を配るべきだ。"),
        # viền nền đọc thành chữ Latin
        ("子供は大人の父なり。w", "子供は大人の父なり。"),
    ],
)
def test_wrong_twin_is_put_right(read: str, right: str) -> None:
    assert fix_look_alikes(read) == right


@pytest.mark.parametrize(
    "text",
    [
        "",
        "ー",
        "一",
        "はー、疲れた",
        "へー、そうなんだ",
        "カナダへスキーに行く",
        "一ヶ所だけ",
        "三カ月前",
        "ボールペンで書いてください。",
        "このサーバーは満員です",
        "目の前にレストランがある",
        "目的地に着いた",
        "白い花が切れた",
        "警告!電力系統内ニ不安定性ヲ検知!",
        "オヤポク川橋は斜張橋",
        "ジョージはブチキレた。",
        "力いっぱい投げる",
        "卵の白身が好き",
        "レベル20に到達！",
        "HP 120/300",
        "Press W",
        "やった！ WIN",
    ],
)
def test_right_text_is_left_alone(text: str) -> None:
    assert fix_look_alikes(text) == text


def test_fixing_twice_changes_nothing_more() -> None:
    once = fix_look_alikes("新レい力メラで万ーの場合に備える。w")
    assert once == "新しいカメラで万一の場合に備える。"
    assert fix_look_alikes(once) == once


def test_missing_table_keeps_the_plain_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    def gone(lang: str) -> None:
        raise OSError("mất tệp")

    look_alike._table.cache_clear()
    monkeypatch.setattr(look_alike, "table_for", gone)
    try:
        assert fix_look_alikes("万ーの目分") == "万一の目分"
    finally:
        look_alike._table.cache_clear()


@pytest.mark.parametrize(
    ("engine", "code", "shown"),
    [("ja", "ja", "入力"), ("ja-game", "ja", "入力"), ("zh", "zh", "入カ")],
)
def test_only_japanese_lines_are_fixed(
    monkeypatch: pytest.MonkeyPatch, engine: str, code: str, shown: str
) -> None:
    box = np.array([[10, 10], [90, 10], [90, 30], [10, 30]], dtype=float)
    result = SimpleNamespace(boxes=np.array([box]), txts=("入カ",), scores=(0.99,))
    ocr = rapid_ocr.RapidOcr(code)
    monkeypatch.setattr(ocr, "_engine", lambda name: lambda image: result)
    lines = ocr._read(np.zeros((40, 100, 3), np.uint8), engine, code)
    assert [ln.text for ln in lines] == [shown]
