"""Cụm danh từ trên lá bài ghép đúng trật tự quanh bộ dịch nhanh."""

from __future__ import annotations

import re

import pytest

from dichtat.app.card_phrases import translate_phrases


def _echo(text):
    return text


@pytest.mark.parametrize(
    ("source", "vi"),
    [
        ('1 face-up "Gusto" monster you control', '1 quái thú "Gusto" ngửa bạn điều khiển'),
        ("1 Level 4 or lower LIGHT Machine monster", "1 quái thú Machine hệ LIGHT Cấp 4 trở xuống"),
        ("all monsters your opponent controls", "Tất cả quái thú đối thủ điều khiển"),
        ('up to 2 "X" cards in your GY', 'Tối đa 2 lá bài "X" trong Mộ của bạn'),
        ("this card from your hand", "Lá bài này từ tay bạn"),
    ],
)
def test_noun_phrases(source, vi):
    assert translate_phrases(source, _echo) == vi


def test_lines_and_bullets_are_kept_and_codes_never_reach_the_model_output():
    text = "Activate 1 of these effects;\n● Destroy 1 monster.\n● Draw 1 card."
    out = translate_phrases(text, _echo)
    assert out.count("\n● ") == 2 and not re.search(r"X\d+Z", out)


def test_dropped_code_falls_back_without_showing_codes():
    asked = []

    def drop(text):
        asked.append(text)
        return re.sub(r"X\d+Z", "", text) if "X2Z" in text else text

    out = translate_phrases('Add 1 "A" card from your Deck to your hand.', drop)
    assert '"A"' in out and not re.search(r"X\d+Z", out)
    assert len(asked) == 2


def test_wording_after_the_model():
    said = {"Draw until you banish it.": "Vẽ cho đến khi cậu trục xuất nó."}
    assert translate_phrases("Draw until you banish it.", said.get) == (
        "Rút cho đến khi bạn loại khỏi trận nó."
    )
    assert translate_phrases("Draw until you banish it.", lambda t: "") == ""
