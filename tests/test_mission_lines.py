"""Mệnh lệnh nhiệm vụ trong game hành động: bản nháp không dịch từng chữ."""

import pytest

from dichtat.context.ui_words import ui_word_translation
from dichtat.engines.translate.game_sense import clear_english, fix_vietnamese


@pytest.mark.parametrize(
    ("said", "clear"),
    [
        ("Lose the cops", "Escape from the police"),
        ("Lose the heat.", "Escape from the police."),
        ("Lose your wanted level", "Escape from the police"),
        ("Scope out the compound", "Scout the facility"),
        ("Loot the bodies", "Search the bodies"),
        ("Mount your horse", "Get on your horse"),
    ],
)
def test_order_becomes_plain_english(said, clear):
    assert clear_english(said) == clear


@pytest.mark.parametrize(
    "said",
    [
        "Close the door or we will lose the heat in here.",
        "Get the scope out.",
        "They leave the compound word as it is.",
        "He told us to loot the bodies.",
    ],
)
def test_ordinary_sentence_is_left_alone(said):
    assert clear_english(said) == said


@pytest.mark.parametrize(
    ("english", "raw", "shown"),
    [
        ("Wait for the other players", "Chờ các cầu thủ khác", "Chờ các người chơi khác"),
        ("Wait for your crew", "Đợi phi hành đoàn của anh", "Đợi đội của anh"),
        ("Bounty target", "Mục tiêu tiền thưởng", "Mục tiêu truy nã"),
        ("Lives left: 0", "Cuộc sống bên trái: 0", "Mạng còn lại: 0"),
    ],
)
def test_wrong_word_is_replaced(english, raw, shown):
    assert fix_vietnamese(english, raw) == shown


def test_real_footballers_stay():
    said = "The coach met the other players."
    assert fix_vietnamese(said, "Ông gặp các cầu thủ khác.") == "Ông gặp các cầu thủ khác."


def test_short_notices_come_from_the_table():
    assert ui_word_translation("Heist passed", "en") == ui_word_translation(
        "Mission complete", "en"
    )
    assert ui_word_translation("Session full", "en")
