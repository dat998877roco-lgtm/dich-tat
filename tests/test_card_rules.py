"""Câu khuôn trên lá bài dịch bằng luật."""

from __future__ import annotations

import pytest

from dichtat.app.card_rules import rule_sentence, translate_card


@pytest.mark.parametrize(
    ("source", "vi"),
    [
        (
            'You can only use this effect of "Ash Blossom" once per turn.',
            'Bạn chỉ có thể dùng hiệu ứng này của "Ash Blossom" một lần mỗi lượt.',
        ),
        (
            'You can only use each effect of "Dr. Frankenderp" once per Duel.',
            'Bạn chỉ có thể dùng mỗi hiệu ứng của "Dr. Frankenderp" một lần mỗi trận.',
        ),
        (
            'You can only activate 1 "Pot of Desires" per turn.',
            'Mỗi lượt bạn chỉ có thể kích hoạt 1 lá "Pot of Desires".',
        ),
        ("1 Tuner + 1+ non-Tuner monsters", "1 Tuner + 1+ quái thú không phải Tuner"),
        ("2 Level 4 monsters", "2 quái thú Cấp 4"),
    ],
)
def test_template_sentences(source, vi):
    assert rule_sentence(source) == vi


def test_other_sentences_go_to_the_model_together_and_layout_stays():
    asked = []

    def translate(text):
        asked.append(text)
        return "<dịch>"

    text = (
        "Cannot be Special Summoned.\nDraw 2 cards. Then discard 1 card. "
        'You can only use this effect of "A. B" once per turn.'
    )
    assert translate_card(text, translate) == (
        "Không thể Triệu hồi đặc biệt.\n<dịch> "
        'Bạn chỉ có thể dùng hiệu ứng này của "A. B" một lần mỗi lượt.'
    )
    assert asked == ["Draw 2 cards. Then discard 1 card."]


def test_text_without_template_is_passed_as_is_and_failure_is_kept():
    assert translate_card("Draw 1 card. Then win.", str.upper) == "DRAW 1 CARD. THEN WIN."
    assert translate_card("Cannot be Special Summoned. Draw 1 card.", lambda t: "") == ""


def test_template_line_is_answered_without_loading_any_model():
    from dichtat.app.xunity_server import XUnityServer
    from dichtat.core.models import TranslationContext

    def no_model():
        raise AssertionError("không được nạp model")

    server = XUnityServer(
        no_model, lambda: TranslationContext(source_lang="en"), make_fast=no_model
    )
    assert server.translate("Cannot be Special Summoned.") == "Không thể Triệu hồi đặc biệt."


def test_monster_type_line_stays_in_english():
    text = "<size=110%>[Dragon/Tuner/Effect]</size>\nDraw 1 card."
    assert translate_card(text, str.upper) == (
        "<size=110%>[Dragon/Tuner/Effect]</size>\nDRAW 1 CARD."
    )
    assert translate_card("[Dragon/Effect]\nDraw.", lambda t: "") == ""


def test_mission_counter_and_named_lines():
    from dichtat.app.card_rules import md_line
    from dichtat.app.mod_text import translate_pieces

    assert md_line('"Spright" Structure Deck Giveaway!') == 'Tặng Structure Deck "Spright"!'
    done = translate_pieces("Compete in a Duel (3/15)", lambda segs: {})
    assert done.endswith(" (3/15)") and "Compete" not in done


def test_wording_is_the_same_on_every_card():
    from dichtat.app.card_rules import card_wording

    source = "Activate 1 of these effects; destroy 1 card your opponent controls in your Deck."
    said = "Kích hoạt 1 trong các hiệu ứng này; Tiêu diệt 1 lá đối phương kiểm soát, Main Deck."
    assert card_wording(source, said) == (
        "Kích hoạt 1 trong các hiệu ứng sau; Phá huỷ 1 lá đối thủ điều khiển, Deck."
    )
    wrong = card_wording("It cannot be destroyed by Trap effects.", "Nó không thể bị Bẫy vô hiệu.")
    assert wrong == "Nó không thể bị Bẫy phá huỷ."
    assert card_wording("Draw from your Main Deck.", "Rút từ Main Deck.") == "Rút từ Main Deck."
    assert card_wording("Negate this effect.", "Vô hiệu hiệu ứng này.") == "Vô hiệu hiệu ứng này."


def test_card_names_do_not_change_the_dictionary_sent_to_the_model():
    from dichtat.app.xunity_server import XUnityServer
    from dichtat.core.models import Translation, TranslationContext

    seen = []

    class Service:
        def translate(self, segs, ctx):
            seen.append((segs[0].text, dict(ctx.glossary)))
            return [Translation(0, 1, segs[0].text)]

    ctx = TranslationContext(source_lang="en", glossary={"GY": "Mộ"})
    server = XUnityServer(Service, lambda: ctx)
    text = 'Send 1 "Dark Magician" from your Deck to the GY, then destroy that monster.'
    assert server.translate(text) == text
    assert seen[0][1] == {"GY": "Mộ"} and "Dark Magician" not in seen[0][0]
