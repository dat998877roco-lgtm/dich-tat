"""Một câu dịch chỉ dùng một cặp xưng hô (context/pairs.py)."""

import pytest

from dichtat.context.pairs import fix_pairs


@pytest.mark.parametrize(
    ("source", "text", "fixed"),
    [
        (
            "I can, but you must bring me three scales.",
            "Tôi có thể, nhưng ngươi phải mang ba vảy đến cho ta.",
            "Ta có thể, nhưng ngươi phải mang ba vảy đến cho ta.",
        ),
        (
            "俺はお前と戦いたくない。",
            "Tôi không muốn đánh với mày.",
            "Tao không muốn đánh với mày.",
        ),
        ("I will help you.", "Ta sẽ giúp bạn.", "Tôi sẽ giúp bạn."),
        (
            "You will not regret this, my king. I swear it to you.",
            "Ngươi sẽ không hối hận đâu, bệ hạ. Ta thề với ngài.",
            "Ngài sẽ không hối hận đâu, bệ hạ. Thần thề với ngài.",
        ),
        ("陛下、私が参ります。", "Tôi sẽ đi thay ngươi.", "Thần sẽ đi thay bệ hạ."),
        ("Forgive me, my lord.", "Xin tha cho ta, ngươi.", "Xin tha cho tôi, ngài."),
    ],
)
def test_mixed_pairs_are_joined(source, text, fixed):
    assert fix_pairs(source, text) == fixed
    assert fix_pairs(source, fixed) == fixed


@pytest.mark.parametrize(
    ("source", "text"),
    [
        ("I will kill you.", "Ta sẽ giết ngươi."),
        ("We will help you.", "Chúng ta sẽ giúp bạn."),
        ("They beat you.", "Quân ta sẽ thắng, bạn yên tâm."),
        ("He is my friend. I trust you.", "Hắn ta là bạn bè của tôi."),
        ("We will stop you!", "Chúng tôi sẽ chặn ngươi!"),
        ("I saw your pupils.", "Tôi thấy con ngươi co lại."),
        ("I raised my eyebrows.", "Tôi nhướng lông mày."),
        ("You are my queen.", "Ngươi là hoàng hậu của ta."),
        ("Her Majesty trusts you.", "Hoàng hậu tin ngươi."),
        ('"I will kill you!" I heard him say.', "Tôi nghe hắn nói ta sẽ giết ngươi."),
        ("He asked who you are.", "Hắn hỏi tôi 'Ngươi là ai?', tôi không đáp."),
        ("- Kneel! - I won't.", "- Ngươi quỳ xuống! - Tôi không quỳ."),
        ("I " * 120, "Tôi kể về ngươi."),
    ],
)
def test_sure_or_unclear_lines_stay(source, text):
    assert fix_pairs(source, text) == text


def test_ta_meaning_we_is_kept():
    """ "Ta đi thôi" là "chúng ta đi thôi" khi câu gốc nói "let's", không phải "tôi đi"."""
    from dichtat.context.pairs import fix_pairs

    assert fix_pairs(
        "Let us talk, you and I. Let's go.", "Hãy nói đi, bạn và tôi. Ta đi thôi."
    ) == ("Hãy nói đi, bạn và tôi. Ta đi thôi.")
