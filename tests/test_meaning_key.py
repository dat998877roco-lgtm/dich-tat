"""Bộ nhớ dịch không lấy nhầm bản dịch của câu gần giống (vòng 49)."""

from __future__ import annotations

import pytest

from dichtat.context.normalize import meaning_key
from dichtat.context.numbers import template_key
from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from dichtat.storage.db import Database

DIFFERENT = [
    ("バスを待って。", "パスを待って。"),
    ("本当に行くの？", "本当に行くの。"),
    ("You did it all by yourself?", "You did it all by yourself."),
    ("We're here to help you", "Were here to help you"),
    ("你真的要走？", "你真的要走。"),
    ("정말 가는 거야?", "정말 가는 거야."),
    ("Damage -5 to all", "Damage +5 to all"),
    ("Speed 1.5 per hit", "Speed 15 per hit"),
]
SAME = [
    ("Duel Pass.", "Duel Pass"),
    ("Duel Pass", "Duel Pas s"),
    ("I don't know, sir", "I dont know sir"),
    ("行きますか。", "行きますか？"),
    ("Really?!", "Really?"),
    ("Gold 3,450", "Gold 3.450"),
    ("「待って！」", "待って"),
]


@pytest.mark.parametrize(("a", "b"), DIFFERENT)
def test_marks_that_change_meaning_are_kept(a, b):
    assert meaning_key(a) != meaning_key(b)


@pytest.mark.parametrize(("a", "b"), SAME)
def test_ocr_noise_still_shares_a_key(a, b):
    assert meaning_key(a) == meaning_key(b)


def test_signs_and_questions_kept_in_number_templates():
    assert template_key("Attack +10") == template_key("Attack +25")
    assert template_key("Attack +10") != template_key("Attack -10")
    assert template_key("Buy 3 potions?") != template_key("Buy 3 potions.")


def test_service_translates_the_other_sentence(tmp_path):
    class Echo(MockTranslator):
        def translate(self, segments, ctx):
            return {s.region_id: f"dịch <{s.text}>" for s in segments}

    service = TranslationService(Echo(), Database(tmp_path / "x.db"))
    ctx = TranslationContext()

    def tr(text):
        return service.translate([Segment(1, 1, text)], ctx)[0].text

    tr("Damage -5 to all")
    assert "+5" in tr("Damage +5 to all")
    first = tr("You did it all by yourself?")
    assert tr("You did it all by yourself.") != first
    calls = service.stats["model_segments"]
    tr("You did it all by yourself")
    assert service.stats["model_segments"] == calls
