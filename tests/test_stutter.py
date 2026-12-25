"""Chữ nói lắp trong lời thoại: không sót chữ cái tiếng Anh, vẫn giữ vẻ ấp úng (vòng 53)."""

from __future__ import annotations

import pytest

from dichtat.context.stutter import stutter_in_vietnamese, without_stutter
from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("W-What are you doing?!", "What are you doing?!"),
        ("W-W-What was that?!", "What was that?!"),
        ("TH-THAT'S IMPOSSIBLE!", "THAT'S IMPOSSIBLE!"),
        ("I-I'm n-not scared!", "I'm not scared!"),
        ("I-I don't know.", "I don't know."),
        ("Oh! Wh-what the...?", "Oh! What the...?"),
        ('"M-Master!"', '"Master!"'),
    ],
)
def test_model_gets_the_plain_sentence(text, plain):
    assert without_stutter(text) == plain


@pytest.mark.parametrize(
    "text",
    [
        "Buy a T-shirt",
        "X-ray vision",
        "Co-op mode",
        "re-read it",
        "A-A battery",
        "Vitamin B-12",
        "Tic-tac-toe",
        "Pre-prepared e-mail",
        "ま、待って！",
        "Uh-huh, bye-bye",
    ],
)
def test_ordinary_hyphens_are_left_alone(text):
    assert without_stutter(text) == text


@pytest.mark.parametrize(
    ("source", "translated", "shown"),
    [
        ("W-What are you doing?!", "Cậu đang làm gì vậy?!", "C-Cậu đang làm gì vậy?!"),
        ("W-What are you doing?!", "W-Cậu đang làm gì vậy?!", "C-Cậu đang làm gì vậy?!"),
        ("H-How did you find me?", "H-làm sao cậu tìm được tôi?", "L-Làm sao cậu tìm được tôi?"),
        ("W-W-What was that?!", "W-W-Cái gì thế?!", "C-Cái gì thế?!"),
        ("N-No way!", "Không đời nào!", "Kh-Không đời nào!"),
        ("D-Don't!", "Đừng!", "Đ-Đừng!"),
        ("D-Don't!", "Đ-Đừng!", "Đ-Đừng!"),
        ("I-I'm sorry.", "Tôi-tôi xin lỗi.", "Tôi-tôi xin lỗi."),
        ('"M-Master!"', '"Sư phụ!"', '"S-Sư phụ!"'),
        ("I'm n-not scared.", "Tôi không sợ.", "Tôi không sợ."),  # không lắp ở đầu câu
        ("What is it?", "Cái gì vậy?", "Cái gì vậy?"),
        ("W-What?", "...", "..."),
        ("W-What?", "", ""),
    ],
)
def test_translation_stutters_like_the_source(source, translated, shown):
    assert stutter_in_vietnamese(source, translated) == shown
    assert stutter_in_vietnamese(source, shown) == shown


def test_service_round_trip(db):
    class Model(MockTranslator):
        def translate(self, segments, ctx):
            self.calls.append([s.text for s in segments])
            return {s.region_id: "Cậu là ai?" for s in segments}

    model = Model()
    service = TranslationService(model, db)
    ctx = TranslationContext(source_lang="en")
    segment = Segment(1, 1, "W-Who are you?")
    assert service.translate([segment], ctx)[0].text == "C-Cậu là ai?"
    assert model.calls == [["Who are you?"]]
    again = service.translate([segment], ctx)[0]
    assert (again.text, again.from_cache) == ("C-Cậu là ai?", True)
    assert service.translate([Segment(2, 1, "Who are you?")], ctx)[0].text == "Cậu là ai?"
