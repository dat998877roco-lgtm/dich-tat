"""Bản dịch nháp giữ tên riêng, thuật ngữ theo bảng của người dùng."""

from __future__ import annotations

from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.firefox_mt import FirefoxDraftTranslator
from dichtat.engines.translate.hachimi_mt import HachimiDraftTranslator
from dichtat.engines.translate.keep_names import mask, terms, translate_keeping, unmask

NAMES = {
    "Dragon Temple": "Long Thần Điện",
    "Dragon": "Rồng",
    "mana potion": "bình mana",
    "如月": "Kisaragi",
    "强": "Cường",
}


def _keep(text, names=NAMES):
    masked, used = mask(text, names)
    return masked, unmask(masked, used)


def test_names_go_out_as_stand_ins_and_come_back():
    masked, back = _keep("Go to the Dragon Temple, Dragon Temple!")
    assert masked == "Go to the Zorin, Zorin!"
    assert back == "Go to the Long Thần Điện, Long Thần Điện!"
    masked, back = _keep("Dragons fear the Dragon Temple.")
    assert masked == "Zorin fear the Kavex." and back == "Rồng fear the Long Thần Điện."
    assert _keep("如月は窓の外を見ていた。") == (
        "Zorinは窓の外を見ていた。",
        "Kisaragiは窓の外を見ていた。",
    )


def test_only_whole_words_in_the_same_case_match():
    # "Dragon" trong bảng là tên; "dragonfly", "a dragon" trong câu thì không.
    for text in ("A dragonfly.", "Kill a dragon.", "Dragonborn"):
        assert mask(text, NAMES) == (text, [])
    assert _keep("Mana potions are sold here.")[1] == "Bình mana are sold here."


def test_stand_ins_already_in_the_text_are_not_used():
    masked, back = _keep("Zorin saw a Dragon Temple.")
    assert masked == "Zorin saw a Kavex." and back == "Zorin saw a Long Thần Điện."


def test_more_names_than_stand_ins():
    many = {f"Name{c}": f"Tên{c}" for c in "ABCDEFGH"}
    masked, back = _keep(" ".join(many), many)
    assert back == " ".join([f"Tên{c}" for c in "ABCDEF"] + ["NameG", "NameH"])


def test_user_glossary_wins_and_one_letter_terms_are_ignored():
    ctx = TranslationContext(
        glossary={"如月": "Kisaragi"},
        known_names=["如月 => Tháng Hai", "雪 => Tuyết", "桐谷 => Kiritani"],
    )
    assert terms(ctx.glossary, ctx.known_names) == {"如月": "Kisaragi", "桐谷": "Kiritani"}


def test_a_lost_name_falls_back_to_the_plain_translation():
    calls = []

    def model(texts):
        calls.append(list(texts))
        return [t.replace("Kavex", "") for t in texts]

    out = translate_keeping(["Dragon Temple", "Dragons in the Dragon Temple", "Hi"], NAMES, model)
    assert out == ["Long Thần Điện", "Dragons in the Dragon Temple", "Hi"]
    assert calls[1] == ["Dragons in the Dragon Temple"]
    translate_keeping(["Hi"], NAMES, model)
    assert len(calls) == 3  # không có tên nào: một lượt dịch như cũ


def test_both_draft_translators_use_the_glossary(monkeypatch):
    seg = [Segment(7, 1, "如月来了")]
    ctx = TranslationContext(glossary={"如月": "Kisaragi"})
    fox = FirefoxDraftTranslator(download=False)
    monkeypatch.setattr(fox, "_translate", lambda texts: [t.replace("来了", " đến") for t in texts])
    assert fox.translate(seg, ctx) == {7: "Kisaragi đến"}

    class Model:
        def translate(self, texts):
            return [t.replace("来了", " đến") for t in texts]

    hachi = HachimiDraftTranslator(download=False)
    monkeypatch.setattr(hachi, "load", Model)
    assert hachi.translate(seg, ctx) == {7: "Kisaragi đến"}
