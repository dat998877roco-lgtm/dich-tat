import json

import pytest

from dichtat.context.prompt import build_system_prompt, build_user_message
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.claude import parse_translations


def test_parse_filters_unknown_and_empty():
    raw = '{"translations":[{"id":1,"text":"Xin chào"},{"id":9,"text":"lạ"},{"id":2,"text":"  "}]}'
    assert parse_translations(raw, {1, 2}) == {1: "Xin chào"}


@pytest.mark.parametrize("raw", ["not json", '{"x":1}', "[]"])
def test_parse_errors(raw):
    with pytest.raises(TranslationError):
        parse_translations(raw, {1})


def test_system_prompt_is_stable_and_contains_sorted_glossary():
    ctx = TranslationContext(glossary={"Quest": "Nhiệm vụ", "Cooldown": "Hồi chiêu"})
    a = build_system_prompt(ctx)
    reordered = {"Cooldown": "Hồi chiêu", "Quest": "Nhiệm vụ"}
    b = build_system_prompt(TranslationContext(glossary=reordered))
    assert a == b
    assert a.index("- Cooldown =>") < a.index("- Quest =>")


def test_user_message_contains_ids_and_recent_context():
    ctx = TranslationContext(recent_lines=[f"l{i}" for i in range(15)])
    msg = build_user_message([Segment(3, 1, "Hello")], ctx)
    assert '"id": 3' in msg and '"l14"' in msg and '"l4"' not in msg


def test_translation_with_leaked_reply_markup_counts_as_missing():
    """Laptop 25/12, gemma4:e2b với mẩu OCR rác: JSON vẫn đọc được nhưng chữ dịch lẫn phần vỏ câu
    trả lời. Bỏ dòng đó (như model bỏ sót), không vẽ rác lên game."""
    raw = json.dumps(
        {
            "translations": [
                {"id": 5, "text": "_æy_2.E2_'}]}}<tool_call|>```json_output 1```"},
                {"id": 6, "text": "Cửa hàng"},
            ]
        },
        ensure_ascii=False,
    )
    assert dict(parse_translations(raw, {5, 6})) == {6: "Cửa hàng"}
