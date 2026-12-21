from types import SimpleNamespace

import pytest

from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.claude import ClaudeTranslator


class FakeMessages:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


def fake_client(text='{"translations":[{"id":1,"text":"Xin chào"}]}', stop="end_turn"):
    usage = SimpleNamespace(input_tokens=10, output_tokens=5, cache_read_input_tokens=0)
    resp = SimpleNamespace(
        stop_reason=stop,
        content=[SimpleNamespace(type="thinking"), SimpleNamespace(type="text", text=text)],
        usage=usage,
    )
    msgs = FakeMessages(resp)
    return SimpleNamespace(beta=SimpleNamespace(messages=msgs)), msgs


def test_request_shape_and_result():
    client, msgs = fake_client()
    tr = ClaudeTranslator(client=client)
    out = tr.translate([Segment(1, 1, "Hello")], TranslationContext(glossary={"Quest": "Nhiệm vụ"}))
    assert out == {1: "Xin chào"}
    k = msgs.kwargs
    assert k["model"] == "claude-opus-5-5"
    assert k["fallbacks"] == "default"
    assert k["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "Quest => Nhiệm vụ" in k["system"][0]["text"]
    assert k["output_config"]["format"]["type"] == "json_schema"
    assert k["output_config"]["effort"] == "low"


def test_empty_batch_makes_no_call():
    client, msgs = fake_client()
    assert ClaudeTranslator(client=client).translate([], TranslationContext()) == {}
    assert msgs.kwargs is None


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_bad_stop_reasons_raise(stop):
    client, _ = fake_client(stop=stop)
    with pytest.raises(TranslationError):
        ClaudeTranslator(client=client).translate([Segment(1, 1, "x")], TranslationContext())


def test_invalid_effort():
    with pytest.raises(ValueError):
        ClaudeTranslator(client=fake_client()[0], effort="turbo")
