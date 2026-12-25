"""Câu đáp ngắn được dịch cùng câu nói ngay trước."""

from __future__ import annotations

import json
import threading

import pytest

from dichtat.context.short_reply import MAX_BEFORE, is_short_reply, line_before
from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from dichtat.engines.translate.ollama import OllamaTranslator, with_lines_before
from dichtat.storage.db import Database


@pytest.mark.parametrize("text", ["Right.", "I'm good.", "大丈夫です。", "됐어.", "没事。"])
def test_short_replies(text):
    assert is_short_reply(text)


@pytest.mark.parametrize("text", ["", "...", "12:45", "I think we should leave this town now."])
def test_not_short_replies(text):
    assert not is_short_reply(text)


def test_line_before():
    assert line_before("Right.", "Left or  right?") == "Left or right?"
    assert line_before("I think we should leave this town.", "Left or right?") == ""
    assert line_before("Right.", "Right.") == ""
    assert line_before("Right.", "") == ""
    long = "Listen to me. " * 20 + "Left or right?"
    assert line_before("Right.", long) == "Left or right?"
    assert line_before("Right.", "word " * MAX_BEFORE) == ""


def test_line_before_is_inserted_once_with_its_own_id():
    asked, reply = Segment(4, 1, "Left or right?"), Segment(7, 1, "Right.", before="Left or right?")
    alone = with_lines_before([reply])
    assert [s.text for s in alone] == ["Left or right?", "Right."]
    assert alone[1] is reply and alone[0].region_id != 7
    assert with_lines_before([asked, reply]) == [asked, reply]


def test_translation_of_the_line_before_is_dropped(monkeypatch):
    sent = {}

    def post(self, path, body):  # noqa: ARG001
        sent.update(json.loads(body["messages"][1]["content"].split("\n\n", 1)[1]))
        items = [{"id": s["id"], "text": s["text"].upper()} for s in sent["segments"]]
        return {"message": {"content": json.dumps({"translations": items})}}

    monkeypatch.setattr(OllamaTranslator, "_post", post)
    seg = Segment(7, 1, "Right.", before="Left or right?")
    out = OllamaTranslator("m").translate([seg], TranslationContext(source_lang="en"))
    assert dict(out) == {7: "RIGHT."}
    assert [s["text"] for s in sent["segments"]] == ["Left or right?", "Right."]


def test_same_reply_after_another_line_is_translated_again():
    class Counting(MockTranslator):
        asked = 0

        def translate(self, segments, ctx):
            self.asked += len(segments)
            return super().translate(segments, ctx)

    tr = Counting()
    service = TranslationService(tr, Database(":memory:"))
    ctx = TranslationContext(source_lang="en")
    first = Segment(1, 1, "Right.", before="Left or right?")
    second = Segment(2, 1, "Right.", before="You promised to come home.")
    assert len(service.translate([first, second], ctx)) == 2 and tr.asked == 2
    service.translate([first], ctx)
    assert tr.asked == 2
    service.translate([Segment(3, 1, "Right.")], ctx)
    assert tr.asked == 3


def test_voice_line_carries_the_line_heard_just_before(qapp):
    from dichtat.app.voice_mode import REPLY_MAX_AGE_S, VoiceLine
    from tests.test_voice import FakeEngine, FakeSource, make_voice

    seen = []

    class Spy(MockTranslator):
        def translate(self, segments, ctx):
            seen.extend(s.before for s in segments)
            return super().translate(segments, ctx)

    now = [100.0]
    voice, _ = make_voice(FakeSource([]), FakeEngine([]), min_call_s=0.0, clock=lambda: now[0])
    voice.ctx = TranslationContext()
    service = TranslationService(Spy(), Database(":memory:"))
    replies = [(2, "Right.", 98.0), (3, "Fine.", 98.0 + REPLY_MAX_AGE_S + 1)]
    voice._recent.extend([(1, "Left or right?", 95.0), *replies])
    for line_id, text, heard in replies:
        now[0] = heard + 1
        voice._pending = [VoiceLine(line_id, text, "en", heard)]
        voice.translate_step(service, threading.Event())
    assert seen == ["Left or right?", ""]
