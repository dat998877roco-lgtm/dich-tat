"""Live Captions của Windows: tách câu từ chữ cuộn, nối vào luồng dịch giọng nói."""

from __future__ import annotations

import sys

import pytest

from dichtat.engines.stt.live_captions import (
    CaptionSentenceTracker,
    LiveCaptionsReader,
    clean_caption_text,
    is_available,
)


def run(tracker, steps):
    out = []
    for now, text in steps:
        out.append(tracker.feed(text, now))
    return out


def test_clean_caption_text():
    assert clean_caption_text("今日は\nいい天気\nですね。 Hello\nworld .") == (
        "今日はいい天気ですね。 Hello world."
    )
    assert clean_caption_text("  a \r\n b  ") == "a b"


def test_tracker_skips_old_text_and_emits_new_sentences():
    t = CaptionSentenceTracker(stable_s=0.6, idle_s=1.5)
    old = "Old line here."
    got = run(
        t,
        [
            (0.0, old),
            (0.1, old + " Welcome to"),
            (1.0, old + " Welcome to the village, traveler."),
            (1.3, old + " Welcome to the village, traveler."),
            (1.7, old + " Welcome to the village, traveler. The bridge"),
        ],
    )
    assert got == [[], [], [], [], ["Welcome to the village, traveler."]]
    # câu cuối có dấu, đứng yên đủ lâu thì phát luôn, không đợi câu sau
    assert t.feed(old + " Welcome to the village, traveler. The bridge fell.", 2.0) == []
    assert t.feed(old + " Welcome to the village, traveler. The bridge fell.", 2.7) == [
        "The bridge fell."
    ]
    # Live Captions sửa chữ hoa / cuộn mất câu cũ: không dịch lại
    assert t.feed("Welcome to the village, Traveler. The bridge fell.", 3.5) == []
    assert t.feed("Welcome to the village, Traveler. The bridge fell.", 4.5) == []


def test_tracker_pause_without_punctuation_then_continuation():
    t = CaptionSentenceTracker(stable_s=0.6, idle_s=1.5)
    t.feed("", 0.0)
    assert t.feed("The bridge was", 1.0) == []
    assert t.feed("The bridge was", 2.6) == ["The bridge was"]  # người nói ngừng
    assert t.feed("The bridge was", 4.0) == []  # không phát lại
    assert t.feed("The bridge was destroyed last night.", 4.5) == []
    assert t.feed("The bridge was destroyed last night.", 5.2) == ["destroyed last night."]
    assert t.feed("The bridge was destroyed last night. Ok", 6.0) == []


def test_tracker_japanese_and_short_noise():
    t = CaptionSentenceTracker(stable_s=0.5, idle_s=1.5, min_chars=2)
    t.feed("", 0.0)
    assert t.feed("橋が\n壊された。", 0.2) == []
    assert t.feed("橋が\n壊された。 急いで", 0.8) == ["橋が壊された。"]
    assert t.feed("橋が\n壊された。 急いで！", 1.0) == []
    assert t.feed("橋が\n壊された。 急いで！", 1.6) == ["急いで！"]
    t2 = CaptionSentenceTracker(stable_s=0.1)
    t2.feed("", 0.0)
    t2.feed("A.", 0.5)
    assert t2.feed("A.", 1.0) == []  # quá ngắn


def test_reader_unavailable_off_windows(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert not is_available()
    with pytest.raises(RuntimeError, match="Live Captions"):
        LiveCaptionsReader().start()


class FakeReader:
    name = "giả"

    def __init__(self, texts, fail=None):
        self.texts = list(texts)
        self.fail = fail
        self.stopped = False
        self.last = ""

    def start(self):
        if self.fail:
            raise RuntimeError(self.fail)

    def read(self):
        if self.texts:
            self.last = self.texts.pop(0)
        return self.last

    def stop(self):
        self.stopped = True


def test_voice_translator_with_live_captions(qapp):
    from dichtat.app.voice_mode import SOURCE_CAPTIONS, VoiceTranslator
    from dichtat.core.models import ContentKind, TranslationContext
    from dichtat.engines.translate.mock import MockTranslator
    from dichtat.storage.db import Database
    from tests.test_voice import wait_for

    texts = [
        "Earlier words.",
        "Earlier words. Run to the gate.",
        "Earlier words. Run to the gate. Now",
    ]
    reader = FakeReader(texts)
    tr = MockTranslator()

    def no_audio():
        raise AssertionError("Live Captions không dùng thu âm")

    voice = VoiceTranslator(
        source_factory=no_audio,
        engine_factory=no_audio,
        translator_factory=lambda name: tr,
        db_factory=lambda: Database(":memory:"),
        captions_factory=lambda: reader,
        min_call_s=0.0,
    )
    heard, done, states = [], [], []
    voice.line_heard.connect(lambda i, t: heard.append(t))
    voice.line_translated.connect(lambda i, t: done.append(t))
    voice.state_changed.connect(states.append)
    voice.start("mock", TranslationContext(), "en", source=SOURCE_CAPTIONS)
    try:
        assert wait_for(qapp, lambda: done == ["[vi] Run to the gate."])
    finally:
        voice.stop()
    assert heard[0] == "Run to the gate." and "listening" in states and reader.stopped
    assert tr.calls[0][0].kind is ContentKind.DIALOGUE

    finished = []
    bad = VoiceTranslator(
        source_factory=no_audio,
        engine_factory=no_audio,
        translator_factory=lambda name: tr,
        db_factory=lambda: Database(":memory:"),
        captions_factory=lambda: FakeReader([], fail="Chưa đọc được chữ của Live Captions"),
    )
    bad.finished.connect(finished.append)
    bad.start("mock", TranslationContext(), None, source=SOURCE_CAPTIONS)
    try:
        assert wait_for(qapp, lambda: finished)
    finally:
        bad.stop()
    assert "Live Captions" in finished[0]


def test_recent_dialogue_sent_as_context():
    import threading

    from dichtat.app.voice_mode import VoiceTranslator
    from dichtat.context.prompt import build_user_message
    from dichtat.core.models import TranslationContext
    from dichtat.core.service import TranslationService
    from dichtat.engines.translate.mock import MockTranslator
    from dichtat.storage.db import Database

    class Spy(MockTranslator):
        def translate(self, segments, ctx):
            self.ctxs = getattr(self, "ctxs", []) + [ctx]
            return super().translate(segments, ctx)

    voice = VoiceTranslator(
        source_factory=None,
        engine_factory=None,
        translator_factory=None,
        db_factory=None,
        min_call_s=0.0,
    )
    voice.ctx = TranslationContext(content_hint="kiếm hiệp")
    spy = Spy()
    service = TranslationService(spy, Database(":memory:"))
    stop = threading.Event()
    for text in ("Brother, wait.", "Where are you going?"):
        voice._add_line(text, "en")
    voice.translate_step(service, stop)
    assert spy.ctxs[-1].recent_lines == []  # câu đầu tiên: chưa có gì trước nó
    voice._add_line("I will protect you.", "en")
    voice.translate_step(service, stop)
    ctx = spy.ctxs[-1]
    # câu trước kèm bản dịch đã hiện, để model giữ đúng xưng hô đã chọn
    assert ctx.recent_lines == [
        "Brother, wait. => [vi] Brother, wait.",
        "Where are you going? => [vi] Where are you going?",
    ]
    assert ctx.content_hint == "kiếm hiệp" and voice.ctx.recent_lines == []
    msg = build_user_message(spy.calls[-1], ctx)
    assert "kind=dialogue" in msg and "recent_context" in msg
    from dichtat.core.models import Segment

    assert "kind=dialogue" not in build_user_message([Segment(1, 1, "Menu")], TranslationContext())


def test_settings_dialog_voice_source(qapp):
    from PySide6.QtCore import QEvent

    from dichtat.app.settings import Settings
    from dichtat.app.settings_dialog import SettingsDialog

    dlg = SettingsDialog(Settings(voice_source="livecaptions"))
    try:
        assert dlg.voice_source.currentData() == "livecaptions"
        assert not dlg.voice_model.isEnabled()
        dlg.voice_source.setCurrentIndex(dlg.voice_source.findData("whisper"))
        assert dlg.voice_model.isEnabled() and dlg.collect().voice_source == "whisper"
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
