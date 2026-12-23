"""Dịch chữ được chép vào clipboard (công cụ móc chữ của game, Ctrl+C)."""

from __future__ import annotations

import pytest

from dichtat.app.clipboard_mode import ClipboardWatcher, clean_clip_text
from dichtat.storage.db import Database
from tests.test_voice import FakeEngine, FakeSource, make_voice, wait_for


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("ここここんんんんににににちちちちはははは", "こんにちは"),  # mỗi ký tự lặp 4 lần
        ("ここんんににちちはは", "こんにちは"),  # lặp 2 lần
        ("こんにちはこんにちは", "こんにちは"),  # cả câu lặp
        ("「おはよう」「おはよう」", "「おはよう」"),
        ("Hello there. Hello there.", "Hello there."),
        ("  お前は\n  誰だ？ ", "お前は誰だ？"),  # chữ Nhật ngắt dòng: nối liền
        ("Wait,\r\nwhat?", "Wait, what?"),  # chữ Latin ngắt dòng: thêm khoảng trắng
        ("a\u3000\tb", "a b"),
        ("12345 ...", ""),  # không có chữ cái
        ("   ", ""),
        ("ああ", "ああ"),  # chữ thật ngắn không bị cắt nhầm
        ("Oo", "Oo"),
        ("bookkeeper", "bookkeeper"),
        ("Look, look", "Look, look"),
    ],
)
def test_clean_clip_text(raw, clean):
    assert clean_clip_text(raw) == clean


@pytest.fixture
def clipboard(qapp):
    cb = qapp.clipboard()
    cb.setText("chữ có sẵn trước khi bật")
    yield cb
    cb.clear()


def collect(qapp, watcher):
    got, skipped = [], []
    watcher.text_copied.connect(got.append)
    watcher.skipped.connect(skipped.append)
    return got, skipped


def test_watcher_emits_cleaned_new_text_once(qapp, clipboard):
    w = ClipboardWatcher(clipboard, debounce_ms=10)
    got, skipped = collect(qapp, w)
    w.start()
    try:
        qapp.processEvents()
        assert got == []  # chữ có sẵn lúc bật không dịch
        clipboard.setText("お前は\n誰だ？")
        assert wait_for(qapp, lambda: got == ["お前は誰だ？"])
        clipboard.setText("お前は誰だ？")  # trùng câu vừa dịch: bỏ
        clipboard.setText("12345")  # không có chữ: bỏ
        wait_for(qapp, lambda: False, timeout=0.1)
        assert got == ["お前は誰だ？"]
        # công cụ móc chữ chép liền vài lần: chỉ lấy lần cuối
        clipboard.setText("Who")
        clipboard.setText("Who are")
        clipboard.setText("Who are you?")
        assert wait_for(qapp, lambda: len(got) == 2)
        wait_for(qapp, lambda: False, timeout=0.1)
        assert got[-1] == "Who are you?" and len(got) == 2
        long_text = " ".join(f"word{i}" for i in range(100))  # cả trang, không phải câu thoại
        clipboard.setText(long_text)
        assert wait_for(qapp, lambda: len(skipped) == 1)
        assert f"{len(long_text)} ký tự" in skipped[0] and len(got) == 2
    finally:
        w.stop()
    clipboard.setText("Sau khi tắt")
    wait_for(qapp, lambda: False, timeout=0.1)
    assert len(got) == 2 and not w.active
    w.stop()  # tắt lần nữa: không lỗi


def test_watcher_ignores_own_copies(qapp, clipboard):
    own = [True]
    w = ClipboardWatcher(clipboard, debounce_ms=10, owns=lambda: own[0])
    got, _ = collect(qapp, w)
    w.start()
    try:
        clipboard.setText("Bản dịch app tự chép")
        wait_for(qapp, lambda: False, timeout=0.1)
        assert got == []
        own[0] = False
        clipboard.setText("Line from the game")
        assert wait_for(qapp, lambda: got == ["Line from the game"])
    finally:
        w.stop()


def test_text_source_translates_added_lines(qapp):
    from dichtat.app.voice_mode import SOURCE_TEXT
    from dichtat.core.models import TranslationContext

    clip, _ = make_voice(FakeSource([]), FakeEngine([]))
    heard, done, states = [], [], []
    clip.line_heard.connect(lambda i, t: heard.append(t))
    clip.line_translated.connect(lambda i, t: done.append(t))
    clip.state_changed.connect(states.append)
    assert not clip.add_text("Hello")  # chưa bật
    clip.start("mock", TranslationContext(), None, SOURCE_TEXT)
    try:
        assert states == ["loading", "listening"] and clip.running
        assert not clip.add_text("   ")
        assert clip.add_text("Hello, traveler.")
        assert clip.add_text("Follow me.")
        assert wait_for(qapp, lambda: len(done) == 2)
    finally:
        clip.stop()
    assert heard == ["Hello, traveler.", "Follow me."]
    assert sorted(done) == ["[vi] Follow me.", "[vi] Hello, traveler."]
    assert states[-1] == "stopped" and not clip.running
    assert not clip.add_text("Sau khi tắt")


def test_controller_clipboard_mode(qapp):
    from PySide6.QtCore import QEvent

    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import SnipController
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map

    m = screen_map(qapp)
    voice, _ = make_voice(FakeSource([]), FakeEngine([]))
    clip, _ = make_voice(FakeSource([]), FakeEngine([]))
    c = SnipController(
        qapp,
        Settings(translator="mock", window_min_call_ms=4000),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda s: None,
        db_factory=lambda: Database(":memory:"),
        voice=voice,
        clip=clip,
    )
    assert c._clip_min_call_s(c.settings) == 2.0
    c.clip_watcher._timer.setInterval(10)
    c.clip_watcher._owns = lambda: False
    toggled, status = [], []
    c.clip_toggled.connect(toggled.append)
    c.status.connect(status.append)
    cb = qapp.clipboard()
    try:
        c.toggle_clipboard()
        assert c.clipboard_mode() and toggled == [True] and c.subtitles.isVisible()
        assert "Ctrl+Alt+C" in status[-1]
        cb.setText("Behind you!")
        assert wait_for(qapp, lambda: ("[vi] Behind you!", True) in c.subtitles.paint_blocks())
        # bật giọng nói thì tắt clipboard (dùng chung khung phụ đề), và ngược lại
        c.set_voice(True)
        assert c.voice_mode() and not c.clipboard_mode() and toggled == [True, False]
        assert not c.clip_watcher.active
        c.set_clipboard(True)
        assert c.clipboard_mode() and not c.voice_mode()
        assert "tắt dịch giọng nói" in " ".join(status)
        # luồng dịch tự dừng vì lỗi: tắt chế độ và báo lý do
        c.clip.finished.emit("hết hạn mức")
        assert not c.clipboard_mode() and status[-1] == "hết hạn mức"
        assert not c.subtitles.isVisible()
        c.stop_clipboard()  # tắt lần nữa: không làm gì
        assert toggled[-1] is False
    finally:
        c.stop()
        cb.clear()
        c.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
