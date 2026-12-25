"""Mở video, truyện khác: câu vừa dịch và tên cửa sổ cũ không còn là ngữ cảnh."""

import time

import pytest

from dichtat.app.settings import Settings
from dichtat.app.snip_app import SnipController
from dichtat.context.window_topic import CHECK_S, TopicWatcher, same_topic
from dichtat.engines.translate.mock import MockTranslator
from dichtat.storage.db import Database
from tests.test_gaps import FakeGrabber, screen_map
from tests.test_window_mode import FakeApi, Scene, make_scanner

DRAMA = "天龙八部 第12集 - YouTube - Google Chrome"
COOKING = "Cách làm cơm chiên trứng - YouTube - Google Chrome"


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("(3) Cách làm bánh mì - YouTube", "(4) Cách làm bánh mì - YouTube"),
        ("Thiên Long Bát Bộ chương 5", "Thiên Long Bát Bộ chương 6"),
        ("Chapter 5: The Fall - Solo Leveling", "Chapter 6: Red Rain - Solo Leveling"),
        ("天龙八部 第12集 - YouTube", "天龙八部 第13集 - YouTube"),
        ("ゲーム実況 その3 - ニコニコ動画", "ゲーム実況 その4 - ニコニコ動画"),
        ("Elden Ring 60 fps", "Elden Ring 58 fps"),
        ("Master Duel", "Master Duel (Not Responding)"),
        (COOKING, "New Tab - Google Chrome"),
        (COOKING, "youtube.com/watch?v=abc - Google Chrome"),
        (COOKING, ""),
    ],
)
def test_same_topic(a, b):
    assert same_topic(a, b) and same_topic(b, a)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (DRAMA, COOKING),
        ("Review laptop gaming 2026 - YouTube", "Tin tức thời sự tối nay - YouTube"),
        ("天龙八部 第12集_哔哩哔哩_bilibili", "三分钟学会炒饭 - YouTube"),
        ("겨울연가 3회 - YouTube", "김치찌개 만들기 - YouTube"),
    ],
)
def test_other_topic(a, b):
    assert not same_topic(a, b) and not same_topic(b, a)


def test_watcher_needs_to_see_the_new_title_twice():
    w = TopicWatcher()
    assert not w.look(DRAMA, 0)
    assert not w.due(CHECK_S / 2) and w.due(CHECK_S)
    assert not w.look(COOKING, 2)
    assert not w.look(DRAMA, 4)  # lướt qua thẻ khác rồi quay lại
    assert not w.look(COOKING, 6)
    assert not w.look("New Tab", 8)  # trang đang tải ở giữa: đếm lại
    assert not w.look(COOKING, 10)
    assert w.look(COOKING, 12)
    assert not w.look(COOKING, 14)


class TitleApi(FakeApi):
    name = DRAMA

    def title(self, hwnd):  # noqa: ARG002
        return self.name


@pytest.fixture
def controller(qapp):
    screen = screen_map(qapp)
    api = TitleApi()
    c = SnipController(
        qapp,
        Settings(translator="mock", ocr_lang="en"),
        FakeGrabber(screen.physical),
        screen_maps=lambda: [screen],
        save=lambda s: None,
        db_factory=lambda: Database(":memory:"),
        window_api=api,
    )
    yield c, api
    c.stop()


def test_window_mode_gets_the_new_title(controller):
    c, api = controller
    ws = c.window_scanner
    c._window_on, ws.hwnd = True, 42
    ws.set_context(c.window_context(42, "zh"))
    assert "天龙八部" in ws.ctx.content_hint
    api.name = COOKING
    ws.topic_changed.emit()
    assert "cơm chiên" in ws.ctx.content_hint
    c._window_on = False


def test_scan_loop_drops_old_lines(qapp, monkeypatch):
    monkeypatch.setattr("dichtat.context.window_topic.CHECK_S", 0.0)
    api = TitleApi()
    scanner, _ = make_scanner(Scene(), MockTranslator(), api)
    changed = []
    scanner.topic_changed.connect(lambda: changed.append(1))
    scanner.start(42, "en", "mock")
    try:
        time.sleep(0.3)
        scanner.recent.add("你竟敢闯我华山派！", "Ngươi dám xông vào phái Hoa Sơn của ta!")
        assert scanner.recent.lines()
        api.name = COOKING
        end = time.monotonic() + 5
        while scanner.recent.lines() and time.monotonic() < end:
            time.sleep(0.02)
        assert not scanner.recent.lines()
        qapp.processEvents()
        assert changed == [1]
    finally:
        scanner.stop()


def test_voice_forgets_the_old_video(controller):
    c, api = controller
    c.voice._recent.append((1, "你竟敢闯我华山派！", 0.0))
    c.voice._recent_vi[1] = "Ngươi dám xông vào phái Hoa Sơn của ta!"
    c._look_voice_topic()
    c._look_voice_topic()
    assert c.voice._recent
    api.name = COOKING
    c._look_voice_topic()
    assert c.voice._recent
    c._look_voice_topic()
    assert not c.voice._recent and not c.voice._recent_vi


def test_voice_ignores_switching_windows(controller, monkeypatch):
    """Nghe video ở nền rồi mở cửa sổ khác: vẫn là video đó."""
    c, api = controller
    c.voice._recent.append((1, "你竟敢闯我华山派！", 0.0))
    c._look_voice_topic()
    monkeypatch.setattr(api, "foreground_window", lambda: 77)
    api.name = "Báo cáo tháng 12 - Word"
    for _ in range(3):
        c._look_voice_topic()
    assert c.voice._recent
