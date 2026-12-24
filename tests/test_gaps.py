"""Bổ sung test cho các nhánh chưa được thử (rà soát 23/12): chọn bộ dịch, đếm ngược,
thông báo trên game, chế độ theo dõi, lưu cài đặt lỗi, dọn lịch sử, vẽ màn chọn vùng."""

import os
import time

import numpy as np
import pytest

from dichtat.storage.db import Database

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dichtat.app.settings import Settings  # noqa: E402
from dichtat.core.models import Rect  # noqa: E402
from dichtat.engines.translate.base import TranslationError  # noqa: E402
from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map, wait  # noqa: E402


# ----------------------------------------------------------------- chọn bộ dịch
def test_build_translator_branches(monkeypatch):
    from dichtat.app import snip_app
    from dichtat.engines.translate import gemini as gem
    from dichtat.engines.translate.mock import MockTranslator
    from dichtat.engines.translate.ollama import FallbackTranslator, OllamaTranslator

    s = Settings(ollama_model="gemma4:e2b")
    assert isinstance(snip_app.build_translator("mock", s), MockTranslator)
    local = snip_app.build_translator("ollama", s)
    assert isinstance(local, OllamaTranslator)
    with pytest.raises(TranslationError, match="không hỗ trợ"):
        snip_app.build_translator("deepl", s)

    def no_key(*a, **k):
        raise TranslationError("Chưa có key Gemini")

    monkeypatch.setattr(gem, "GeminiTranslator", no_key)
    # thiếu key mà bật dịch dự phòng trên máy: dùng luôn Ollama
    assert isinstance(snip_app.build_translator("gemini", s), OllamaTranslator)
    s_off = Settings(local_fallback=False)
    with pytest.raises(TranslationError, match="Chưa có key"):
        snip_app.build_translator("gemini", s_off)

    class FakeGemini(MockTranslator):
        def __init__(self, **kw):
            super().__init__()
            self.kw = kw

    monkeypatch.setattr(gem, "GeminiTranslator", FakeGemini)
    tr = snip_app.build_translator("gemini", s)
    assert isinstance(tr, FallbackTranslator)
    assert isinstance(snip_app.build_translator("gemini", s_off), FakeGemini)


# ----------------------------------------------------------------- dọn dữ liệu
def test_history_prune_and_prune_database(caplog):
    from dichtat.app.snip_app import prune_database

    db = Database(":memory:")
    for i in range(12):
        db.history_add("default", f"src {i}", f"dst {i}")
    assert db.history_prune(5) == 7
    assert [r[1] for r in db.history_recent(10)] == [f"src {i}" for i in range(11, 6, -1)]
    assert db.history_prune(5) == 0
    with pytest.raises(ValueError):
        db.history_prune(-1)
    prune_database(db, keep_history=2)
    assert len(db.history_recent(10)) == 2

    class Broken:
        def history_prune(self, keep):
            raise OSError("đĩa đầy")

    prune_database(Broken())  # không được làm hỏng việc mở app
    assert "Không dọn được lịch sử" in caplog.text


# ----------------------------------------------------------------- bộ điều khiển
def _controller(qapp, saved, **kw):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    keys = ("window_api", "window_countdown_ms", "window_wait_s", "window_grab_factory")
    extra = {k: kw.pop(k) for k in list(kw) if k in keys}
    return SnipController(
        qapp,
        Settings(translator="mock", **kw),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=saved.append,
        db_factory=lambda: Database(":memory:"),
        **extra,
    )


class _Api:
    def __init__(self):
        self.fg = 42

    def foreground_window(self):
        return self.fg

    def is_own(self, hwnd):
        return hwnd == 7

    def alive(self, hwnd):
        return True

    def is_foreground(self, hwnd):
        return True

    def rect(self, hwnd):
        return Rect(100, 50, 480, 320)

    def title(self, hwnd):
        return "Game"

    def exe_name(self, hwnd):
        return "game.exe"


def test_set_window_waits_for_game_and_cancel(qapp):
    saved = []
    api = _Api()
    api.fg = 7  # bấm ô đánh dấu: cửa sổ app đang được chọn
    api.is_shell = lambda hwnd: hwnd == 5  # thanh tác vụ
    c = _controller(qapp, saved, window_api=api, window_countdown_ms=50, window_wait_s=0.6)
    started = []
    c.start_window = lambda hwnd=None: started.append(hwnd) or True
    statuses = []
    toggles = []
    c.status.connect(statuses.append)
    c.window_toggled.connect(toggles.append)
    try:
        c.set_window(True)
        assert "Bấm vào cửa sổ game" in statuses[-1] and started == []
        c.set_window(False)  # đổi ý trong lúc chờ: không bật
        api.fg = 42
        time.sleep(0.2)
        qapp.processEvents()
        assert started == []

        # Chờ tới khi game được chọn (không giới hạn 3 giây như trước); thanh tác vụ không tính
        api.fg = 7
        c.set_window(True)
        for _ in range(3):
            time.sleep(0.1)
            qapp.processEvents()
        api.fg = 5
        for _ in range(3):
            time.sleep(0.1)
            qapp.processEvents()
        assert started == []
        api.fg = 42
        assert wait(qapp, lambda: started == [None], 2)

        # Quá thời gian chờ mà không chọn game: thôi chờ, bỏ đánh dấu
        started.clear()
        api.fg = 7
        c.set_window(True)
        assert wait(qapp, lambda: toggles and toggles[-1] is False, 3)
        assert started == [] and "đã thôi chờ" in statuses[-1]
    finally:
        c.stop()


def test_window_notice_on_game_expires(qapp, monkeypatch):
    saved = []
    c = _controller(qapp, saved, window_api=_Api())
    try:
        c._window_on = True
        c._window_active = True
        c.window_scanner.window_rect = lambda: Rect(100, 50, 480, 320)
        c.window_scanner.snapshot = lambda: []
        statuses = []
        c.status.connect(statuses.append)
        c._on_window_notice("Gemini bận, thử lại sau 3 s", False)
        assert statuses[-1].startswith("Gemini bận") and c.window_notice_text() is None
        c._on_window_notice("Hết lượt Gemini hôm nay", True)
        assert c.window_notice_text() == "Hết lượt Gemini hôm nay"
        assert [it.text for it in c.overlay._items] == ["Hết lượt Gemini hôm nay"]
        # hết 5 giây: thông báo tự biến mất ở lần vẽ sau
        text, flag, _ = c._window_notice
        c._window_notice = (text, flag, time.monotonic() - 1)
        c._render_window()
        assert c._window_notice is None and c.overlay._items == []
        c._on_window_active(False)  # chuyển sang cửa sổ khác: lớp phủ ẩn
        assert not c.overlay.isVisible()
    finally:
        c._window_on = False
        c.stop()


def test_region_scan_survives_capture_errors(qapp, caplog):
    """Chụp vùng lỗi (màn hình khoá): chỉ ghi log, bộ quét vẫn chạy, tắt được bình thường."""

    class BrokenGrabber:
        def grab(self, rect):
            raise OSError("màn hình bị khoá")

        def close(self):
            pass

    saved = []
    region = Rect(10, 10, 100, 40)
    c = _controller(qapp, saved, last_region=region, window_grab_factory=BrokenGrabber)
    try:
        c.set_watch(True)
        assert c.watching and c.window_scanner.target_kind == "region"
        deadline = time.monotonic() + 2.0
        while "Không chụp được" not in caplog.text and time.monotonic() < deadline:
            qapp.processEvents()
            time.sleep(0.02)
        assert "Không chụp được" in caplog.text and c.window_scanner.running
        c.set_watch(False)
        assert not c.watching and not c.window_scanner.running
    finally:
        c.stop()


def test_persist_error_is_logged(qapp, caplog):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)

    def fail(_s):
        raise OSError("không ghi được settings.json")

    c = SnipController(
        qapp,
        Settings(translator="mock"),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=fail,
        db_factory=lambda: Database(":memory:"),
    )
    try:
        c.set_lang("ja")  # lưu lỗi: chỉ ghi log
        assert c.settings.ocr_lang == "ja" and "Không lưu được cài đặt" in caplog.text
    finally:
        c.stop()


def test_select_region_capture_error(qapp):
    saved = []
    c = _controller(qapp, saved)
    statuses = []
    c.status.connect(statuses.append)

    def boom():
        raise OSError("không chụp được")

    c._grabber.grab_all = boom
    try:
        c.select_region()
        assert "Không chụp được màn hình" in statuses[-1] and not c.selector.active
    finally:
        c.stop()


def test_selector_paints_hint_and_selection(qapp):
    from PySide6.QtCore import QPoint

    from dichtat.render.selector import RegionSelector

    m = screen_map(qapp)
    sel = RegionSelector()
    shot = np.full((m.physical.h, m.physical.w, 4), 200, dtype=np.uint8)
    sel.start(shot, m.physical, [m])
    try:
        win = sel.windows[0]
        assert not win.grab().isNull()  # vẽ màn mờ + dòng hướng dẫn
        win._start, win._end = QPoint(20, 30), QPoint(220, 130)
        img = win.grab().toImage()
        inside = img.pixelColor(100, 80)
        outside = img.pixelColor(5, 5)
        assert inside.lightness() > outside.lightness()  # vùng chọn sáng, ngoài bị tô tối
    finally:
        sel.cancel()
