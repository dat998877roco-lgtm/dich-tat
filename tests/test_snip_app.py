import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from dichtat.app.ocr_worker import OcrWorker, lines_to_result, split_paragraphs  # noqa: E402
from dichtat.app.settings import Settings  # noqa: E402
from dichtat.core.models import OcrLine, Rect  # noqa: E402
from dichtat.render.screens import ScreenMap  # noqa: E402
from dichtat.render.selector import RegionSelector, bgra_to_qimage  # noqa: E402
from dichtat.storage.db import Database  # noqa: E402


class StaticOcr:
    name = "static"

    def __init__(self, lines=None, fail=False):
        self.lines = (
            lines
            if lines is not None
            else [
                OcrLine("Hello there,", Rect(0, 0, 100, 20)),
                OcrLine("traveler.", Rect(0, 22, 80, 20)),
                OcrLine("Quest accepted", Rect(0, 80, 120, 20)),
            ]
        )
        self.fail = fail
        self.images = []
        self.closed = False

    def recognize(self, image, lang=None):
        if self.fail:
            raise RuntimeError("Windows chưa có gói OCR cho ja")
        self.images.append(image.shape)
        return list(self.lines)

    def close(self):
        self.closed = True


def wait(qapp, cond, timeout=3.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def screen_map(qapp, scale=1.0):
    g = qapp.primaryScreen().geometry()
    lg = Rect(g.x(), g.y(), g.width(), g.height())
    ph = Rect(lg.x, lg.y, round(lg.w * scale), round(lg.h * scale))
    return ScreenMap("test", lg, ph, "estimate")


def test_lines_to_result_and_split():
    res = lines_to_result(StaticOcr().lines, "en", 12.0)
    assert res.blocks == ("Hello there, traveler.", "Quest accepted")
    assert res.text == "Hello there, traveler.\n\nQuest accepted"
    assert res.line_count == 3
    assert split_paragraphs(" a \r\n\r\n\n b\n\n") == ["a", "b"]


def test_bgra_to_qimage(qapp):
    arr = np.zeros((2, 3, 4), dtype=np.uint8)
    arr[0, 1] = (10, 20, 30, 0)  # B, G, R, A
    img = bgra_to_qimage(arr)
    assert (img.width(), img.height()) == (3, 2)
    c = img.pixelColor(1, 0)
    assert (c.red(), c.green(), c.blue(), c.alpha()) == (30, 20, 10, 255)
    with pytest.raises(ValueError):
        bgra_to_qimage(np.zeros((2, 3, 3), dtype=np.uint8))


def test_worker_direct_calls(qapp):
    created = []

    def factory(lang):
        e = StaticOcr()
        created.append((lang, e))
        return e

    from dichtat.engines.translate.mock import MockTranslator

    mock = MockTranslator()
    w = OcrWorker(factory, lambda name: mock, lambda: Database(":memory:"))
    done, failed, tr = [], [], []
    w.ocr_done.connect(lambda i, r: done.append((i, r)))
    w.ocr_failed.connect(lambda i, m: failed.append((i, m)))
    w.translate_done.connect(lambda i, t: tr.append((i, t)))
    img = np.zeros((50, 60, 4), dtype=np.uint8)
    w.recognize(1, img, "en")
    w.recognize(2, img, "en")
    w.recognize(3, img, "ja")
    assert [i for i, _ in done] == [1, 2, 3]
    assert [lang for lang, _ in created] == ["en", "ja"]  # chỉ tạo lại khi đổi ngôn ngữ
    assert created[0][1].closed
    w.translate(4, "A\n\nB", "en", "mock")
    assert tr[0][1].text == "[vi] A\n\n[vi] B"
    assert (tr[0][1].paragraphs, tr[0][1].from_cache) == (2, 0)
    w.translate(5, "A\n\nC", "en", "mock")  # A đã có trong bộ nhớ
    assert (tr[1][1].from_cache, len(mock.calls)) == (1, 2)
    assert [s.text for s in mock.calls[1]] == ["C"]
    w.translate(6, "  \n ", "en", "mock")
    assert tr[2][1].paragraphs == 0

    bad = OcrWorker(lambda lang: StaticOcr(fail=True))
    bad.ocr_failed.connect(lambda i, m: failed.append((i, m)))
    bad.recognize(9, img, "ja")
    assert failed == [(9, "Windows chưa có gói OCR cho ja")]
    no_tr = OcrWorker(factory)
    errs = []
    no_tr.translate_failed.connect(lambda i, m: errs.append(m))
    no_tr.translate(1, "x", "en", "mock")
    assert errs == ["Chưa có bộ dịch"]


def drag(widget, a, b):
    QTest.mousePress(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, a)
    QTest.mouseMove(widget, b)
    QTest.mouseRelease(widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, b)


def test_selector_drag_and_cancel(qapp):
    m = screen_map(qapp, scale=2.0)
    shot = np.zeros((m.physical.h, m.physical.w, 4), dtype=np.uint8)
    sel = RegionSelector()
    got, cancelled = [], []
    sel.selected.connect(got.append)
    sel.cancelled.connect(lambda: cancelled.append(1))

    sel.start(shot, m.physical, [m])
    assert sel.active and len(sel.windows) == 1
    w = sel.windows[0]
    drag(w, QPoint(10, 20), QPoint(110, 70))
    assert got == [Rect(m.physical.x + 20, m.physical.y + 40, 200, 100)]
    assert not sel.active

    sel.start(shot, m.physical, [m])
    w = sel.windows[0]
    drag(w, QPoint(10, 10), QPoint(12, 12))  # quá nhỏ: bỏ qua, vẫn đang chọn
    assert sel.active and len(got) == 1
    QTest.keyClick(w, Qt.Key.Key_Escape)
    assert cancelled == [1] and not sel.active

    sel.start(None, None, [m])  # không có ảnh vẫn hiện được
    QTest.mouseClick(sel.windows[0], Qt.MouseButton.RightButton)
    assert cancelled == [1, 1]


class FakeGrabber:
    def __init__(self, rect):
        self.rect = rect
        self.grabs = []

    def grab_all(self):
        return np.zeros((self.rect.h, self.rect.w, 4), dtype=np.uint8), self.rect

    def grab(self, rect):
        self.grabs.append(rect)
        return np.zeros((rect.h, rect.w, 4), dtype=np.uint8)

    def close(self):
        pass


def test_controller_end_to_end(qapp):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    saved = []
    ocr = StaticOcr()
    c = SnipController(
        qapp,
        Settings(
            translator="mock",
            auto_translate=False,
            show_result_window=True,
            watch_after_select=False,  # đếm số lần chụp: không để theo dõi vùng chụp thêm
        ),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: ocr,
        screen_maps=lambda: [m],
        save=saved.append,
        db_factory=lambda: Database(":memory:"),
    )
    statuses = []
    c.status.connect(statuses.append)
    try:
        c.repeat_region()
        assert "Chưa có vùng" in statuses[-1]

        c.select_region()
        assert c.selector.active
        drag(c.selector.windows[0], QPoint(50, 60), QPoint(250, 160))
        assert wait(qapp, lambda: "Quest accepted" in c.result.source.toPlainText())
        assert ocr.images == [(100, 200, 4)]
        assert c.settings.last_region == Rect(m.physical.x + 50, m.physical.y + 60, 200, 100)
        assert saved and saved[-1].last_region == c.settings.last_region
        assert c.result.isVisible()
        assert "3 dòng" in c.result.info.text()

        c.result.translate_btn.click()
        assert wait(qapp, lambda: c.result.translation.toPlainText().startswith("[vi] Hello"))

        c.repeat_region()
        assert wait(qapp, lambda: len(ocr.images) == 2)
        assert c._grabber.grabs == [c.settings.last_region]

        # Bật tự dịch: đọc lại vùng thì có bản dịch ngay, câu cũ lấy từ bộ nhớ
        c.result.auto_box.setChecked(True)
        assert saved[-1].auto_translate is True
        c.result.translation.clear()
        c.repeat_region()
        assert wait(qapp, lambda: "từ bộ nhớ" in c.result.tr_info.text())
        assert c.result.translation.toPlainText().startswith("[vi] Hello")
        c.set_lang("ja")  # đổi ngôn ngữ nguồn: khoá bộ nhớ khác
        assert saved[-1].ocr_lang == "ja"
    finally:
        c.stop()


def test_controller_reports_ocr_error(qapp):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    s = Settings(last_region=Rect(m.physical.x, m.physical.y, 50, 40))
    c = SnipController(
        qapp,
        s,
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(fail=True),
        screen_maps=lambda: [m],
        save=lambda _s: None,
        db_factory=lambda: Database(":memory:"),
    )
    try:
        c.repeat_region()
        assert wait(qapp, lambda: c.result.info.text().startswith("Lỗi:"))
    finally:
        c.stop()


def test_controller_translate_error_shown(qapp):
    from dichtat.app.snip_app import SnipController
    from dichtat.engines.translate.base import TranslationError

    def no_key(name):
        raise TranslationError("Chưa có API key Gemini.")

    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(last_region=Rect(m.physical.x, m.physical.y, 50, 40)),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda _s: None,
        translator_factory=no_key,
        db_factory=lambda: Database(":memory:"),
    )
    try:
        c.repeat_region()  # auto_translate mặc định bật, bộ dịch mặc định gemini
        assert wait(qapp, lambda: "Chưa có API key" in c.result.translation.toPlainText())
        assert c.result.translate_btn.isEnabled()
    finally:
        c.stop()


def test_key_dialog(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QDialogButtonBox

    from dichtat import config
    from dichtat.app.key_dialog import KeyDialog, key_status

    monkeypatch.setattr(config.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("DICHTAT_GEMINI_API_KEY", raising=False)
    assert key_status("gemini") == "Key gemini: chưa có"
    d = KeyDialog("gemini")
    save = d.buttons.button(QDialogButtonBox.StandardButton.Save)
    assert not save.isEnabled()
    d.edit.setText("AIzaSyExampleKey123456" * 3)
    assert not save.isEnabled() and "dán" in d.error_label.text().lower()
    d.edit.setText("AIzaSyExampleKey1234567890")
    assert save.isEnabled() and d.error_label.text() == ""
    save.click()
    assert d.result() == 1 and d.edit.text() == ""
    assert config.resolve_api_key("gemini") == "AIzaSyExampleKey1234567890"
    assert key_status("gemini") == "Key gemini: AIza...7890"


def test_overlay_after_auto_translate_and_toggles(qapp):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    region = Rect(m.physical.x + 100, m.physical.y + 50, 300, 120)
    saved = []
    c = SnipController(
        qapp,
        Settings(translator="mock", last_region=region),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=saved.append,
        db_factory=lambda: Database(":memory:"),
    )
    try:
        c.repeat_region()
        assert wait(qapp, lambda: len(c.overlay._items) == 2)
        assert c.overlay.isVisible() and not c.result.isVisible()
        first = c.overlay._items[0]
        assert first.text == "[vi] Hello there, traveler."
        # khung đầu tiên nằm đúng vị trí đoạn đầu (0,0) trong vùng, nới 2 px
        assert (first.x, first.y) == (100 - 2, 50 - 2)
        assert c.overlay.geometry().width() == m.logical.w

        c.toggle_overlay()
        assert not c.overlay.isVisible() and saved[-1].show_overlay is False
        c.toggle_overlay()
        assert c.overlay.isVisible()

        c.set_show_result_window(True)
        assert c.result.isVisible()
        c.set_show_result_window(False)
        assert not c.result.isVisible()
    finally:
        c.stop()


def test_overlay_flash_when_no_text(qapp):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(translator="mock", last_region=Rect(m.physical.x, m.physical.y, 80, 40)),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(lines=[]),
        screen_maps=lambda: [m],
        save=lambda _s: None,
        db_factory=lambda: Database(":memory:"),
    )
    try:
        c.repeat_region()
        assert wait(qapp, lambda: bool(c.overlay._items))
        assert "Không thấy chữ" in c.overlay._items[0].text
    finally:
        c.stop()


class ChangingGrabber(FakeGrabber):
    """Trả khung hình theo danh sách giá trị độ sáng, giữ giá trị cuối."""

    def __init__(self, rect, values):
        super().__init__(rect)
        self.values = list(values)

    def grab(self, rect):
        self.grabs.append(rect)
        v = self.values.pop(0) if len(self.values) > 1 else self.values[0]
        return np.full((rect.h, rect.w, 4), v, dtype=np.uint8)


class RegionScene:
    """Vùng chọn giả cho bộ quét: mỗi dòng chữ là một ô có giá trị điểm ảnh riêng, OCR giả
    nhận chữ theo giá trị đó (như Scene của test_window_mode)."""

    def __init__(self, region):
        self.region = region
        self.items = {}
        self.values = {}
        self.lock = threading.Lock()

    def set(self, items):
        with self.lock:
            self.items = dict(items)

    def render(self):
        frame = np.zeros((self.region.h, self.region.w, 4), dtype=np.uint8)
        frame[:, :, 3] = 255
        with self.lock:
            for text, r in self.items.items():
                value = 40 + (sum(map(ord, text)) * 7) % 200
                self.values[value] = text
                frame[r.y : r.bottom, r.x : r.right, :3] = value
        return frame


class RegionSceneGrabber:
    def __init__(self, scene):
        self.scene = scene

    def grab(self, rect):
        assert rect == self.scene.region
        return self.scene.render(), rect

    def close(self):
        pass


class RegionSceneOcr:
    name = "scene"

    def __init__(self, scene):
        self.scene = scene

    def recognize(self, image, lang=None):
        out = []
        channel = image[:, :, 0]
        for value in np.unique(channel):
            text = self.scene.values.get(int(value))
            if text is None:
                continue
            ys, xs = np.nonzero(channel == value)
            rect = Rect(int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1)
            out.append(OcrLine(text, rect))
        return out

    def close(self):
        pass


def test_region_scan_clears_old_text_at_once_and_reads_new_page(qapp):
    """Vùng chọn quét liên tục bằng bộ quét chung: trang đổi là bản dịch cũ biến mất ngay (không
    giữ tới khi có bản mới như trước), chữ mới tự đọc và dịch, không cần trang đứng yên."""
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    region = Rect(m.physical.x + 20, m.physical.y + 20, 300, 160)
    scene = RegionScene(region)
    scene.set({"Chapter one begins.": Rect(10, 10, 200, 20)})
    toggles = []
    c = SnipController(
        qapp,
        Settings(translator="mock", last_region=region, window_min_call_ms=0),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: RegionSceneOcr(scene),
        screen_maps=lambda: [m],
        save=lambda _s: None,
        db_factory=lambda: Database(":memory:"),
        window_grab_factory=lambda: RegionSceneGrabber(scene),
    )
    c.watch_toggled.connect(toggles.append)

    def shown():
        return [i.text for i in c.overlay._items]

    try:
        c.set_watch(True)
        assert toggles == [True] and c.watching
        assert wait(qapp, lambda: shown() == ["[vi] Chapter one begins."], 5000)
        scene.set({})  # sang chương mới: trang trắng lúc đang tải
        assert wait(qapp, lambda: shown() == [], 1500)
        scene.set({"Chapter two starts here.": Rect(10, 40, 220, 20)})
        assert wait(qapp, lambda: shown() == ["[vi] Chapter two starts here."], 5000)
        c.toggle_watch()
        assert toggles == [True, False] and not c.watching and shown() == []
    finally:
        c.stop()


def test_select_region_starts_watching(qapp):
    """Chọn vùng xong tự theo dõi (mặc định): chuyển cảnh là dịch lại, không cần Ctrl+Alt+W."""
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    toggles = []
    for on in (True, False):
        scene = RegionScene(Rect(0, 0, 1, 1))
        scene.set({"Hello there, traveler.": Rect(5, 5, 150, 20), "Quest": Rect(5, 60, 60, 20)})

        class SceneOrBlank:
            """Bộ quét (chọn vùng xong tự quét) chụp vùng đã chọn từ cảnh giả."""

            def __init__(self, scene=scene):
                self.scene = scene

            def grab(self, rect):
                self.scene.region = rect
                return self.scene.render(), rect

            def close(self):
                pass

        c = SnipController(
            qapp,
            Settings(translator="mock", watch_after_select=on, window_min_call_ms=0),
            FakeGrabber(m.physical),
            ocr_factory=(lambda lang, s=scene: RegionSceneOcr(s))
            if on
            else (lambda lang: StaticOcr()),
            screen_maps=lambda: [m],
            save=lambda _s: None,
            db_factory=lambda: Database(":memory:"),
            window_grab_factory=SceneOrBlank,
        )
        c.watch_toggled.connect(toggles.append)
        try:
            c.select_region()
            drag(c.selector.windows[0], QPoint(50, 60), QPoint(250, 160))
            assert wait(qapp, lambda c=c: len(c.overlay._items) == 2, 5000)
            assert c.watching is on
        finally:
            c.stop()
    assert toggles == [True]


def test_watch_needs_region(qapp):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(translator="mock"),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda _s: None,
        db_factory=lambda: Database(":memory:"),
    )
    toggles = []
    c.watch_toggled.connect(toggles.append)
    try:
        c.set_watch(True)
        assert toggles == [False] and not c.watching
    finally:
        c.stop()


class SizeAwareOcr:
    """Ảnh nhỏ: đọc thiếu chữ; ảnh phóng to 2x: đọc đủ (giống chữ game cỡ nhỏ)."""

    name = "size"

    def __init__(self):
        self.shapes = []

    def recognize(self, image, lang=None):
        self.shapes.append(image.shape[:2])
        if image.shape[0] < 100:
            return [OcrLine("Qu3st", Rect(4, 4, 40, 12))]
        return [OcrLine("Quest accepted", Rect(8, 8, 120, 24))]


def test_recognize_adaptive_upscales_small_text():
    from dichtat.app.ocr_worker import recognize_adaptive

    ocr = SizeAwareOcr()
    img = np.zeros((60, 200, 4), dtype=np.uint8)
    lines, upscaled = recognize_adaptive(ocr, img, "en")
    assert upscaled
    assert ocr.shapes == [(60, 200), (120, 400)]
    assert [ln.text for ln in lines] == ["Quest accepted"]
    assert lines[0].rect == Rect(4, 4, 60, 12)  # toạ độ chia lại theo ảnh gốc

    big = StaticOcr()  # dòng cao 20 px: không đọc lại
    recognize_adaptive(big, img, "en")
    assert len(big.images) == 1


def test_translate_queue_latest_only_and_fast_stop(qapp):
    import threading

    from dichtat.app.ocr_worker import TranslateQueue

    gate = threading.Event()
    seen = []

    class SlowWorker:
        def translate(self, req_id, text, lang, translator, ctx=None):
            seen.append(req_id)
            gate.wait(5)

        def reset_translators(self):
            seen.append("reset")

    q = TranslateQueue(SlowWorker())
    q.submit(1, "a", "en", "mock")
    assert wait(qapp, lambda: seen == [1])
    q.submit(2, "b", "en", "mock")
    q.reset()
    q.submit(3, "c", "en", "mock")
    gate.set()
    assert wait(qapp, lambda: seen == [1, "reset", 3])  # bỏ yêu cầu 2 đã cũ
    gate.clear()
    q.submit(4, "d", "en", "mock")
    assert wait(qapp, lambda: seen[-1] == 4)
    t0 = time.perf_counter()
    q.stop()  # không chờ lời gọi đang chạy
    assert time.perf_counter() - t0 < 0.1
    gate.set()


def test_controller_stop_does_not_wait_for_slow_translation(qapp):
    import threading

    from dichtat.app.snip_app import SnipController

    started, release = threading.Event(), threading.Event()

    class Slow:
        model_id = "slow"

        def translate(self, segments, ctx):
            started.set()
            release.wait(10)
            return {s.region_id: "x" for s in segments}

    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(translator="mock", last_region=Rect(m.physical.x, m.physical.y, 50, 40)),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda _s: None,
        translator_factory=lambda name: Slow(),
        db_factory=lambda: Database(":memory:"),
    )
    c.repeat_region()
    assert wait(qapp, started.is_set)
    t0 = time.perf_counter()
    c.stop()
    assert time.perf_counter() - t0 < 1.0
    release.set()


def test_starting_a_mode_shows_hidden_translations_again(qapp):
    """Bản dịch đè và cửa sổ kết quả đều tắt (người dùng lỡ bấm phím ẩn) thì bật quét vùng là
    hiện lại bản dịch đè, không để app dịch mà không hiện gì."""
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    region = Rect(m.physical.x + 20, m.physical.y + 20, 300, 160)
    scene = RegionScene(region)
    scene.set({"Chapter one begins.": Rect(10, 10, 200, 20)})
    saved = []
    c = SnipController(
        qapp,
        Settings(
            translator="mock",
            last_region=region,
            window_min_call_ms=0,
            show_overlay=False,
            show_result_window=False,
        ),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: RegionSceneOcr(scene),
        screen_maps=lambda: [m],
        save=lambda s: saved.append(s.show_overlay),
        db_factory=lambda: Database(":memory:"),
        window_grab_factory=lambda: RegionSceneGrabber(scene),
    )
    try:
        c.set_watch(True)
        assert c.settings.show_overlay and saved and saved[-1] is True
        assert wait(
            qapp, lambda: [i.text for i in c.overlay._items] == ["[vi] Chapter one begins."], 5000
        )
        c.set_watch(False)
        # có cửa sổ kết quả thì tôn trọng lựa chọn ẩn bản dịch đè
        c.set_overlay(False)
        c.settings.show_result_window = True
        c.set_watch(True)
        assert not c.settings.show_overlay
    finally:
        c.stop()


def test_test_commands_log_to_their_own_file(monkeypatch, tmp_path):
    """Lệnh --*-test không ghi vào dichtat.log: trình cài xem tệp đó để biết người dùng có đang
    dùng app không, một bài thử vừa chạy làm nó tưởng app đang được dùng."""
    import logging

    from dichtat.app import snip_app

    monkeypatch.setenv("DICHTAT_HOME", str(tmp_path))
    seen = []

    def fake_basic_config(**kw):
        seen.append(
            [Path(h.baseFilename).name for h in kw["handlers"] if hasattr(h, "baseFilename")]
        )
        for h in kw["handlers"]:
            h.close()

    monkeypatch.setattr(logging, "basicConfig", fake_basic_config)
    snip_app._setup_logging(test_run=True)
    snip_app._setup_logging()
    assert seen == [["dichtat-test.log"], ["dichtat.log"]]


def test_draft_translator_per_source_language_with_a_real_translator(qapp):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(translator="ollama", game_draft=True),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda _s: None,
        db_factory=lambda: Database(":memory:"),
    )
    try:
        d = c._draft_translator("en")
        assert d is not None and c._draft_translator("en-US") is d  # nạp model một lần
        ja = c._draft_translator("ja")  # Nhật, Trung giản thể, Hàn: qua tiếng Anh
        assert ja is not None and ja is not d and ja.model_id == "firefox-ja-en-vi"
        # Trung giản thể và phồn thể: HachimiMT dịch thẳng (phồn thể đổi sang giản thể trước).
        zh, tw = c._draft_translator("zh"), c._draft_translator("zh-tw")
        assert zh is not None and zh.model_id == "hachimi2-30-qt-zh-vi"
        assert tw is not None and tw is not zh and c._draft_translator("zh-TW") is tw
        assert c._draft_translator("vi") is None
        # Phụ đề giọng nói dùng chung bộ dịch, riêng tiếng Trung nói thì qua tiếng Anh.
        assert c._load_draft("en", spoken=True) is d
        assert c._load_draft("zh", spoken=True).model_id == "firefox-zh-en-vi"
        assert c._draft_translator("zh") is zh
        # Đọc trang và chơi game có công tắc riêng.
        scanner = c.window_scanner
        c.settings.fast_draft = False
        assert c._draft_translator("en") is d
        scanner.follow_scroll = True
        assert c._draft_translator("en") is None
        c.settings.fast_draft, c.settings.game_draft = True, False
        assert c._draft_translator("en") is d
        scanner.follow_scroll = False
        assert c._draft_translator("en") is None
        c.settings.game_draft, c.settings.translator = True, "mock"
        assert c._draft_translator("en") is None  # bài thử, chạy mẫu: không tải model
    finally:
        c.stop()


@pytest.mark.parametrize(
    ("change", "loaded"),
    [
        ({}, ["en"]),
        ({"ocr_lang": "ko"}, ["ko"]),
        ({"ocr_lang": "auto"}, ["en"]),
        ({"fast_draft": False}, []),
        ({"fast_draft": False, "game_draft": True}, ["en"]),
        ({"translator": "mock"}, []),
    ],
)
def test_draft_model_is_loaded_soon_after_start(change, loaded):
    from types import SimpleNamespace

    from dichtat.app.snip_app import SnipController

    asked, warmed = [], threading.Event()

    class Drafter:
        model_id = "nhap"

        def is_downloaded(self):
            return True

        def translate(self, segments, ctx):  # noqa: ARG002
            warmed.set()
            return {}

    def load(lang):
        asked.append(lang)
        return Drafter()

    settings = Settings(**{"translator": "ollama", "fast_draft": True, "ocr_lang": "en", **change})
    SnipController._preload_draft(SimpleNamespace(settings=settings, _load_draft=load))
    assert warmed.wait(2.0 if loaded else 0.1) == bool(loaded)
    assert asked == loaded
