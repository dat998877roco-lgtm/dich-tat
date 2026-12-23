import os
import time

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
        Settings(translator="mock", auto_translate=False),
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
