"""Cửa sổ Cài đặt (PR-02), áp dụng cài đặt ngay và biểu tượng khay (PR-03)."""

import os

import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent  # noqa: E402
from PySide6.QtGui import QCloseEvent, QKeySequence  # noqa: E402

from dichtat.app.settings import Settings  # noqa: E402
from dichtat.app.settings_dialog import SettingsDialog, validate_hotkeys  # noqa: E402
from dichtat.engines.translate.base import TranslationError  # noqa: E402
from dichtat.platform.hotkey import hotkey_label  # noqa: E402
from dichtat.render.overlay import DisplayMode  # noqa: E402
from dichtat.storage.db import Database  # noqa: E402
from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map  # noqa: E402

HOTKEYS = {
    "hotkey_select": "Ctrl+Alt+D",
    "hotkey_repeat": "Ctrl+Alt+R",
    "hotkey_overlay": "Ctrl+Alt+H",
    "hotkey_watch": "Ctrl+Alt+W",
    "hotkey_window": "Ctrl+Alt+G",
}


@pytest.fixture
def make_dialog(qapp):
    """Tạo SettingsDialog và luôn đóng, xoá nó khi xong bài.

    Để dialog không cha sống tới lúc thoát làm Python trên Windows đổ khi tắt (0xC0000409).
    """
    made = []

    def make(*args, **kwargs):
        dlg = SettingsDialog(*args, **kwargs)
        made.append(dlg)
        return dlg

    yield make
    for dlg in made:
        dlg.close()
        dlg.deleteLater()
    # xoá ngay, không đợi lúc thoát
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    qapp.processEvents()


def test_validate_hotkeys():
    assert validate_hotkeys(HOTKEYS) is None
    err = validate_hotkeys({**HOTKEYS, "hotkey_window": "ctrl+alt+d"})  # trùng, khác hoa thường
    assert err and "trùng" in err and "Chọn vùng" in err
    err = validate_hotkeys({**HOTKEYS, "hotkey_watch": "W"})  # thiếu phím bổ trợ
    assert err and "Tự đọc lại" in err and "không hợp lệ" in err
    assert validate_hotkeys({**HOTKEYS, "hotkey_repeat": ""})  # ô bị xoá trắng


def test_hotkey_label_never_raises():
    assert hotkey_label("ctrl+alt+d") == "Ctrl+Alt+D"
    assert hotkey_label("sai") == "sai"


def test_dialog_collect_and_save(make_dialog):
    s = Settings(translator="gemini", overlay_opacity_pct=92, window_min_call_ms=4000)
    dlg = make_dialog(s)
    assert dlg.collect() == s  # không sửa gì thì không đổi gì
    dlg.translator.setCurrentIndex(dlg.translator.findData("ollama"))
    dlg.gemini_model.setCurrentText("  ")  # để trống: giữ model cũ
    dlg.ollama_model.setCurrentText("qwen3.5:4b")
    dlg.local_fallback.setChecked(False)
    dlg.min_call.setValue(7)
    dlg.mode.setCurrentIndex(dlg.mode.findData("bilingual"))
    dlg.opacity.setValue(55)
    dlg.font_max.setValue(30)
    assert dlg.font_min.value() == 12  # mặc định
    dlg.font_min.setValue(14)
    dlg.hint_from_title.setChecked(False)
    assert dlg.watch_after_select.isChecked()  # mặc định: chọn vùng xong tự theo dõi
    dlg.watch_after_select.setChecked(False)
    assert not dlg.subtitle_only.isChecked()  # mặc định: dịch cả menu game
    dlg.subtitle_only.setChecked(True)
    dlg.hotkeys["hotkey_window"].setKeySequence(QKeySequence("Ctrl+Shift+G"))
    new = dlg.collect()
    assert new.translator == "ollama" and new.gemini_model == s.gemini_model
    assert new.ollama_model == "qwen3.5:4b" and new.local_fallback is False
    assert new.window_min_call_ms == 7000
    assert (new.overlay_mode, new.overlay_opacity_pct, new.overlay_font_max_px) == (
        "bilingual",
        55,
        30,
    )
    assert new.hotkey_window == "Ctrl+Shift+G"
    assert new.overlay_font_min_px == 14 and new.hint_from_title is False
    assert new.watch_after_select is False and new.subtitle_only is True
    assert dlg.opacity_label.text() == "55%"
    dlg._save()
    assert dlg.result_settings() == new and dlg.result() == SettingsDialog.DialogCode.Accepted


def test_dialog_rejects_duplicate_hotkey(make_dialog):
    dlg = make_dialog(Settings())
    dlg.hotkeys["hotkey_repeat"].setKeySequence(QKeySequence("Ctrl+Alt+D"))
    dlg._save()
    assert dlg.result_settings() is None
    assert "trùng" in dlg.error.text()


def test_dialog_keeps_unknown_translator(make_dialog):
    dlg = make_dialog(Settings(translator="mock"))
    assert dlg.collect().translator == "mock"


def test_dialog_refresh_models(make_dialog):
    dlg = make_dialog(
        Settings(ollama_model="gemma4:e2b"),
        list_local_models=lambda: ["qwen3.5:4b", "gemma4:e2b"],
    )
    dlg._refresh_models()
    assert dlg.ollama_model.count() == 2 and dlg.ollama_model.currentText() == "gemma4:e2b"
    assert "2 model" in dlg.model_note.text()

    def fail():
        raise TranslationError("Chưa mở Ollama (bộ dịch trên máy).")

    dlg2 = make_dialog(Settings(), list_local_models=fail)
    dlg2._refresh_models()
    assert "Chưa mở Ollama" in dlg2.model_note.text()
    assert dlg2.ollama_model.currentText() == Settings().ollama_model  # giữ nguyên


def _controller(qapp, saved, **kw):
    from dichtat.app.snip_app import SnipController

    m = screen_map(qapp)
    return SnipController(
        qapp,
        Settings(translator="mock", **kw),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=saved.append,
        db_factory=lambda: Database(":memory:"),
    )


def test_controller_apply_settings(qapp):
    from dataclasses import replace

    saved = []
    c = _controller(qapp, saved)
    try:
        assert c.overlay.mode is DisplayMode.REPLACE
        resets = []
        c.reset_translators = lambda: resets.append(1)
        new = replace(
            c.settings,
            overlay_mode="bilingual",
            overlay_opacity_pct=50,
            overlay_font_max_px=20,
            overlay_font_min_px=14,
            window_min_call_ms=9000,
        )
        c.apply_settings(new)
        assert c.overlay.mode is DisplayMode.BILINGUAL
        assert c.overlay.opacity == pytest.approx(0.5)
        assert c.overlay.max_font_px == 20 and c.overlay.min_font_px == 14
        assert c.window_scanner.gate.min_interval_s == pytest.approx(9.0)
        assert saved[-1] == new and c.settings == new
        assert resets == []  # bộ dịch không đổi: không nạp lại
        c.apply_settings(replace(new, ollama_model="qwen3.5:4b"))
        assert resets == [1]
        # giá trị lạ/ngoài khoảng không làm hỏng overlay
        c.apply_settings(replace(new, overlay_mode="xyz", overlay_opacity_pct=5))
        assert c.overlay.mode is DisplayMode.REPLACE and c.overlay.opacity == pytest.approx(0.3)
    finally:
        c.stop()


class FakeHotkeys:
    def __init__(self, fail=()):
        self.registered = {}
        self.fail = set(fail)

    def register(self, name, text):
        if text in self.fail:
            return f"Phím {text} đang bị app khác giữ"
        self.registered[name] = text
        return None

    def unregister_all(self):
        self.registered.clear()


def test_main_window_apply_settings_reregisters_hotkeys(qapp):
    from dataclasses import replace

    from dichtat.app.snip_app import MainWindow, register_hotkeys

    saved = []
    c = _controller(qapp, saved)
    hk = FakeHotkeys(fail={"Ctrl+Alt+F9"})
    assert register_hotkeys(hk, c.settings) == []
    win = MainWindow(c, [], ["en"], hk)
    try:
        c.reset_translators = lambda: None
        assert "Ctrl+Alt+G" in win.game_box.text()
        errs = win.apply_settings(replace(c.settings, hotkey_window="Ctrl+Shift+G"))
        assert errs == [] and hk.registered["window"] == "Ctrl+Shift+G"
        assert len(hk.registered) == 7
        assert "Ctrl+Shift+G" in win.game_box.text()
        errs = win.apply_settings(replace(c.settings, hotkey_select="Ctrl+Alt+F9"))
        assert errs and "Ctrl+Alt+F9" in win.hotkey_warn.text()
        assert not win.hotkey_warn.isHidden()
        # đổi thứ khác phím tắt: không đăng ký lại
        hk.registered["marker"] = "x"
        win.apply_settings(replace(c.settings, overlay_opacity_pct=60))
        assert "marker" in hk.registered
    finally:
        win.deleteLater()
        c.stop()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_tray_menu_and_close_to_tray(qapp):
    from dichtat.app.snip_app import MainWindow
    from dichtat.app.tray import TrayIcon, app_icon

    assert not app_icon().isNull()
    saved = []
    c = _controller(qapp, saved)
    shown, opened, quits = [], [], []
    tray = TrayIcon(c, lambda: shown.append(1), lambda: opened.append(1), lambda: quits.append(1))
    win = MainWindow(c, [], ["en"], None)
    try:
        notes = []
        tray.notify = notes.append
        win.attach_tray(tray)
        assert "Ctrl+Alt+G" in tray.window_action.text()
        # công tắc trong menu đi theo trạng thái app
        c.set_overlay(False)
        assert not tray.overlay_action.isChecked()
        c.window_toggled.emit(True)
        assert tray.window_action.isChecked()
        c.window_toggled.emit(False)
        # đóng cửa sổ: thu xuống khay, chỉ nhắc một lần
        win.show()
        for _ in range(2):
            ev = QCloseEvent()
            win.closeEvent(ev)
            assert not ev.isAccepted() and not win.isVisible()
            win.show()
        assert len(notes) == 1
        assert ev.type() == QEvent.Type.Close
    finally:
        win._quitting = True
        win.hide()
        win.deleteLater()
        tray.hide()
        tray.icon.deleteLater()
        c.stop()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
