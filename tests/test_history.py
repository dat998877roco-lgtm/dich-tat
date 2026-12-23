"""Lịch sử dịch: tìm (không phân biệt hoa thường tiếng Việt), sửa bản dịch, sao chép, xoá."""

from __future__ import annotations

import time

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt  # noqa: E402

from dichtat.context.normalize import normalize_text  # noqa: E402
from dichtat.storage.db import Database  # noqa: E402


@pytest.fixture
def filled_db():
    db = Database(":memory:")
    db.history_add("default", "The bridge to the north", "Cây cầu phía bắc")
    db.history_add("profile:Kiếm hiệp", "Brother, wait!", "Huynh, đợi đã!")
    db.history_add("default", "Sale 50% off_now", "Giảm 50%")
    return db


def test_db_history_search_and_update(filled_db):
    db = filled_db
    assert [e.source_text for e in db.history_search()][0] == "Sale 50% off_now"  # mới nhất trước
    assert [e.translated for e in db.history_search("CẦU")] == ["Cây cầu phía bắc"]
    assert [e.source_text for e in db.history_search("brother")] == ["Brother, wait!"]
    assert [e.source_text for e in db.history_search("50%")] == ["Sale 50% off_now"]
    assert db.history_search("không có") == []
    assert len(db.history_search("", limit=2)) == 2
    e = db.history_search("brother")[0]
    db.history_update(e.entry_id, "Huynh, chờ đã!")
    assert db.history_search("brother")[0].translated == "Huynh, chờ đã!"


def make(qapp, db):
    from dichtat.app.history_dialog import HistoryDialog

    return HistoryDialog(db, clock=time.time)


def close(qapp, dlg):
    dlg.close()
    dlg.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_dialog_lists_searches_and_corrects(qapp, filled_db):
    from dichtat.app.history_dialog import COL_PROFILE, COL_SOURCE, COL_TRANSLATED

    dlg = make(qapp, filled_db)
    try:
        assert dlg.table.rowCount() == 3 and "3 câu" in dlg.status.text()
        assert dlg.table.item(1, COL_PROFILE).text() == "Kiếm hiệp"
        assert dlg.table.item(0, COL_PROFILE).text() == "Mặc định"
        dlg.search.setText("huynh")
        dlg.refresh()  # không chờ hẹn giờ
        assert dlg.table.rowCount() == 1
        assert dlg.table.item(0, COL_SOURCE).text() == "Brother, wait!"
        # sửa bản dịch: lưu bản sửa cho đúng hồ sơ, lần sau dùng bản sửa
        dlg.table.item(0, COL_TRANSLATED).setText("Huynh, chờ đệ với!")
        got = filled_db.correction_get("profile:Kiếm hiệp", normalize_text("Brother, wait!"))
        assert got == "Huynh, chờ đệ với!"
        assert "Đã lưu bản sửa" in dlg.status.text()
        # để trống: trả lại bản cũ, không lưu
        dlg.table.item(0, COL_TRANSLATED).setText("  ")
        assert dlg.table.item(0, COL_TRANSLATED).text() == "Huynh, chờ đệ với!"
        # nguồn không sửa được
        assert not (dlg.table.item(0, COL_SOURCE).flags() & Qt.ItemFlag.ItemIsEditable)
        dlg.table.selectRow(0)
        assert dlg.copy_selected(COL_TRANSLATED) == "Huynh, chờ đệ với!"
        from PySide6.QtGui import QGuiApplication

        assert QGuiApplication.clipboard().text() == "Huynh, chờ đệ với!"
        dlg.search.setText("zzz")
        dlg.refresh()
        assert dlg.table.rowCount() == 0 and "Không có câu nào khớp" in dlg.status.text()
        assert dlg.copy_selected(COL_SOURCE) == ""
        dlg.clear_history()
        dlg.search.setText("")
        dlg.refresh()
        assert dlg.status.text() == "Chưa có lịch sử dịch"
        # bản sửa vẫn giữ sau khi xoá lịch sử
        assert filled_db.correction_get("profile:Kiếm hiệp", normalize_text("Brother, wait!"))
    finally:
        close(qapp, dlg)


def test_correction_used_by_translation_service(filled_db):
    from dichtat.core.models import Segment, TranslationContext
    from dichtat.core.service import TranslationService
    from dichtat.engines.translate.mock import MockTranslator

    filled_db.correction_put("default", normalize_text("The bridge to the north"), "Cầu phương Bắc")
    tr = MockTranslator()
    out = TranslationService(tr, filled_db).translate(
        [Segment(1, 1, "The bridge to the north")], TranslationContext()
    )
    assert out[0].text == "Cầu phương Bắc" and tr.calls == []


def test_dialog_reports_db_error(qapp):
    class Broken:
        def history_search(self, q, limit):
            raise OSError("database is locked")

    dlg = make(qapp, Broken())
    try:
        assert "database is locked" in dlg.status.text()
    finally:
        close(qapp, dlg)


def test_main_window_opens_history(qapp, monkeypatch):
    from dichtat.app import snip_app
    from tests.test_settings_dialog import _controller

    c = _controller(qapp, [])
    win = snip_app.MainWindow(c, [], ["en"])
    opened = []

    class FakeDlg:
        def __init__(self, db, parent):
            opened.append(db)

        def exec(self):
            return 0

        def deleteLater(self):
            pass

    monkeypatch.setattr(snip_app, "HistoryDialog", FakeDlg)
    try:
        win.open_history()
        win.open_history()
        assert len(opened) == 2 and opened[0] is opened[1] is c.history_db()
        assert win._history_dlg is None
    finally:
        win.close()
        c.stop()
        win.deleteLater()
        c.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
