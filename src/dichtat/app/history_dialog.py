"""Cửa sổ lịch sử dịch: tìm câu đã dịch, sao chép, sửa bản dịch.

Sửa ô "Bản dịch" rồi Enter: bản sửa được lưu làm bản dịch chuẩn cho đúng câu đó trong cùng hồ sơ
game; lần sau gặp lại câu này app dùng bản sửa, không gọi model.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from dichtat.context.normalize import normalize_text
from dichtat.storage.db import Database, HistoryEntry

log = logging.getLogger(__name__)

COL_TIME, COL_PROFILE, COL_SOURCE, COL_TRANSLATED = range(4)


def profile_label(profile_name: str) -> str:
    if profile_name.startswith("profile:"):
        return profile_name[len("profile:") :]
    return "Mặc định" if profile_name == "default" else profile_name


class HistoryDialog(QDialog):
    def __init__(
        self,
        db: Database,
        parent: QWidget | None = None,
        limit: int = 300,
        clock: Callable[[], float] = time.time,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Lịch sử dịch")
        self.resize(820, 520)
        self._db = db
        self._limit = limit
        self._clock = clock
        self._entries: list[HistoryEntry] = []
        self._filling = False

        self.search = QLineEdit()
        self.search.setPlaceholderText("Tìm trong chữ gốc hoặc bản dịch...")
        self.search.setClearButtonEnabled(True)
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(250)
        self._debounce.timeout.connect(self.refresh)
        self.search.textChanged.connect(lambda _t: self._debounce.start())

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Lúc", "Hồ sơ", "Chữ gốc", "Bản dịch"])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(COL_TIME, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(COL_PROFILE, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(COL_SOURCE, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_TRANSLATED, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setWordWrap(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.itemChanged.connect(self._on_item_changed)

        hint = QLabel(
            "Bấm đúp vào ô Bản dịch để sửa, Enter để lưu. Lần sau gặp đúng câu này (cùng hồ sơ "
            "game), app dùng bản đã sửa."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        self.status = QLabel("")

        copy_tr = QPushButton("Sao chép bản dịch")
        copy_tr.clicked.connect(lambda: self.copy_selected(COL_TRANSLATED))
        copy_src = QPushButton("Sao chép chữ gốc")
        copy_src.clicked.connect(lambda: self.copy_selected(COL_SOURCE))
        clear = QPushButton("Xoá toàn bộ lịch sử...")
        clear.clicked.connect(self._confirm_clear)
        close = QPushButton("Đóng")
        close.clicked.connect(self.accept)
        buttons = QHBoxLayout()
        for b in (copy_tr, copy_src, clear):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(close)

        layout = QVBoxLayout(self)
        layout.addWidget(self.search)
        layout.addWidget(self.table, 1)
        layout.addWidget(hint)
        layout.addWidget(self.status)
        layout.addLayout(buttons)
        self.refresh()

    # ----- nội dung -----
    def _time_text(self, ts: float) -> str:
        now = self._clock()
        fmt = "%H:%M" if time.localtime(ts)[:3] == time.localtime(now)[:3] else "%d/%m %H:%M"
        return time.strftime(fmt, time.localtime(ts))

    def refresh(self) -> None:
        try:
            self._entries = self._db.history_search(self.search.text(), self._limit)
        except Exception as e:  # noqa: BLE001 - DB khoá/hỏng: báo trên cửa sổ
            log.exception("Đọc lịch sử lỗi")
            self.status.setText(f"Không đọc được lịch sử: {e}")
            return
        self._filling = True
        try:
            self.table.setRowCount(len(self._entries))
            for row, e in enumerate(self._entries):
                for col, text in (
                    (COL_TIME, self._time_text(e.created_at)),
                    (COL_PROFILE, profile_label(e.profile_name)),
                    (COL_SOURCE, e.source_text),
                    (COL_TRANSLATED, e.translated),
                ):
                    item = QTableWidgetItem(text)
                    if col != COL_TRANSLATED:
                        item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.table.setItem(row, col, item)
            self.table.resizeRowsToContents()
        finally:
            self._filling = False
        q = self.search.text().strip()
        self.status.setText(
            f"{len(self._entries)} câu" + (f' khớp "{q}"' if q else " gần nhất")
            if self._entries
            else ("Không có câu nào khớp" if q else "Chưa có lịch sử dịch")
        )

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling or item.column() != COL_TRANSLATED:
            return
        row = item.row()
        if not 0 <= row < len(self._entries):
            return
        entry = self._entries[row]
        new = item.text().strip()
        if not new or new == entry.translated:
            self._filling = True
            item.setText(entry.translated)  # rỗng: trả lại bản cũ
            self._filling = False
            return
        try:
            self._db.correction_put(entry.profile_name, normalize_text(entry.source_text), new)
            self._db.history_update(entry.entry_id, new)
        except Exception as e:  # noqa: BLE001
            log.exception("Lưu bản sửa lỗi")
            self.status.setText(f"Không lưu được bản sửa: {e}")
            return
        self._entries[row] = HistoryEntry(
            entry.entry_id, entry.profile_name, entry.source_text, new, entry.created_at
        )
        log.info("Đã lưu bản sửa cho hồ sơ %s", entry.profile_name)
        self.status.setText("Đã lưu bản sửa. Lần sau gặp câu này app dùng bản sửa.")

    def copy_selected(self, column: int) -> str:
        rows = self.table.selectionModel().selectedRows()
        if not rows:
            self.status.setText("Chọn một dòng trước")
            return ""
        item = self.table.item(rows[0].row(), column)
        text = item.text() if item is not None else ""
        QGuiApplication.clipboard().setText(text)
        self.status.setText("Đã sao chép")
        return text

    def _confirm_clear(self) -> None:
        ans = QMessageBox.question(
            self,
            "Xoá lịch sử",
            "Xoá toàn bộ lịch sử dịch? Bộ nhớ dịch và các bản đã sửa vẫn được giữ.",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.clear_history()

    def clear_history(self) -> None:
        self._db.history_clear()
        self.refresh()
