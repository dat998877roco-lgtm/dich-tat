"""Cửa sổ "Hồ sơ game" (PR-01): mỗi game một bộ từ điển, tên riêng, cách xưng hô.

Bên trái là danh sách hồ sơ, bên phải sửa hồ sơ đang chọn. Bấm Lưu mới ghi ra
~/.dichtat/profiles/; bấm Huỷ thì bỏ hết thay đổi.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dichtat.context.profiles import (
    DEFAULT_PROFILE_NAME,
    MAX_NAME_LEN,
    GameProfile,
    ProfileStore,
    normalize_exe,
)

log = logging.getLogger(__name__)

ADDRESS_PRESETS = (
    "",
    "Kiếm hiệp, cổ trang: ta - ngươi, huynh - đệ, tại hạ - các hạ",
    "Hiện đại, thân mật: tôi - cậu, anh - em",
    "Hiện đại, lịch sự: tôi - bạn",
    "Trang trọng, quý tộc: ta - ngài, thần - bệ hạ",
)
SOURCE_LANGS = (
    ("", "Theo ô ngôn ngữ ở cửa sổ chính"),
    ("en", "Tiếng Anh"),
    ("ja", "Tiếng Nhật"),
    ("zh", "Tiếng Trung giản thể"),
    ("zh-tw", "Tiếng Trung phồn thể"),
    ("ko", "Tiếng Hàn"),
)


def running_windows() -> list[tuple[str, str]]:
    """(tiêu đề, tên file .exe) của các cửa sổ đang mở, trừ app này. Rỗng nếu không phải Windows."""
    try:
        from dichtat.platform import win32

        out = []
        seen = set()
        for w in win32.list_windows():
            pid = win32.window_pid(w.hwnd)
            if pid == os.getpid():
                continue
            exe = win32.process_exe_name(pid)
            if exe and (exe, w.title) not in seen:
                seen.add((exe, w.title))
                out.append((w.title, exe))
        return sorted(out, key=lambda t: t[1])
    except Exception as e:  # noqa: BLE001 - không phải Windows hoặc không đọc được
        log.debug("Không liệt kê được cửa sổ: %s", e)
        return []


class PairTable(QWidget):
    """Bảng 2 cột (gốc, dịch) có nút thêm/xoá dòng."""

    def __init__(self, left: str, right: str, hint: str) -> None:
        super().__init__()
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels([left, right])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        add = QPushButton("Thêm dòng")
        add.clicked.connect(lambda: self.add_row())
        remove = QPushButton("Xoá dòng đang chọn")
        remove.clicked.connect(self.remove_selected)
        buttons = QHBoxLayout()
        buttons.addWidget(add)
        buttons.addWidget(remove)
        buttons.addStretch(1)
        note = QLabel(hint)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.table, 1)
        layout.addLayout(buttons)
        layout.addWidget(note)

    def set_pairs(self, pairs: dict[str, str]) -> None:
        self.table.setRowCount(0)
        for k, v in pairs.items():
            self.add_row(k, v, edit=False)

    def add_row(self, key: str = "", value: str = "", edit: bool = True) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(key))
        self.table.setItem(row, 1, QTableWidgetItem(value))
        if edit:  # bấm nút "Thêm dòng": gõ luôn vào ô đầu
            self.table.setCurrentCell(row, 0)
            self.table.editItem(self.table.item(row, 0))

    def remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.table.selectedIndexes()}, reverse=True)
        if not rows and self.table.currentRow() >= 0:
            rows = [self.table.currentRow()]
        for r in rows:
            self.table.removeRow(r)

    def pairs(self) -> dict[str, str]:
        """Dòng đủ hai ô; dòng thiếu một ô bị bỏ. Trùng gốc thì dòng sau thắng."""
        out: dict[str, str] = {}
        for r in range(self.table.rowCount()):
            k = (self.table.item(r, 0) or QTableWidgetItem("")).text().strip()
            v = (self.table.item(r, 1) or QTableWidgetItem("")).text().strip()
            if k and v:
                out[k] = v
        return out


class ProfileDialog(QDialog):
    def __init__(
        self,
        store: ProfileStore,
        parent: QWidget | None = None,
        list_windows: Callable[[], list[tuple[str, str]]] = running_windows,
        current_exe: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Hồ sơ game")
        self._store = store
        self._list_windows = list_windows
        self._profiles = store.load_all()
        self._original_names = [p.name for p in self._profiles]
        self._row = -1
        self.saved = False

        self.list = QListWidget()
        self.list.setMinimumWidth(170)
        add_btn = QPushButton("Thêm hồ sơ")
        add_btn.clicked.connect(lambda: self.add_profile(exe=current_exe))
        del_btn = QPushButton("Xoá hồ sơ")
        del_btn.clicked.connect(self.delete_current)
        left = QVBoxLayout()
        left.addWidget(self.list, 1)
        left.addWidget(add_btn)
        left.addWidget(del_btn)

        # --- thông tin chung ---
        self.name = QLineEdit()
        self.name.setMaxLength(MAX_NAME_LEN)
        self.name.textEdited.connect(self._rename_item)
        self.exes = QLineEdit()
        self.exes.setPlaceholderText("vd: GenshinImpact.exe, cách nhau bằng dấu phẩy")
        # Nút có menu: menu đọc danh sách cửa sổ ngay lúc bấm và tự rộng theo tên dài nhất.
        self.pick_exe = QPushButton("Lấy từ cửa sổ đang mở")
        self.pick_menu = QMenu(self.pick_exe)
        self.pick_menu.aboutToShow.connect(self._fill_window_menu)
        self.pick_exe.setMenu(self.pick_menu)
        exe_row = QHBoxLayout()
        exe_row.addWidget(self.exes, 1)
        exe_row.addWidget(self.pick_exe)
        self.hint = QLineEdit()
        self.hint.setPlaceholderText("vd: game nhập vai kiếm hiệp, bối cảnh Trung Hoa cổ")
        self.address = QComboBox()
        self.address.setEditable(True)
        self.address.addItems(ADDRESS_PRESETS)
        self.address.lineEdit().setPlaceholderText("Để trống: AI tự chọn theo ngữ cảnh")
        self.source = QComboBox()
        for code, label in SOURCE_LANGS:
            self.source.addItem(label, code)
        info = QWidget()
        form = QFormLayout(info)
        form.addRow("Tên hồ sơ:", self.name)
        form.addRow("File game:", exe_row)
        form.addRow("Thể loại, bối cảnh:", self.hint)
        form.addRow("Cách xưng hô:", self.address)
        form.addRow("Ngôn ngữ gốc:", self.source)
        auto_note = QLabel(
            'Khi ô Hồ sơ ở cửa sổ chính là "Tự chọn theo game", app dùng hồ sơ này '
            "cho game có file trên."
        )
        auto_note.setWordWrap(True)
        auto_note.setStyleSheet("color: gray")
        form.addRow(auto_note)

        self.glossary = PairTable(
            "Thuật ngữ gốc",
            "Dịch là",
            "Vd: Stamina -> Thể lực, 装备 -> trang bị. AI luôn dùng đúng bản dịch này.",
        )
        self.names = PairTable(
            "Tên gốc",
            "Viết là",
            "Tên nhân vật, địa danh, môn phái. Vd: 李逍遥 -> Lý Tiêu Dao, Paimon -> Paimon.",
        )
        self.tabs = QTabWidget()
        self.tabs.addTab(info, "Thông tin")
        self.tabs.addTab(self.glossary, "Từ điển")
        self.tabs.addTab(self.names, "Tên riêng")
        self.empty = QLabel(
            'Chưa có hồ sơ nào. Bấm "Thêm hồ sơ" để tạo hồ sơ cho game anh đang chơi.\n'
            f'Khi không có hồ sơ khớp, app dùng hồ sơ "{DEFAULT_PROFILE_NAME}".'
        )
        self.empty.setWordWrap(True)
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.error = QLabel("")
        self.error.setWordWrap(True)
        self.error.setStyleSheet("color: #c0392b")
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.button(QDialogButtonBox.StandardButton.Save).setText("Lưu")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("Huỷ")
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)

        right = QVBoxLayout()
        right.addWidget(self.tabs, 1)
        right.addWidget(self.empty, 1)
        body = QHBoxLayout()
        body.addLayout(left)
        body.addLayout(right, 1)
        layout = QVBoxLayout(self)
        layout.addLayout(body, 1)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self.resize(760, 480)

        for p in self._profiles:
            self.list.addItem(p.name)
        self.list.currentRowChanged.connect(self._on_row_changed)
        if self._profiles:
            match = next((i for i, p in enumerate(self._profiles) if p.matches(current_exe)), 0)
            self.list.setCurrentRow(match)
        self._update_empty()

    # ----- danh sách -----
    @property
    def profiles(self) -> list[GameProfile]:
        self._commit_form()
        return list(self._profiles)

    def add_profile(self, name: str = "", exe: str = "") -> None:
        self._commit_form()
        taken = {p.name.casefold() for p in self._profiles}
        base = name or "Game mới"
        new_name, i = base, 2
        while new_name.casefold() in taken:
            new_name, i = f"{base} {i}", i + 1
        exes = [normalize_exe(exe)] if exe else []
        if exes and any(p.matches(exes[0]) for p in self._profiles):
            exes = []  # game này đã có hồ sơ: không gán trùng
        self._profiles.append(GameProfile(name=new_name, exe_names=exes))
        self.list.addItem(new_name)
        self.list.setCurrentRow(len(self._profiles) - 1)
        self._update_empty()
        self.tabs.setCurrentIndex(0)
        self.name.setFocus()
        self.name.selectAll()

    def delete_current(self) -> None:
        row = self.list.currentRow()
        if row < 0:
            return
        self._row = -1  # không ghi form của hồ sơ sắp xoá
        del self._profiles[row]
        self.list.takeItem(row)
        self._update_empty()

    def _on_row_changed(self, row: int) -> None:
        self._commit_form()
        self._row = row
        if 0 <= row < len(self._profiles):
            self._load_form(self._profiles[row])

    def _update_empty(self) -> None:
        has = bool(self._profiles)
        self.tabs.setVisible(has)
        self.empty.setVisible(not has)

    # ----- form <-> hồ sơ -----
    def _load_form(self, p: GameProfile) -> None:
        self.name.setText(p.name)
        self.exes.setText(", ".join(p.exe_names))
        self.hint.setText(p.content_hint)
        self.address.setCurrentText(p.address)
        i = self.source.findData(p.source_lang)
        self.source.setCurrentIndex(i if i >= 0 else 0)
        self.glossary.set_pairs(p.glossary)
        self.names.set_pairs(p.names)

    def _commit_form(self) -> None:
        row = self._row
        if not 0 <= row < len(self._profiles):
            return
        old = self._profiles[row]
        exes = [normalize_exe(e) for e in self.exes.text().split(",") if e.strip()]
        self._profiles[row] = replace(
            old,
            name=self.name.text().strip(),
            exe_names=list(dict.fromkeys(exes)),
            content_hint=self.hint.text().strip(),
            address=self.address.currentText().strip(),
            source_lang=self.source.currentData() or "",
            glossary=self.glossary.pairs(),
            names=self.names.pairs(),
        )
        item = self.list.item(row)
        if item is not None:
            item.setText(self._profiles[row].name or "(chưa đặt tên)")

    def _rename_item(self, text: str) -> None:
        item = self.list.item(self._row) if self._row >= 0 else None
        if item is not None:
            item.setText(text.strip() or "(chưa đặt tên)")

    def _fill_window_menu(self) -> None:
        self.pick_menu.clear()
        windows = self._list_windows()
        if not windows:
            action = self.pick_menu.addAction(
                "Không đọc được cửa sổ nào, gõ tên file .exe bằng tay"
            )
            action.setEnabled(False)
            return
        for title, exe in windows:
            short = title if len(title) <= 60 else title[:57] + "..."
            action = self.pick_menu.addAction(f"{exe}   -   {short}")
            action.triggered.connect(lambda _=False, e=exe: self.add_exe(e))

    def add_exe(self, exe: str) -> None:
        current = [e.strip() for e in self.exes.text().split(",") if e.strip()]
        if exe and normalize_exe(exe) not in {normalize_exe(e) for e in current}:
            self.exes.setText(", ".join([*current, normalize_exe(exe)]))

    # ----- lưu -----
    def validate(self) -> str | None:
        seen_names: set[str] = set()
        seen_exes: dict[str, str] = {}
        for p in self.profiles:
            if not p.name:
                return "Có hồ sơ chưa đặt tên."
            key = p.name.casefold()
            if key == DEFAULT_PROFILE_NAME.casefold():
                return f'Tên "{DEFAULT_PROFILE_NAME}" đã dành cho hồ sơ có sẵn, đặt tên khác.'
            if key in seen_names:
                return f'Có hai hồ sơ cùng tên "{p.name}".'
            seen_names.add(key)
            for exe in p.exe_names:
                if exe in seen_exes:
                    return f'File {exe} đã gán cho hồ sơ "{seen_exes[exe]}".'
                seen_exes[exe] = p.name
        return None

    def _save(self) -> None:
        err = self.validate()
        if err:
            self.error.setText(err)
            return
        profiles = self.profiles
        kept = {p.name for p in profiles}
        removed = [n for n in self._original_names if n not in kept]
        try:
            self._store.save_all(profiles, removed)
        except (OSError, ValueError) as e:
            log.exception("Không lưu được hồ sơ")
            QMessageBox.warning(self, "Hồ sơ game", f"Không lưu được hồ sơ: {e}")
            return
        self.saved = True
        self.accept()
