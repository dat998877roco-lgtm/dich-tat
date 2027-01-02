"""Biểu tượng ở khay hệ thống (PR-03): bật/tắt nhanh, mở cài đặt, thoát.

Đóng cửa sổ chính thì app thu xuống khay và vẫn nhận phím tắt; muốn tắt hẳn chọn "Thoát".
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QObject, Qt
from PySide6.QtGui import QAction, QColor, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QMenu, QMessageBox, QSystemTrayIcon

from dichtat.app import game_mod
from dichtat.app.mod_dialog import ModDialog
from dichtat.platform.hotkey import hotkey_label


def app_icon(sizes: tuple[int, ...] = (16, 24, 32, 48, 64)) -> QIcon:
    """Biểu tượng vẽ bằng code (không cần file ảnh): ô xanh chữ "D"."""
    icon = QIcon()
    for size in sizes:
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setBrush(QColor(28, 110, 190))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(0, 0, size, size, size * 0.22, size * 0.22)
        font = QFont()
        font.setBold(True)
        font.setPixelSize(int(size * 0.7))
        p.setFont(font)
        p.setPen(QColor(255, 255, 255))
        p.drawText(pm.rect(), int(Qt.AlignmentFlag.AlignCenter), "D")
        p.end()
        icon.addPixmap(pm)
    return icon


class TrayIcon(QObject):
    def __init__(
        self,
        controller,  # noqa: ANN001 - SnipController (tránh import vòng)
        show_main: Callable[[], None],
        open_settings: Callable[[], None],
        quit_app: Callable[[], None],
        open_history: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self._controller = controller
        self.icon = QSystemTrayIcon(app_icon())
        self.icon.setToolTip("Dịch Tất")
        menu = QMenu()
        self.select_action = QAction("Chọn vùng để dịch", menu)
        self.select_action.triggered.connect(controller.select_region)
        self.window_action = QAction("Dịch cả cửa sổ game", menu)
        self.window_action.setCheckable(True)
        # Bấm từ menu thì cửa sổ đang chọn là khay/taskbar: đếm ngược để chuyển sang game.
        self.window_action.triggered.connect(controller.set_window)
        controller.window_toggled.connect(self._sync(self.window_action))
        self.voice_action = QAction("Dịch giọng nói thành phụ đề", menu)
        self.voice_action.setCheckable(True)
        self.voice_action.triggered.connect(controller.set_voice)
        controller.voice_toggled.connect(self._sync(self.voice_action))
        self.clip_action = QAction("Dịch chữ được chép", menu)
        self.clip_action.setCheckable(True)
        self.clip_action.triggered.connect(controller.set_clipboard)
        controller.clip_toggled.connect(self._sync(self.clip_action))
        self.xunity_action = QAction("Cổng dịch cho XUnity (mod trong game)", menu)
        self.xunity_action.setCheckable(True)
        self.xunity_action.setChecked(controller.xunity_mode)
        self.xunity_action.triggered.connect(controller.set_xunity)
        controller.xunity_toggled.connect(self._sync(self.xunity_action))
        self.mod_action = QAction(menu)
        self.mod_action.triggered.connect(self._change_mod)
        controller.mod_changed.connect(self._on_mod_changed)
        self._show_mod(game_mod.is_installed())
        self._mod_dialog: ModDialog | None = None
        self.mod_games_action = QAction("Cài mod dịch vào game Unity khác...", menu)
        self.mod_games_action.triggered.connect(self._open_mod_dialog)
        self.overlay_action = QAction("Hiện bản dịch đè lên chữ", menu)
        self.overlay_action.setCheckable(True)
        self.overlay_action.setChecked(controller.settings.show_overlay)
        self.overlay_action.triggered.connect(controller.set_overlay)
        controller.overlay_toggled.connect(self._sync(self.overlay_action))
        settings_action = QAction("Cài đặt...", menu)
        settings_action.triggered.connect(open_settings)
        self.history_action = QAction("Lịch sử dịch...", menu)
        self.history_action.setEnabled(open_history is not None)
        if open_history is not None:
            self.history_action.triggered.connect(open_history)
        show_action = QAction("Mở cửa sổ Dịch Tất", menu)
        show_action.triggered.connect(show_main)
        quit_action = QAction("Thoát", menu)
        quit_action.triggered.connect(quit_app)
        for a in (
            self.select_action,
            self.window_action,
            self.voice_action,
            self.clip_action,
            self.xunity_action,
            self.mod_action,
            self.mod_games_action,
            self.overlay_action,
        ):
            menu.addAction(a)
        menu.addSeparator()
        menu.addAction(settings_action)
        menu.addAction(self.history_action)
        menu.addAction(show_action)
        menu.addSeparator()
        menu.addAction(quit_action)
        self.menu = menu
        self.icon.setContextMenu(menu)
        self.icon.activated.connect(
            lambda reason: reason == QSystemTrayIcon.ActivationReason.Trigger and show_main()
        )
        self.refresh_labels()

    def refresh_labels(self) -> None:
        s = self._controller.settings
        self.select_action.setText(f"Chọn vùng để dịch  ({hotkey_label(s.hotkey_select)})")
        self.window_action.setText(f"Dịch cả cửa sổ game  ({hotkey_label(s.hotkey_window)})")
        self.voice_action.setText(f"Dịch giọng nói thành phụ đề  ({hotkey_label(s.hotkey_voice)})")
        self.clip_action.setText(f"Dịch chữ được chép  ({hotkey_label(s.hotkey_clipboard)})")
        self.overlay_action.setText(f"Hiện bản dịch đè lên chữ  ({hotkey_label(s.hotkey_overlay)})")

    def _show_mod(self, installed: bool) -> None:
        self._mod_installed = installed
        self.mod_action.setText(
            "Gỡ mod dịch khỏi Master Duel" if installed else "Cài mod dịch vào Master Duel..."
        )

    def _on_mod_changed(self, installed: bool, note: str) -> None:
        self._show_mod(installed)
        self.notify(note)  # cửa sổ chính có thể đang ẩn

    def _open_mod_dialog(self) -> None:
        if self._mod_dialog is None:
            self._mod_dialog = ModDialog(self._controller)
            self._mod_dialog.finished.connect(self._forget_mod_dialog)
        self._mod_dialog.show()
        self._mod_dialog.raise_()
        self._mod_dialog.activateWindow()

    def _forget_mod_dialog(self) -> None:
        dialog, self._mod_dialog = self._mod_dialog, None
        if dialog is not None:
            dialog.deleteLater()

    def _change_mod(self) -> None:
        if self._mod_installed:
            if self._confirm(
                "Gỡ mod khỏi Master Duel?\n\n"
                "Thư mục BepInEx trong game bị xoá cả, kể cả mod khác anh tự thêm vào đó."
            ):
                self._controller.remove_mod()
        elif self._confirm(
            "Tải BepInEx (34 MB), XUnity (0,8 MB), tên bài (8 MB) rồi thêm vào thư mục "
            "Master Duel?\n\n"
            "Konami cấm mod. Tài khoản có thể bị khoá và mất đồ đã mua."
        ):
            self._controller.install_mod()

    @staticmethod
    def _confirm(text: str) -> bool:
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
        return QMessageBox.question(None, "Dịch Tất", text, yes | no, no) == yes

    def show(self) -> None:
        self.icon.show()

    def hide(self) -> None:
        self.icon.hide()

    def notify(self, text: str) -> None:
        self.icon.showMessage("Dịch Tất", text, QSystemTrayIcon.MessageIcon.Information, 4000)

    @staticmethod
    def _sync(action: QAction):  # noqa: ANN205
        def apply(on: bool) -> None:
            if action.isChecked() != on:
                action.blockSignals(True)
                action.setChecked(on)
                action.blockSignals(False)

        return apply
