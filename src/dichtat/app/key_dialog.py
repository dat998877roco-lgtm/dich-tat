"""Hộp thoại nhập API key: ô mật khẩu hiện dấu chấm, nên thấy được đã dán đúng một lần."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QVBoxLayout,
    QWidget,
)

from dichtat.config import PROVIDERS, key_problem, masked, resolve_api_key, save_api_key

HELP = {
    "gemini": (
        "Lấy key miễn phí: vào Google AI Studio (aistudio.google.com), đăng nhập Google, "
        "chọn Get API key rồi Create API key. Không cần bật thanh toán.\n"
        "Lưu ý: ở bậc miễn phí, Google được dùng nội dung gửi lên để cải thiện sản phẩm."
    ),
    "anthropic": "Lấy key ở Claude Console, mục API keys. Tài khoản cần có credit.",
}


def key_status(provider: str) -> str:
    try:
        key = resolve_api_key(provider)
    except RuntimeError:
        return f"Key {provider}: tệp key lỗi, cần nhập lại"
    return f"Key {provider}: {masked(key)}" if key else f"Key {provider}: chưa có"


class KeyDialog(QDialog):
    def __init__(self, provider: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        if provider not in PROVIDERS:
            raise ValueError(provider)
        self.provider = provider
        self.setWindowTitle(f"Nhập API key {provider}")
        self.setMinimumWidth(460)

        help_label = QLabel(HELP.get(provider, ""))
        help_label.setWordWrap(True)
        self.edit = QLineEdit()
        self.edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.edit.setPlaceholderText("Dán key vào đây (Ctrl+V), chỉ dán một lần")
        self.show_box = QCheckBox("Hiện key")
        self.show_box.toggled.connect(
            lambda on: self.edit.setEchoMode(
                QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password
            )
        )
        self.length_label = QLabel("")
        self.error_label = QLabel("")
        self.error_label.setStyleSheet("color: #c0392b")
        self.error_label.setWordWrap(True)
        self.edit.textChanged.connect(self._on_changed)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self._save)
        self.buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(help_label)
        layout.addWidget(self.edit)
        layout.addWidget(self.show_box)
        layout.addWidget(self.length_label)
        layout.addWidget(self.error_label)
        layout.addWidget(self.buttons)
        self._on_changed("")

    def _on_changed(self, text: str) -> None:
        key = text.strip()
        self.length_label.setText(f"Đã dán {len(key)} ký tự" if key else "")
        problem = key_problem(key, self.provider) if key else None
        self.error_label.setText(problem or "")
        save = self.buttons.button(QDialogButtonBox.StandardButton.Save)
        save.setEnabled(bool(key) and problem is None)

    def _save(self) -> None:
        try:
            save_api_key(self.edit.text(), self.provider)
        except (ValueError, OSError) as e:
            self.error_label.setText(f"Không lưu được: {e}")
            return
        self.edit.clear()
        self.accept()
