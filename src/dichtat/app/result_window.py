"""Cửa sổ kết quả: chữ đọc được từ vùng chọn, nút sao chép, đọc lại, dịch thử."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dichtat.app.ocr_worker import OcrResult
from dichtat.core.models import Rect


def exclude_widget_from_capture(widget: QWidget) -> bool | None:
    """Không để cửa sổ của app lọt vào ảnh chụp. None nếu không phải Windows."""
    if sys.platform != "win32":
        return None
    from dichtat.platform.win32 import exclude_from_capture

    return exclude_from_capture(int(widget.winId()))


class ResultWindow(QWidget):
    reread_requested = Signal()
    translate_requested = Signal(str)
    pin_changed = Signal(bool)

    def __init__(self, pinned: bool = True, translate_label: str = "Dịch thử") -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle("Dịch Tất - kết quả")
        self.resize(460, 340)
        self._excluded = False

        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.source = QPlainTextEdit()
        self.source.setPlaceholderText("Chữ đọc được sẽ hiện ở đây. Có thể sửa trước khi dịch.")
        self.translation = QPlainTextEdit()
        self.translation.setReadOnly(True)
        self.translation.setPlaceholderText("Bản dịch")
        mono = QFont("Segoe UI" if sys.platform == "win32" else "DejaVu Sans", 11)
        self.source.setFont(mono)
        self.translation.setFont(mono)

        self.copy_btn = QPushButton("Sao chép chữ")
        self.reread_btn = QPushButton("Đọc lại vùng này")
        self.translate_btn = QPushButton(translate_label)
        self.pin_box = QCheckBox("Luôn ở trên cùng")
        self.pin_box.setChecked(pinned)

        buttons = QHBoxLayout()
        for b in (self.copy_btn, self.reread_btn, self.translate_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(self.pin_box)

        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(self.source, 3)
        layout.addLayout(buttons)
        layout.addWidget(self.translation, 2)

        self.copy_btn.clicked.connect(self._copy)
        self.reread_btn.clicked.connect(self.reread_requested)
        self.translate_btn.clicked.connect(
            lambda: self.translate_requested.emit(self.source.toPlainText())
        )
        self.pin_box.toggled.connect(self._set_pinned)
        self._set_pinned(pinned, emit=False)

    # ----- hiển thị trạng thái -----
    def show_pending(self, region: Rect) -> None:
        self.info.setText(f"Đang đọc chữ trong vùng {region.w} x {region.h}...")
        self._set_busy(True)

    def show_result(self, region: Rect, result: OcrResult) -> None:
        self._set_busy(False)
        if result.line_count == 0:
            self.info.setText(
                f"Vùng {region.w} x {region.h}: không thấy chữ ({result.ms:.0f} ms). "
                "Thử chọn vùng sát chữ hơn hoặc đổi ngôn ngữ OCR."
            )
        else:
            self.info.setText(
                f"Vùng {region.w} x {region.h} · {result.line_count} dòng, "
                f"{len(result.blocks)} đoạn · OCR {result.ms:.0f} ms"
            )
        self.source.setPlainText(result.text)
        self.translation.clear()

    def show_error(self, message: str) -> None:
        self._set_busy(False)
        self.info.setText(f"Lỗi: {message}")

    def show_translating(self) -> None:
        self.translate_btn.setEnabled(False)
        self.translation.setPlainText("Đang dịch...")

    def show_translation(self, text: str) -> None:
        self.translate_btn.setEnabled(True)
        self.translation.setPlainText(text)

    def show_translation_error(self, message: str) -> None:
        self.translate_btn.setEnabled(True)
        self.translation.setPlainText(f"Lỗi dịch: {message}")

    # ----- nội bộ -----
    def _set_busy(self, busy: bool) -> None:
        self.reread_btn.setEnabled(not busy)
        self.translate_btn.setEnabled(not busy)

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self.source.toPlainText())
        self.info.setText(self.info.text().split(" · Đã sao chép")[0] + " · Đã sao chép")

    def _set_pinned(self, pinned: bool, emit: bool = True) -> None:
        visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, pinned)
        if visible:
            self.show()  # đổi cờ cửa sổ làm cửa sổ ẩn đi, phải hiện lại
        if emit:
            self.pin_changed.emit(pinned)

    def showEvent(self, event) -> None:  # noqa: ANN001, N802
        super().showEvent(event)
        exclude_widget_from_capture(self)
