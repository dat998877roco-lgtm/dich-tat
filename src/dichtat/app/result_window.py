"""Cửa sổ kết quả: chữ đọc được từ vùng chọn, nút sao chép, đọc lại, dịch thử."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dichtat.app.ocr_worker import OcrResult, TranslateResult
from dichtat.core.models import Rect


def exclude_widget_from_capture(widget: QWidget) -> bool | None:
    """Không để cửa sổ của app lọt vào ảnh chụp. None nếu không phải Windows."""
    if sys.platform != "win32":
        return None
    from dichtat.platform.win32 import exclude_from_capture

    return exclude_from_capture(int(widget.winId()))


TRANSLATORS = (
    ("gemini", "Gemini (miễn phí)"),
    ("ollama", "Trên máy (Ollama, không cần mạng)"),
    ("mock", "Giả lập (thử luồng)"),
)


class ResultWindow(QWidget):
    reread_requested = Signal()
    translate_requested = Signal(str)
    pin_changed = Signal(bool)
    translator_changed = Signal(str)
    auto_changed = Signal(bool)

    def __init__(
        self, pinned: bool = True, translator: str = "gemini", auto_translate: bool = True
    ) -> None:
        super().__init__(None, Qt.WindowType.Window)
        self.setWindowTitle("Dịch Tất - kết quả")
        self.resize(460, 340)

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
        self.translate_btn = QPushButton("Dịch")
        self.pin_box = QCheckBox("Luôn ở trên cùng")
        self.pin_box.setChecked(pinned)
        self.translator_box = QComboBox()
        for code, label in TRANSLATORS:
            self.translator_box.addItem(label, code)
        codes = [c for c, _ in TRANSLATORS]
        self.translator_box.setCurrentIndex(codes.index(translator) if translator in codes else 0)
        self.auto_box = QCheckBox("Tự dịch sau khi đọc")
        self.auto_box.setChecked(auto_translate)
        self.tr_info = QLabel("")

        buttons = QHBoxLayout()
        for b in (self.copy_btn, self.reread_btn, self.translate_btn):
            buttons.addWidget(b)
        buttons.addStretch(1)
        buttons.addWidget(self.pin_box)

        tr_row = QHBoxLayout()
        tr_row.addWidget(QLabel("Bộ dịch:"))
        tr_row.addWidget(self.translator_box)
        tr_row.addWidget(self.auto_box)
        tr_row.addStretch(1)
        tr_row.addWidget(self.tr_info)

        layout = QVBoxLayout(self)
        layout.addWidget(self.info)
        layout.addWidget(self.source, 3)
        layout.addLayout(buttons)
        layout.addLayout(tr_row)
        layout.addWidget(self.translation, 2)

        self.copy_btn.clicked.connect(self._copy)
        self.reread_btn.clicked.connect(self.reread_requested)
        self.translate_btn.clicked.connect(
            lambda: self.translate_requested.emit(self.source.toPlainText())
        )
        self.pin_box.toggled.connect(self._set_pinned)
        self.translator_box.currentIndexChanged.connect(
            lambda i: self.translator_changed.emit(self.translator_box.itemData(i))
        )
        self.auto_box.toggled.connect(self.auto_changed)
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
        self.tr_info.setText("")
        self.translation.setPlainText("Đang dịch...")

    def show_translation(self, result: TranslateResult) -> None:
        self.translate_btn.setEnabled(True)
        self.translation.setPlainText(result.text)
        parts = [f"{result.paragraphs} đoạn"]
        if result.from_cache:
            parts.append(f"{result.from_cache} từ bộ nhớ")
        if result.missing:
            parts.append(f"{result.missing} chưa dịch được")
        parts.append(f"{result.ms:.0f} ms")
        self.tr_info.setText(" · ".join(parts))

    def show_translation_error(self, message: str) -> None:
        self.translate_btn.setEnabled(True)
        self.tr_info.setText("")
        self.translation.setPlainText(f"Lỗi dịch: {message}")

    @property
    def translator(self) -> str:
        return self.translator_box.currentData()

    # ----- nội bộ -----
    def set_translator(self, code: str) -> None:
        """Đổi lựa chọn bộ dịch từ bên ngoài (cửa sổ Cài đặt), không phát lại signal."""
        i = self.translator_box.findData(code)
        if i >= 0 and i != self.translator_box.currentIndex():
            self.translator_box.blockSignals(True)
            self.translator_box.setCurrentIndex(i)
            self.translator_box.blockSignals(False)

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
