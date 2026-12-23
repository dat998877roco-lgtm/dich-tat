"""Cửa sổ Cài đặt (PR-02): sửa cài đặt bằng giao diện thay vì sửa settings.json.

`SettingsDialog.result_settings()` trả về bản Settings mới; bên gọi áp dụng ngay
(SnipController.apply_settings) mà không cần mở lại app.
"""

from __future__ import annotations

import logging
from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from dichtat.app.settings import Settings
from dichtat.platform.hotkey import parse_hotkey

log = logging.getLogger(__name__)

TRANSLATOR_CHOICES = (
    ("gemini", "Gemini (miễn phí, cần mạng)"),
    ("ollama", "Trên máy (Ollama, không cần mạng)"),
)
GEMINI_MODELS = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
HOTKEY_FIELDS = (
    ("hotkey_select", "Chọn vùng"),
    ("hotkey_repeat", "Đọc lại vùng cũ"),
    ("hotkey_overlay", "Ẩn/hiện bản dịch"),
    ("hotkey_watch", "Tự đọc lại khi chữ đổi"),
    ("hotkey_window", "Dịch cả cửa sổ game"),
    ("hotkey_voice", "Dịch giọng nói"),
)
VOICE_MODEL_CHOICES = (
    ("base", "Nhanh (base, tải ~145 MB, kém chính xác hơn)"),
    ("small", "Cân bằng (small, tải ~480 MB)"),
    ("medium", "Chính xác (medium, tải ~1.5 GB, cần máy mạnh)"),
)
VOICE_LANG_CHOICES = (
    ("auto", "Tự nhận"),
    ("en", "Tiếng Anh"),
    ("ja", "Tiếng Nhật"),
    ("zh", "Tiếng Trung"),
    ("ko", "Tiếng Hàn"),
)
MODE_CHOICES = (
    ("replace", "Thay chữ gốc (che chữ gốc, vẽ tiếng Việt đúng chỗ)"),
    ("bilingual", "Song ngữ (giữ chữ gốc, bản dịch ngay bên dưới)"),
)


def validate_hotkeys(values: dict[str, str]) -> str | None:
    """Lỗi đầu tiên (sai cú pháp, trùng nhau) hoặc None."""
    seen: dict[tuple[int, int], str] = {}
    labels = dict(HOTKEY_FIELDS)
    for field, text in values.items():
        try:
            key = parse_hotkey(text)
        except ValueError:
            return (
                f"{labels[field]}: phím tắt '{text}' không hợp lệ (cần Ctrl/Alt/Shift + một phím)"
            )
        if key in seen:
            return f"{labels[field]} trùng phím với {labels[seen[key]]}: {text}"
        seen[key] = field
    return None


def _combo(choices, current: str) -> QComboBox:  # noqa: ANN001
    box = QComboBox()
    for code, label in choices:
        box.addItem(label, code)
    codes = [c for c, _ in choices]
    if current and current not in codes:  # giá trị lạ trong settings.json (vd "mock"): giữ nguyên
        box.addItem(current, current)
        codes.append(current)
    box.setCurrentIndex(codes.index(current) if current in codes else 0)
    return box


class SettingsDialog(QDialog):
    def __init__(
        self,
        settings: Settings,
        parent: QWidget | None = None,
        list_local_models=None,  # noqa: ANN001 - () -> list[str], ném TranslationError khi lỗi
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cài đặt Dịch Tất")
        self._orig = settings
        self._list_local_models = list_local_models
        s = settings

        # --- dịch ---
        self.translator = _combo(TRANSLATOR_CHOICES, s.translator)
        self.gemini_model = QComboBox()
        self.gemini_model.setEditable(True)
        self.gemini_model.addItems(list(dict.fromkeys([s.gemini_model, *GEMINI_MODELS])))
        self.gemini_model.setCurrentText(s.gemini_model)
        self.local_fallback = QCheckBox("Gemini hết lượt, bận hoặc mất mạng thì dịch trên máy")
        self.local_fallback.setChecked(s.local_fallback)
        self.ollama_model = QComboBox()
        self.ollama_model.setEditable(True)
        self.ollama_model.addItem(s.ollama_model)
        self.ollama_model.setCurrentText(s.ollama_model)
        refresh = QPushButton("Lấy danh sách")
        refresh.setToolTip("Đọc các model đã tải trong Ollama")
        refresh.clicked.connect(self._refresh_models)
        model_row = QHBoxLayout()
        model_row.addWidget(self.ollama_model, 1)
        model_row.addWidget(refresh)
        self.model_note = QLabel("")
        self.model_note.setStyleSheet("color: gray")
        self.min_call = QSpinBox()
        self.min_call.setRange(1, 60)
        self.min_call.setSuffix(" giây")
        self.min_call.setValue(max(1, round(s.window_min_call_ms / 1000)))
        self.min_call.setToolTip(
            "Khoảng cách tối thiểu giữa hai lượt gọi Gemini khi dịch cả cửa sổ. "
            "Tăng lên nếu hay bị báo hết lượt."
        )

        tr_box = QGroupBox("Dịch")
        tr_form = QFormLayout(tr_box)
        tr_form.addRow("Bộ dịch chính:", self.translator)
        tr_form.addRow("Model Gemini:", self.gemini_model)
        tr_form.addRow(self.local_fallback)
        tr_form.addRow("Model trên máy:", model_row)
        tr_form.addRow("", self.model_note)
        tr_form.addRow("Nhịp gọi Gemini tối thiểu:", self.min_call)

        # --- hiển thị ---
        self.mode = _combo(MODE_CHOICES, s.overlay_mode)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(30, 100)
        self.opacity.setValue(s.overlay_opacity_pct)
        self.opacity_label = QLabel(f"{s.overlay_opacity_pct}%")
        self.opacity.valueChanged.connect(lambda v: self.opacity_label.setText(f"{v}%"))
        op_row = QHBoxLayout()
        op_row.addWidget(self.opacity, 1)
        op_row.addWidget(self.opacity_label)
        self.font_max = QSpinBox()
        self.font_max.setRange(10, 72)
        self.font_max.setSuffix(" px")
        self.font_max.setValue(s.overlay_font_max_px)
        self.font_max.setToolTip("Chữ tự co cho vừa khung gốc, không lớn hơn cỡ này")
        view_box = QGroupBox("Hiển thị bản dịch")
        view_form = QFormLayout(view_box)
        view_form.addRow("Kiểu hiện:", self.mode)
        view_form.addRow("Độ đậm nền:", op_row)
        view_form.addRow("Cỡ chữ tối đa:", self.font_max)

        # --- giọng nói ---
        self.voice_model = _combo(VOICE_MODEL_CHOICES, s.voice_model)
        self.voice_model.setToolTip(
            "Model chuyển giọng nói thành chữ (Whisper, chạy trên máy, miễn phí). "
            "Lần đầu bật sẽ tải model về."
        )
        self.voice_lang = _combo(VOICE_LANG_CHOICES, s.voice_lang)
        self.voice_original = QCheckBox("Hiện cả câu gốc phía trên bản dịch")
        self.voice_original.setChecked(s.voice_show_original)
        self.voice_font = QSpinBox()
        self.voice_font.setRange(14, 60)
        self.voice_font.setSuffix(" px")
        self.voice_font.setValue(max(14, min(60, s.voice_font_px)))
        voice_box = QGroupBox("Dịch giọng nói (phụ đề)")
        voice_form = QFormLayout(voice_box)
        voice_form.addRow("Model nghe:", self.voice_model)
        voice_form.addRow("Ngôn ngữ nói:", self.voice_lang)
        voice_form.addRow(self.voice_original)
        voice_form.addRow("Cỡ chữ phụ đề:", self.voice_font)

        # --- phím tắt ---
        self.hotkeys: dict[str, QKeySequenceEdit] = {}
        key_box = QGroupBox("Phím tắt (bấm vào ô rồi nhấn tổ hợp phím mới)")
        key_form = QFormLayout(key_box)
        for field, label in HOTKEY_FIELDS:
            edit = QKeySequenceEdit(QKeySequence(getattr(s, field)))
            edit.setMaximumSequenceLength(1)
            self.hotkeys[field] = edit
            key_form.addRow(f"{label}:", edit)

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

        layout = QVBoxLayout(self)
        layout.addWidget(tr_box)
        layout.addWidget(view_box)
        layout.addWidget(voice_box)
        layout.addWidget(key_box)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self._result: Settings | None = None

    # ----- đọc kết quả -----
    def hotkey_values(self) -> dict[str, str]:
        return {
            f: e.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
            for f, e in self.hotkeys.items()
        }

    def collect(self) -> Settings:
        return replace(
            self._orig,
            translator=self.translator.currentData(),
            gemini_model=self.gemini_model.currentText().strip() or self._orig.gemini_model,
            local_fallback=self.local_fallback.isChecked(),
            ollama_model=self.ollama_model.currentText().strip() or self._orig.ollama_model,
            window_min_call_ms=self.min_call.value() * 1000,
            overlay_mode=self.mode.currentData(),
            overlay_opacity_pct=self.opacity.value(),
            overlay_font_max_px=self.font_max.value(),
            voice_model=self.voice_model.currentData(),
            voice_lang=self.voice_lang.currentData(),
            voice_show_original=self.voice_original.isChecked(),
            voice_font_px=self.voice_font.value(),
            **self.hotkey_values(),
        )

    def result_settings(self) -> Settings | None:
        return self._result

    def _save(self) -> None:
        err = validate_hotkeys(self.hotkey_values())
        if err:
            self.error.setText(err)
            return
        self._result = self.collect()
        self.accept()

    def _refresh_models(self) -> None:
        if self._list_local_models is None:
            return
        try:
            models = self._list_local_models()
        except Exception as e:  # noqa: BLE001 - báo trên cửa sổ, không làm hỏng dialog
            self.model_note.setText(str(e))
            return
        current = self.ollama_model.currentText()
        self.ollama_model.clear()
        self.ollama_model.addItems(models or [current])
        self.ollama_model.setCurrentText(current if current in models or not models else models[0])
        self.model_note.setText(
            f"Đã tải {len(models)} model: {', '.join(models)}" if models else "Chưa tải model nào"
        )
