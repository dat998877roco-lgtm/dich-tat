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
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from dichtat.app.settings import Settings
from dichtat.platform.hotkey import parse_hotkey
from dichtat.render.text_style import DEFAULT_FONT, VI_SAMPLE, make_font, vietnamese_fonts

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
    ("hotkey_clipboard", "Dịch chữ được chép"),
)
VOICE_SOURCE_CHOICES = (
    ("whisper", "Whisper chạy trên máy (tải model lần đầu, tốn CPU)"),
    ("livecaptions", "Live Captions của Windows 11 (nhanh, nhẹ, không tải thêm)"),
)
VOICE_MODEL_CHOICES = (
    ("sensevoice", "Rất nhanh (SenseVoice, tải ~163 MB; chỉ Anh, Trung, Nhật, Hàn)"),
    ("cohere-nano", "Chính xác, khá nhanh (Cohere Nano, tải ~480 MB, 14 thứ tiếng)"),
    ("base", "Nhanh (Whisper base, tải ~145 MB, kém chính xác hơn)"),
    ("small", "Cân bằng (Whisper small, tải ~480 MB)"),
    ("medium", "Chính xác (Whisper medium, tải ~1.5 GB, cần máy mạnh)"),
)
VOICE_LANG_CHOICES = (
    ("auto", "Tự nhận"),
    ("en", "Tiếng Anh"),
    ("ja", "Tiếng Nhật"),
    ("zh", "Tiếng Trung"),
    ("ko", "Tiếng Hàn"),
)
BG_CHOICES = (
    ("blend", "Hoà theo ảnh gốc (dựng lại nền dưới chữ)"),
    ("solid", "Màu trơn lấy theo nền quanh chữ"),
)
STYLE_CHOICES = (
    ("box", "Nền tối mờ phía sau chữ"),
    ("outline", "Chữ viền, không nền (không che hình)"),
)
POSITION_CHOICES = (
    ("bottom", "Dưới màn hình"),
    ("top", "Trên màn hình (khi phía dưới đã có phụ đề gốc)"),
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
        self.hint_from_title = QCheckBox("Gửi kèm tên cửa sổ game để dịch sát ngữ cảnh hơn")
        self.hint_from_title.setToolTip(
            "Chỉ khi hồ sơ game chưa có mô tả. Tên cửa sổ (tên game, tên video) giúp chọn "
            "xưng hô và thuật ngữ đúng."
        )
        self.hint_from_title.setChecked(s.hint_from_title)
        self.learn_names = QCheckBox("Tự nhớ tên riêng đã dịch (người, nơi, chiêu thức)")
        self.learn_names.setToolTip(
            "Nhớ cách viết tên nhân vật theo từng hồ sơ game/truyện, để chương sau, màn sau dịch "
            "tên giống hệt. Tên trong Từ điển của hồ sơ luôn được ưu tiên."
        )
        self.learn_names.setChecked(s.learn_names)
        self.fast_draft = QCheckBox("Đọc web: hiện ngay bản dịch nháp khi cuộn trang")
        self.fast_draft.setToolTip(
            "Dùng model dịch của Firefox chạy trên máy (không gửi chữ đi đâu): tiếng Anh tải "
            "~32 MB lần đầu; Trung giản thể, Nhật, Hàn dịch qua tiếng Anh, thêm ~44 MB mỗi tiếng. "
            "Bản nháp dịch sát chữ; bản dịch của bộ dịch chính thay vào khi trang đứng yên."
        )
        self.fast_draft.setChecked(s.fast_draft)
        self.game_draft = QCheckBox("Game, video: hiện ngay bản dịch nháp của câu thoại, phụ đề")
        self.game_draft.setToolTip(
            "Câu từ 4 từ trở lên có bản dịch nháp gần như ngay, vài giây sau bản dịch của bộ dịch "
            "chính thay vào. Dùng chung model với bản nháp khi đọc web, tốn thêm RAM khi chơi. "
            "Tắt nếu không muốn thấy chữ đổi một lần."
        )
        self.game_draft.setChecked(s.game_draft)
        self.use_spare_room = QCheckBox("Chữ dịch dài được dùng chỗ trống cạnh chữ gốc")
        self.use_spare_room.setToolTip(
            "Câu dịch dài hơn chữ gốc thì viết tiếp sang phần nền trơn trong cùng khung thoại, "
            "nút, menu thay vì co nhỏ. Dừng trước viền khung, hình vẽ và chữ khác. Tắt: chữ dịch "
            "luôn nằm trong khung chữ gốc."
        )
        self.use_spare_room.setChecked(s.use_spare_room)
        self.comic_mode = QCheckBox("Đọc truyện tranh: tách từng bong bóng thoại (web, vùng chọn)")
        self.comic_mode.setToolTip(
            "Dò bong bóng thoại trên trang truyện (manga, manhua, webtoon) rồi đọc chữ theo từng "
            "bong bóng, để lời hai nhân vật không dính nhau. Chỉ đọc khi trang đứng yên. Tải model "
            "11 MB lần đầu bật, chạy trên máy."
        )
        self.comic_mode.setChecked(s.comic_mode)
        self.subtitle_only = QCheckBox("Dịch cả cửa sổ: chỉ dịch phụ đề (tự tìm vùng phụ đề)")
        self.subtitle_only.setToolTip(
            "Cho phim, video, đoạn phim trong game: chỉ dịch dòng chữ căn giữa ở nửa dưới cửa sổ "
            "(phụ đề), bỏ qua menu, nút và chữ ở góc màn hình. Vùng phụ đề tự dời theo chỗ phụ đề "
            "hiện. Tắt khi muốn dịch cả menu game."
        )
        self.subtitle_only.setChecked(s.subtitle_only)
        self.watch_after_select = QCheckBox("Chọn vùng xong thì tự dịch lại khi chữ trong vùng đổi")
        self.watch_after_select.setToolTip(
            "Như bật tự đọc lại (theo dõi vùng): chuyển cảnh, câu thoại mới là dịch lại; chữ "
            "mất thì bản dịch cũng mất. Tắt nếu chỉ muốn dịch một lần."
        )
        self.watch_after_select.setChecked(s.watch_after_select)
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
        tr_form.addRow(self.hint_from_title)
        tr_form.addRow(self.learn_names)
        tr_form.addRow(self.fast_draft)
        tr_form.addRow(self.game_draft)
        tr_form.addRow(self.use_spare_room)
        tr_form.addRow(self.comic_mode)
        tr_form.addRow(self.subtitle_only)
        tr_form.addRow(self.watch_after_select)
        tr_form.addRow("Model trên máy:", model_row)
        tr_form.addRow("", self.model_note)
        tr_form.addRow("Nhịp gọi Gemini tối thiểu:", self.min_call)

        # --- hiển thị ---
        self.mode = _combo(MODE_CHOICES, s.overlay_mode)
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(30, 100)
        self.opacity.setValue(s.overlay_opacity_pct)
        self.opacity_label = QLabel(f"{s.overlay_opacity_pct}%")
        self.opacity.setToolTip(
            "Độ đậm nền bản dịch ở kiểu song ngữ. Kiểu che chữ gốc luôn che kín để chữ gốc không "
            "lộ bóng ra sau chữ dịch."
        )
        self.opacity.valueChanged.connect(lambda v: self.opacity_label.setText(f"{v}%"))
        op_row = QHBoxLayout()
        op_row.addWidget(self.opacity, 1)
        op_row.addWidget(self.opacity_label)
        self.font_max = QSpinBox()
        self.font_max.setRange(10, 72)
        self.font_max.setSuffix(" px")
        self.font_max.setValue(s.overlay_font_max_px)
        self.font_max.setToolTip("Chữ tự co cho vừa khung gốc, không lớn hơn cỡ này")
        self.font_min = QSpinBox()
        self.font_min.setRange(9, 24)
        self.font_min.setSuffix(" px")
        self.font_min.setValue(s.overlay_font_min_px)
        self.font_min.setToolTip(
            "Kiểu song ngữ: không co chữ nhỏ hơn cỡ này, chữ dài thì khung cao thêm. Kiểu che chữ "
            "gốc: chữ dịch luôn nằm trong khung chữ gốc, thiếu chỗ thì co tới 8 px rồi rút gọn. "
            "Dưới 12 px, chữ có hai dấu như Ỗ, Ẫ, Ữ khó đọc ở mọi phông; Tahoma đọc rõ hơn."
        )
        fonts = vietnamese_fonts()
        self.font_box = _combo([(f, f) for f in fonts], s.overlay_font)
        self.font_box.setToolTip(
            "Chỉ liệt kê phông có đủ dấu tiếng Việt trên máy này.\n"
            f"Để {DEFAULT_FONT}: chữ game có chân thì bản dịch cũng dùng phông có chân.\n"
            "Chọn phông khác: mọi bản dịch dùng đúng phông đó."
        )
        self.bold_box = QCheckBox("In đậm")
        self.bold_box.setChecked(s.overlay_bold)
        self.style_box = _combo(STYLE_CHOICES, s.text_style)
        self.style_box.setToolTip("Dùng cho kiểu song ngữ và phụ đề giọng nói")
        self.preview = QLabel(VI_SAMPLE)
        self.preview.setMinimumHeight(40)
        self.preview.setStyleSheet("background: #202020; color: white; padding: 4px;")
        self.font_box.currentIndexChanged.connect(self._update_preview)
        self.bold_box.toggled.connect(self._update_preview)
        font_row = QHBoxLayout()
        font_row.addWidget(self.font_box, 1)
        font_row.addWidget(self.bold_box)
        view_box = QGroupBox("Hiển thị bản dịch")
        view_form = QFormLayout(view_box)
        view_form.addRow("Kiểu hiện:", self.mode)
        self.bg_box = _combo(BG_CHOICES, s.overlay_bg)
        self.bg_box.setToolTip("Nền của bản dịch khi che chữ gốc")
        view_form.addRow("Nền bản dịch:", self.bg_box)
        view_form.addRow("Phông chữ:", font_row)
        view_form.addRow("Xem thử:", self.preview)
        view_form.addRow("Kiểu chữ song ngữ:", self.style_box)
        view_form.addRow("Độ đậm nền:", op_row)
        view_form.addRow("Cỡ chữ tối đa:", self.font_max)
        view_form.addRow("Cỡ chữ tối thiểu:", self.font_min)

        # --- giọng nói ---
        self.voice_model = _combo(VOICE_MODEL_CHOICES, s.voice_model)
        self.voice_model.setToolTip(
            "Model chuyển giọng nói thành chữ, chạy trên máy, miễn phí. Lần đầu bật sẽ tải model "
            "về. SenseVoice nhanh gấp nhiều lần Whisper nhưng chỉ nghe được tiếng Anh, Trung, "
            "Nhật, Hàn, Quảng Đông."
        )
        self.voice_lang = _combo(VOICE_LANG_CHOICES, s.voice_lang)
        self.voice_denoise = QCheckBox("Lọc nhạc nền khi tìm lời thoại (nhạc to hơn giọng)")
        self.voice_denoise.setToolTip(
            "Nhạc game hay video to hơn giọng nói thì vẫn nhận ra chỗ có lời. Tải model 535 KB "
            "lần đầu, tốn thêm chút CPU. Không ảnh hưởng chữ nhận được."
        )
        self.voice_denoise.setChecked(s.voice_denoise)
        self.voice_speakers = QCheckBox("Nhận ra ai đang nói để xưng hô đúng vai")
        self.voice_speakers.setToolTip(
            "Hai người nói chuyện: phân biệt giọng rồi giữ đúng cách xưng hô của từng người (mẹ - "
            "con, sếp - em...). Chỉ dùng khi dịch bằng model trên máy. Tải model 28 MB lần đầu."
        )
        self.voice_speakers.setChecked(s.voice_speakers)
        self.voice_draft = QCheckBox("Hiện ngay bản dịch nháp trong lúc chờ bản dịch chính")
        self.voice_draft.setToolTip(
            "Bản nháp dịch sát chữ, xưng hô có thể chưa đúng; một hai giây sau bản dịch chính thay "
            "vào. Hết lượt dịch Gemini thì vẫn còn bản nháp để đọc."
        )
        self.voice_draft.setChecked(s.voice_draft)
        self.voice_live = QCheckBox("Dịch dần trong lúc người ta còn đang nói")
        self.voice_live.setToolTip(
            "Câu dài thì phụ đề hiện sớm hơn vài giây, chữ có thể đổi khi nghe thêm. Tốn thêm CPU. "
            "Chỉ chạy khi bật bản dịch nháp."
        )
        self.voice_live.setChecked(s.voice_live)
        self.voice_live.setEnabled(s.voice_draft)
        self.voice_draft.toggled.connect(self.voice_live.setEnabled)
        self.voice_original = QCheckBox("Hiện cả câu gốc phía trên bản dịch")
        self.voice_original.setChecked(s.voice_show_original)
        self.voice_font = QSpinBox()
        self.voice_font.setRange(14, 60)
        self.voice_font.setSuffix(" px")
        self.voice_font.setValue(max(14, min(60, s.voice_font_px)))
        voice_box = QGroupBox("Dịch giọng nói (phụ đề)")
        voice_form = QFormLayout(voice_box)
        self.voice_source = _combo(VOICE_SOURCE_CHOICES, s.voice_source)
        self.voice_source.setToolTip(
            "Live Captions: Windows tự nhận giọng (Anh, Nhật, Hàn, Trung...), app đọc chữ của nó "
            "để dịch. Cần bật Live Captions một lần (Win+Ctrl+L) để đồng ý và tải gói ngôn ngữ."
        )
        self.voice_source.currentIndexChanged.connect(self._sync_voice_source)
        voice_form.addRow("Cách nghe:", self.voice_source)
        voice_form.addRow("Model nghe:", self.voice_model)
        voice_form.addRow("Ngôn ngữ nói:", self.voice_lang)
        voice_form.addRow(self.voice_denoise)
        voice_form.addRow(self.voice_speakers)
        voice_form.addRow(self.voice_draft)
        voice_form.addRow(self.voice_live)
        voice_form.addRow(self.voice_original)
        voice_form.addRow("Cỡ chữ phụ đề:", self.voice_font)
        self.sub_position = _combo(POSITION_CHOICES, s.subtitle_position)
        self.sub_opacity = QSpinBox()
        self.sub_opacity.setRange(0, 100)
        self.sub_opacity.setSuffix(" %")
        self.sub_opacity.setValue(max(0, min(100, s.subtitle_opacity_pct)))
        self.sub_opacity.setToolTip("Độ đậm nền phụ đề khi dùng kiểu nền tối (0 = trong suốt)")
        voice_form.addRow("Vị trí phụ đề:", self.sub_position)
        voice_form.addRow("Độ đậm nền phụ đề:", self.sub_opacity)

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

        # Chia thẻ cho cửa sổ không quá cao trên màn laptop 1080p ở 125%.
        self.tabs = QTabWidget()
        for title, box in (
            ("Dịch", tr_box),
            ("Hiển thị", view_box),
            ("Giọng nói", voice_box),
            ("Phím tắt", key_box),
        ):
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.addWidget(box)
            page_layout.addStretch(1)
            self.tabs.addTab(page, title)
        layout = QVBoxLayout(self)
        layout.addWidget(self.tabs)
        layout.addWidget(self.error)
        layout.addWidget(buttons)
        self._result: Settings | None = None
        self._update_preview()
        self._sync_voice_source()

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
            hint_from_title=self.hint_from_title.isChecked(),
            learn_names=self.learn_names.isChecked(),
            fast_draft=self.fast_draft.isChecked(),
            game_draft=self.game_draft.isChecked(),
            use_spare_room=self.use_spare_room.isChecked(),
            comic_mode=self.comic_mode.isChecked(),
            subtitle_only=self.subtitle_only.isChecked(),
            watch_after_select=self.watch_after_select.isChecked(),
            ollama_model=self.ollama_model.currentText().strip() or self._orig.ollama_model,
            window_min_call_ms=self.min_call.value() * 1000,
            overlay_mode=self.mode.currentData(),
            overlay_opacity_pct=self.opacity.value(),
            overlay_font_max_px=self.font_max.value(),
            overlay_font_min_px=self.font_min.value(),
            voice_source=self.voice_source.currentData(),
            voice_model=self.voice_model.currentData(),
            voice_lang=self.voice_lang.currentData(),
            voice_denoise=self.voice_denoise.isChecked(),
            voice_speakers=self.voice_speakers.isChecked(),
            voice_draft=self.voice_draft.isChecked(),
            voice_live=self.voice_live.isChecked(),
            voice_show_original=self.voice_original.isChecked(),
            voice_font_px=self.voice_font.value(),
            overlay_font=self.font_box.currentData() or self._orig.overlay_font,
            overlay_bold=self.bold_box.isChecked(),
            overlay_bg=self.bg_box.currentData(),
            text_style=self.style_box.currentData(),
            subtitle_position=self.sub_position.currentData(),
            subtitle_opacity_pct=self.sub_opacity.value(),
            **self.hotkey_values(),
        )

    def _sync_voice_source(self) -> None:
        # Model Whisper chỉ dùng khi nghe bằng Whisper.
        own = self.voice_source.currentData() != "livecaptions"
        self.voice_model.setEnabled(own)
        self.voice_denoise.setEnabled(own)
        self.voice_speakers.setEnabled(own)

    def _update_preview(self) -> None:
        self.preview.setFont(
            make_font(self.font_box.currentData() or "", 18, self.bold_box.isChecked())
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
