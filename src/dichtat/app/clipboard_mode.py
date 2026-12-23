"""Dịch chữ được chép vào clipboard: dùng kèm công cụ móc chữ của game (Textractor, LunaHook...).

Công cụ móc chữ đọc thẳng câu thoại trong bộ nhớ game rồi chép vào clipboard, nên chữ đúng
100%, không phụ thuộc OCR. App chỉ việc theo dõi clipboard, làm sạch chữ, rồi đưa vào hàng dịch
chung với phụ đề giọng nói (`VoiceTranslator` với nguồn SOURCE_TEXT). Người dùng tự bôi đen và
Ctrl+C một câu ở bất cứ đâu cũng được dịch như vậy.

Các lỗi chữ hay gặp từ công cụ móc chữ (tham khảo tính năng "Remove Repeated Characters/Phrases"
của Textractor, chỉ lấy ý tưởng, không lấy code vì Textractor là GPL):
- mỗi ký tự lặp lại vài lần: "ここここんんんん" -> "こん"
- cả câu lặp hai lần liền nhau: "こんにちはこんにちは" -> "こんにちは"
- câu bị ngắt dòng giữa chừng theo khung thoại của game.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtGui import QClipboard

log = logging.getLogger("dichtat.clipboard")

MAX_CHARS = 500  # dài hơn thì không phải câu thoại (chép cả trang web...), không hiện phụ đề
_SPACES = re.compile(r"[ \t\u3000\u00a0]+")


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x3040 <= o <= 0x30FF  # hiragana, katakana
        or 0x3400 <= o <= 0x9FFF  # chữ Hán
        or 0xAC00 <= o <= 0xD7AF  # hangul
        or 0xFF00 <= o <= 0xFFEF  # chữ, dấu toàn khổ
        or 0x3000 <= o <= 0x303F  # dấu câu CJK
    )


def _collapse_char_repeats(s: str) -> str:
    """Mỗi ký tự lặp đúng k lần liên tiếp trên toàn câu (k = 2..6): giữ một lần.

    Lặp 2 lần cần ít nhất 3 nhóm để không cắt nhầm chữ thật ngắn ("ああ", "Oo").
    """
    n = len(s)
    for k in range(6, 1, -1):
        if n % k or n // k < (3 if k == 2 else 2):
            continue
        if all(s[i : i + k] == s[i] * k for i in range(0, n, k)):
            return s[::k]
    return s


def _collapse_doubled(s: str) -> str:
    """Cả câu lặp lại hai lần liền nhau (có thể cách một khoảng trắng): giữ một lần."""
    n = len(s)
    if n >= 8 and n % 2 == 0 and s[: n // 2] == s[n // 2 :]:
        return s[: n // 2]
    if n >= 9 and n % 2 == 1 and s[n // 2] == " " and s[: n // 2] == s[n // 2 + 1 :]:
        return s[: n // 2]
    return s


def clean_clip_text(text: str) -> str:
    """Làm sạch chữ chép từ game. Trả về "" nếu không có chữ cái nào (số, ký hiệu, rỗng)."""
    lines = [_SPACES.sub(" ", ln).strip() for ln in text.replace("\r", "\n").split("\n")]
    out = ""
    for ln in lines:
        if not ln:
            continue
        if out and not (_is_cjk(out[-1]) and _is_cjk(ln[0])):
            out += " "
        out += ln  # chữ Nhật/Trung bị ngắt dòng: nối liền, không chèn khoảng trắng
    out = _collapse_doubled(_collapse_char_repeats(out))
    if not any(ch.isalpha() for ch in out):
        return ""
    return out


class ClipboardWatcher(QObject):
    """Theo dõi clipboard ở luồng giao diện, phát `text_copied` với câu đã làm sạch.

    - Chờ `debounce_ms` sau lần đổi cuối (công cụ móc chữ có thể chép vài lần liền cho một câu).
    - Bỏ qua chữ do chính app chép (nút "Sao chép" trong lịch sử, cửa sổ kết quả).
    - Bỏ qua chữ đã có sẵn lúc bật và câu trùng câu vừa dịch.
    """

    text_copied = Signal(str)
    skipped = Signal(str)  # lý do bỏ qua, để hiện ở thanh trạng thái

    def __init__(
        self,
        clipboard: QClipboard,
        debounce_ms: int = 150,
        max_chars: int = MAX_CHARS,
        owns: Callable[[], bool] | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._cb = clipboard
        self._owns = owns or clipboard.ownsClipboard
        self.max_chars = max_chars
        self._last = ""
        self._active = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(debounce_ms)
        self._timer.timeout.connect(self._read)

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> None:
        if self._active:
            return
        self._last = clean_clip_text(self._cb.text())
        self._cb.dataChanged.connect(self._on_changed)
        self._active = True

    def stop(self) -> None:
        if not self._active:
            return
        self._active = False
        self._timer.stop()
        try:
            self._cb.dataChanged.disconnect(self._on_changed)
        except (RuntimeError, TypeError):  # đã ngắt sẵn
            pass

    def _on_changed(self) -> None:
        if self._active:
            self._timer.start()

    def _read(self) -> None:
        if not self._active:
            return
        try:
            if self._owns():
                return
            raw = self._cb.text()
        except RuntimeError as e:  # clipboard đang bị app khác giữ
            log.debug("Không đọc được clipboard: %s", e)
            return
        text = clean_clip_text(raw)
        if not text or text == self._last:
            return
        self._last = text
        if len(text) > self.max_chars:
            self.skipped.emit(
                f"Bỏ qua đoạn chép dài {len(text)} ký tự (phụ đề chỉ dịch câu dưới "
                f"{self.max_chars} ký tự)"
            )
            return
        log.info("Clipboard -> %r", text)
        self.text_copied.emit(text)
