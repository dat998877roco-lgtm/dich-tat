"""Phụ đề tiếng Việt cho dịch giọng nói: dải chữ ở giữa phía dưới màn hình game.

- `SubtitleBoard`: giữ các câu đang hiện, không phụ thuộc Qt (dễ test). Câu mới nghe được hiện
  chữ gốc ngay (mờ hơn), có bản dịch thì thay bằng bản dịch. Mỗi câu ở lại đủ lâu để đọc
  (tính theo độ dài), tối đa `max_lines` câu gần nhất.
- `SubtitleWindow`: cửa sổ trong suốt, luôn trên cùng, chuột bấm xuyên qua, không lọt vào ảnh
  chụp màn hình (để chế độ dịch cả cửa sổ không đọc lại chính phụ đề).
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QPainter
from PySide6.QtWidgets import QWidget


@dataclass
class SubtitleLine:
    line_id: int
    original: str
    translation: str | None
    updated_at: float


class SubtitleBoard:
    def __init__(
        self,
        max_lines: int = 2,
        min_show_s: float = 3.0,
        chars_per_s: float = 15.0,
        max_show_s: float = 10.0,
    ) -> None:
        self.max_lines = max(1, max_lines)
        self._min = min_show_s
        self._cps = chars_per_s
        self._max = max_show_s
        self._lines: list[SubtitleLine] = []

    def heard(self, line_id: int, text: str, now: float) -> None:
        self._lines.append(SubtitleLine(line_id, text, None, now))
        del self._lines[: -self.max_lines]

    def translated(self, line_id: int, text: str, now: float) -> bool:
        """Gắn bản dịch vào câu. False nếu câu đã trôi khỏi màn hình (bỏ qua)."""
        for line in self._lines:
            if line.line_id == line_id:
                line.translation = text
                line.updated_at = now
                return True
        return False

    def show_time(self, line: SubtitleLine) -> float:
        text = line.translation or line.original
        return max(self._min, min(self._max, len(text) / self._cps + 1.0))

    def expire(self, now: float) -> bool:
        """Bỏ câu đã hiện đủ lâu. True nếu có thay đổi."""
        before = len(self._lines)
        self._lines = [ln for ln in self._lines if now - ln.updated_at < self.show_time(ln)]
        return len(self._lines) != before

    def next_expiry(self) -> float | None:
        if not self._lines:
            return None
        return min(ln.updated_at + self.show_time(ln) for ln in self._lines)

    def lines(self) -> list[SubtitleLine]:
        return list(self._lines)

    def clear(self) -> None:
        self._lines = []


_FLAGS = (
    Qt.WindowType.FramelessWindowHint
    | Qt.WindowType.WindowStaysOnTopHint
    | Qt.WindowType.Tool
    | Qt.WindowType.WindowTransparentForInput
    | Qt.WindowType.WindowDoesNotAcceptFocus
)


def subtitle_rect(area: QRect, height: int, bottom_margin_pct: float = 0.08) -> QRect:
    """Dải phụ đề: rộng 80% vùng, cách đáy `bottom_margin_pct` chiều cao vùng."""
    w = max(200, int(area.width() * 0.8))
    x = area.x() + (area.width() - w) // 2
    y = area.y() + area.height() - height - int(area.height() * bottom_margin_pct)
    return QRect(x, max(area.y(), y), w, height)


class SubtitleWindow(QWidget):
    def __init__(self, font_px: int = 26, show_original: bool = True) -> None:
        super().__init__(None, _FLAGS)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.board = SubtitleBoard()
        self.font_px = font_px
        self.show_original = show_original
        self.base_font = QFont("Segoe UI" if sys.platform == "win32" else "DejaVu Sans")
        self.capture_excluded: bool | None = None
        self._area: QRect | None = None
        self._clock: Callable[[], float] = time.monotonic
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._on_timer)

    # ----- vị trí -----
    def set_area(self, area: QRect) -> None:
        """Vùng để đặt phụ đề (toạ độ logic Qt): cửa sổ game hoặc cả màn hình."""
        self._area = QRect(area)
        self._relayout()

    def _relayout(self) -> None:
        if self._area is None:
            return
        rows = 2 * self.board.max_lines if self.show_original else self.board.max_lines
        height = int(rows * self.font_px * 1.45 + 24)
        self.setGeometry(subtitle_rect(self._area, height))

    # ----- nội dung -----
    def _now(self) -> float:
        return self._clock()

    def on_heard(self, line_id: int, text: str) -> None:
        self.board.heard(line_id, text, self._now())
        self._changed()

    def on_translated(self, line_id: int, text: str) -> None:
        if self.board.translated(line_id, text, self._now()):
            self._changed()

    def clear(self) -> None:
        self.board.clear()
        self._timer.stop()
        self.update()

    def _changed(self) -> None:
        if self.isVisible():
            self.raise_()
        self.update()
        self._schedule()

    def _schedule(self) -> None:
        due = self.board.next_expiry()
        if due is None:
            self._timer.stop()
            return
        self._timer.start(max(50, int((due - self._now()) * 1000) + 20))

    def _on_timer(self) -> None:
        if self.board.expire(self._now()):
            self.update()
        self._schedule()

    def showEvent(self, event) -> None:  # noqa: ANN001, N802
        super().showEvent(event)
        if sys.platform == "win32" and self.capture_excluded is None:
            from dichtat.platform.win32 import exclude_from_capture

            self.capture_excluded = exclude_from_capture(int(self.winId()))

    def paint_blocks(self) -> list[tuple[str, bool]]:
        """Các dòng sẽ vẽ, từ trên xuống: (chữ, là bản dịch)."""
        out: list[tuple[str, bool]] = []
        for line in self.board.lines():
            if line.translation is None:
                out.append((line.original, False))
                continue
            if self.show_original and line.original != line.translation:
                out.append((line.original, False))
            out.append((line.translation, True))
        return out

    def paintEvent(self, event) -> None:  # noqa: ANN001, ARG002, N802
        blocks = self.paint_blocks()
        if not blocks:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        flags = int(Qt.TextFlag.TextWordWrap) | int(Qt.AlignmentFlag.AlignHCenter)
        width = float(self.width())
        laid: list[tuple[str, QFont, QColor, float]] = []
        for text, is_translation in blocks:
            font = QFont(self.base_font)
            px = self.font_px if is_translation else max(12, int(self.font_px * 0.72))
            font.setPixelSize(px)
            font.setBold(is_translation)
            h = QFontMetricsF(font).boundingRect(QRectF(0, 0, width - 32, 1e6), flags, text)
            color = QColor(255, 255, 255) if is_translation else QColor(205, 205, 205)
            laid.append((text, font, color, h.height()))
        total = sum(h for *_, h in laid) + 6 * (len(laid) - 1) + 16
        y = max(0.0, self.height() - total)  # bám đáy, dòng mới nhất ở dưới cùng
        bg = QColor(0, 0, 0)
        bg.setAlphaF(0.62)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(QRectF(0, y, width, min(total, self.height())), 8, 8)
        y += 8
        for text, font, color, h in laid:
            painter.setFont(font)
            painter.setPen(color)
            painter.drawText(QRectF(16, y, width - 32, h), flags, text)
            y += h + 6
        painter.end()
