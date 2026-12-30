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

from dichtat.render.text_style import (
    DEFAULT_FONT,
    STYLE_OUTLINE,
    draw_text,
    keep_last_words,
    make_font,
    outline_color_for,
)
from dichtat.render.tidy_wrap import even_width, keep_compounds

POSITIONS = ("bottom", "top")
_FLAGS_TEXT = int(Qt.TextFlag.TextWordWrap) | int(Qt.AlignmentFlag.AlignHCenter)


@dataclass
class SubtitleLine:
    line_id: int
    original: str
    translation: str | None
    updated_at: float
    # Câu nói tiếp các mẩu trước (nghe giọng): có bản dịch cả câu thì bỏ các mẩu đó.
    replaces: frozenset[int] = frozenset()
    whole: str = ""
    draft: bool = False  # `translation` là bản nháp, bản dịch thật tới sau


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
        # Câu đang nói dở, luôn nằm dưới cùng và không đẩy câu nào đi: câu trên nó còn đang đọc.
        self._live: SubtitleLine | None = None

    def heard(self, line_id: int, text: str, now: float) -> None:
        line = SubtitleLine(line_id, text, None, now)
        if self._live is not None:  # giữ bản dịch dở tới khi có bản dịch cả câu
            line.translation, line.draft = self._live.translation, True
            self._live = None
        self._lines.append(line)
        del self._lines[: -self.max_lines]

    def live(self, text: str, translation: str, now: float) -> None:
        """Câu đang nói dở dài thêm. Bản dịch rỗng: bỏ câu đó."""
        self._live = SubtitleLine(0, text, translation, now, draft=True) if translation else None

    def joined(self, line_id: int, before_id: int, whole: str) -> None:
        """Câu `line_id` nói tiếp câu `before_id`: bản dịch của nó sẽ là của cả câu `whole`. Tới
        lúc đó mới bỏ mẩu trước, để người xem không bị mất chữ đang đọc."""
        known = {ln.line_id: ln for ln in self._lines}
        if (line := known.get(line_id)) is not None:
            before = known.get(before_id)
            line.replaces = frozenset({before_id}) | (before.replaces if before else frozenset())
            line.whole = whole

    def translated(self, line_id: int, text: str, now: float) -> bool:
        """Gắn bản dịch vào câu. False nếu câu đã trôi khỏi màn hình (bỏ qua)."""
        return self._set(line_id, text, now, draft=False)

    def drafted(self, line_id: int, text: str, now: float) -> bool:
        """Gắn bản nháp. False nếu câu đã trôi mất, hoặc bản dịch thật đã tới trước."""
        return self._set(line_id, text, now, draft=True)

    def _set(self, line_id: int, text: str, now: float, draft: bool) -> bool:
        for line in self._lines:
            if line.line_id == line_id:
                if draft and line.translation is not None and not line.draft:
                    return False
                line.draft = draft
                line.translation = text
                line.updated_at = now
                if line.whole:
                    line.original = line.whole
                    self._lines = [ln for ln in self._lines if ln.line_id not in line.replaces]
                return True
        return False

    def show_time(self, line: SubtitleLine) -> float:
        text = line.translation or line.original
        return max(self._min, min(self._max, len(text) / self._cps + 1.0))

    def expire(self, now: float) -> bool:
        """Bỏ câu đã hiện đủ lâu. True nếu có thay đổi."""
        before = len(self.lines())
        self._lines = [ln for ln in self._lines if now - ln.updated_at < self.show_time(ln)]
        if self._live is not None and now - self._live.updated_at >= self.show_time(self._live):
            self._live = None
        return len(self.lines()) != before

    def next_expiry(self) -> float | None:
        return min((ln.updated_at + self.show_time(ln) for ln in self.lines()), default=None)

    def lines(self) -> list[SubtitleLine]:
        return [*self._lines, self._live] if self._live is not None else list(self._lines)

    def clear(self) -> None:
        self._lines = []
        self._live = None


_FLAGS = (
    Qt.WindowType.FramelessWindowHint
    | Qt.WindowType.WindowStaysOnTopHint
    | Qt.WindowType.Tool
    | Qt.WindowType.WindowTransparentForInput
    | Qt.WindowType.WindowDoesNotAcceptFocus
)


def subtitle_rect(
    area: QRect,
    height: int,
    position: str = "bottom",
    margin_pct: float = 0.08,
    max_width: int | None = None,
) -> QRect:
    """Dải phụ đề rộng 80% vùng, cách đáy (hoặc đỉnh) `margin_pct` chiều cao vùng.

    Đặt phía trên khi game/video đã có phụ đề gốc hoặc thanh kỹ năng ở dưới.
    `max_width`: trên màn hình siêu rộng (3440 px) dòng dài 2700 px rất khó đọc, giới hạn lại.
    """
    w = max(200, int(area.width() * 0.8))
    if max_width is not None:
        w = max(200, min(w, max_width))
    x = area.x() + (area.width() - w) // 2
    margin = int(area.height() * margin_pct)
    if position == "top":
        y = area.y() + margin
    else:
        y = area.y() + area.height() - height - margin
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
        self.font_family = DEFAULT_FONT
        self.bold = True
        self.text_style = "box"  # "box": nền tối mờ | "outline": chữ viền, không nền
        self.bg_opacity = 0.62
        self.position = "bottom"
        self.capture_excluded: bool | None = None
        self.painted: list[str] = []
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

    def _base_height(self) -> int:
        rows = 2 * self.board.max_lines if self.show_original else self.board.max_lines
        return int(rows * self.font_px * 1.45 + 24)

    def _max_width(self) -> int:
        return int(self.font_px * 48)  # khoảng 70-90 ký tự một dòng

    def _relayout(self, height: int | None = None) -> None:
        if self._area is None:
            return
        h = self._base_height() if height is None else height
        self.setGeometry(subtitle_rect(self._area, h, self.position, max_width=self._max_width()))

    def _layout(self, width: float) -> list[tuple[str, QFont, QColor, float]]:
        laid: list[tuple[str, QFont, QColor, float]] = []
        for raw, is_translation in self.paint_blocks():
            text = keep_last_words(raw) if is_translation else raw
            px = self.font_px if is_translation else max(12, int(self.font_px * 0.72))
            font = make_font(self.font_family, px, self.bold and is_translation)
            if is_translation:
                text = keep_compounds(font, text, width - 32)
            h = QFontMetricsF(font).boundingRect(QRectF(0, 0, width - 32, 1e6), _FLAGS_TEXT, text)
            color = QColor(255, 255, 255) if is_translation else QColor(215, 215, 215)
            laid.append((text, font, color, h.height()))
        return laid

    @staticmethod
    def _total(laid: list[tuple[str, QFont, QColor, float]]) -> float:
        return sum(h for *_, h in laid) + 6 * max(0, len(laid) - 1) + 16

    def _fit_height(self) -> None:
        """Câu dài xuống nhiều dòng: nới cửa sổ (tối đa 45% vùng) thay vì cắt mất câu mới nhất."""
        if self._area is None:
            return
        need = int(self._total(self._layout(float(self.width()))) + 1)
        cap = max(self._base_height(), int(self._area.height() * 0.45))
        want = max(self._base_height(), min(need, cap))
        if want != self.height():
            self._relayout(want)

    def apply_style(
        self,
        font_px: int,
        show_original: bool,
        family: str = "",
        bold: bool = True,
        text_style: str = "box",
        bg_opacity_pct: int = 62,
        position: str = "bottom",
    ) -> None:
        """Áp dụng cài đặt hiển thị phụ đề (gọi lại được khi đang hiện)."""
        self.font_px = max(14, min(60, font_px))
        self.show_original = show_original
        self.font_family = family or DEFAULT_FONT
        self.bold = bold
        self.text_style = text_style
        self.bg_opacity = max(0.0, min(1.0, bg_opacity_pct / 100))
        self.position = position if position in POSITIONS else "bottom"
        self._relayout()
        self.update()

    # ----- nội dung -----
    def _now(self) -> float:
        return self._clock()

    def on_heard(self, line_id: int, text: str) -> None:
        self.board.heard(line_id, text, self._now())
        self._changed()

    def on_live(self, text: str, translation: str) -> None:
        self.board.live(text, translation, self._now())
        self._changed()

    def on_joined(self, line_id: int, before_id: int, whole: str) -> None:
        self.board.joined(line_id, before_id, whole)

    def on_translated(self, line_id: int, text: str) -> None:
        if self.board.translated(line_id, text, self._now()):
            self._changed()

    def on_drafted(self, line_id: int, text: str) -> None:
        if self.board.drafted(line_id, text, self._now()):
            self._changed()

    def clear(self) -> None:
        self.board.clear()
        self._timer.stop()
        self.update()

    def _changed(self) -> None:
        self._fit_height()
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
            self._fit_height()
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
        flags = _FLAGS_TEXT | int(Qt.TextFlag.TextDontClip)
        width = float(self.width())
        laid = self._layout(width)
        # Vẫn không đủ chỗ (đã nới tối đa): bỏ dòng cũ nhất, luôn giữ câu mới nhất.
        while len(laid) > 1 and self._total(laid) > self.height():
            laid.pop(0)
        # Để test và nhật ký biết dòng nào thật sự hiện (bỏ dấu cách không ngắt chỉ dùng khi vẽ).
        self.painted = [text.replace("\u00a0", " ") for text, *_ in laid]
        total = self._total(laid)
        # Phụ đề dưới: bám đáy (câu mới nhất sát mép dưới). Phụ đề trên: bám đỉnh.
        y = 0.0 if self.position == "top" else max(0.0, self.height() - total)
        outlined = self.text_style == STYLE_OUTLINE
        if not outlined and self.bg_opacity > 0:
            bg = QColor(0, 0, 0)
            bg.setAlphaF(self.bg_opacity)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bg)
            painter.drawRoundedRect(QRectF(0, y, width, min(total, self.height())), 8, 8)
        y += 8
        for text, font, color, h in laid:
            painter.setFont(font)
            wide = even_width(font, text, width - 32)
            box = QRectF((width - wide) / 2, y, wide, h)
            if outlined:
                px = max(1.0, font.pixelSize() / 12)
                draw_text(painter, box, flags, text, color, outline_color_for(color), px)
            else:
                draw_text(painter, box, flags, text, color)
            y += h + 6
        painter.end()
