"""Vẽ câu dịch có cụm từ khác màu, như chữ gốc của game (render/word_colors.py tìm màu).

Cả câu vẽ một lần cho mỗi màu, mỗi lần chỉ để lộ phần chữ mang màu đó. Nhờ vậy cỡ chữ, xuống dòng,
viền và khử răng cưa y hệt câu một màu.
"""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QPainter,
    QPainterPath,
    QTextLayout,
    QTextOption,
)

from dichtat.render.text_style import draw_text, outline_color_for

RGB = tuple[int, int, int]
TextTint = tuple[int, int, RGB]  # đầu, cuối trong câu dịch, màu


def moved_tints(text: str, tints: Sequence[TextTint], shown: str) -> tuple[TextTint, ...]:
    """Vị trí các cụm trong `shown`, chữ thật sự vẽ: `text` đã đổi dấu cách thành loại không ngắt,
    bị cắt đuôi "…" hay được rút gọn. Cụm không còn nguyên thì bỏ màu của nó."""
    now = shown.replace("\u00a0", " ")
    old = text.replace("\u00a0", " ")
    out = []
    for start, end, color in tints:
        phrase = old[start:end]
        if now[start:end] != phrase or now[:start] != old[:start]:
            if not phrase or now.count(phrase) != 1:
                continue
            start = now.index(phrase)
        out.append((start, start + len(phrase), color))
    return tuple(out)


def span_rects(
    text: str, span: tuple[int, int], font: QFont, rect: QRectF, flags: int
) -> list[QRectF]:
    """Khung phần `span` trên từng hàng khi draw_text vẽ `text` với cùng `rect`, `flags`."""
    fm = QFontMetricsF(font)
    layout = QTextLayout(text.replace("\n", "\u2028"), font)
    option = QTextOption()
    wraps = bool(flags & int(Qt.TextFlag.TextWordWrap))
    option.setWrapMode(QTextOption.WrapMode.WordWrap if wraps else QTextOption.WrapMode.NoWrap)
    layout.setTextOption(option)
    lines = []
    layout.beginLayout()
    while (line := layout.createLine()).isValid():
        line.setLineWidth(rect.width() if wraps else 1e6)
        lines.append(line)
    layout.endLayout()
    step = fm.lineSpacing()
    top = rect.y()
    if flags & int(Qt.AlignmentFlag.AlignVCenter):
        top += (rect.height() - step * (len(lines) - 1) - fm.height()) / 2
    out = []
    for n, line in enumerate(lines):
        first, last = line.textStart(), line.textStart() + line.textLength()
        a, b = max(first, span[0]), min(last, span[1])
        if a >= b:
            continue
        x0, x1 = line.cursorToX(a)[0], line.cursorToX(b)[0]
        spare = rect.width() - line.naturalTextWidth() if wraps else 0.0
        shift = 0.0
        if flags & int(Qt.AlignmentFlag.AlignHCenter):
            shift = spare / 2
        elif flags & int(Qt.AlignmentFlag.AlignRight):
            shift = spare
        # Nét chữ thò ra ngoài bề rộng chữ một chút; hàng đầu, hàng cuối nới ra cho dấu và viền.
        side = 0.08 * font.pixelSize()
        up = step / 2 if n == 0 else 0.0
        down = step / 2 if n == len(lines) - 1 else 0.0
        out.append(
            QRectF(
                rect.x() + shift + x0 - side,
                top + n * step - up,
                x1 - x0 + 2 * side,
                step + up + down,
            )
        )
    return out


def draw_tinted(
    painter: QPainter,
    rect: QRectF,
    flags: int,
    text: str,
    color: QColor,
    tints: Sequence[TextTint],
    outline: QColor | None = None,
    outline_px: float = 0.0,
) -> None:
    """Như draw_text, với các cụm trong `tints` mang màu riêng."""
    parts = []
    for start, end, rgb in tints:
        path = QPainterPath()
        for spot in span_rects(text, (start, end), painter.font(), rect, flags):
            path.addRect(spot)
        if not path.isEmpty():
            parts.append((path, QColor(*rgb)))
    if not parts:
        draw_text(painter, rect, flags, text, color, outline, outline_px)
        return
    wide = 4 * QFontMetricsF(painter.font()).height()
    rest = QPainterPath()
    rest.addRect(rect.adjusted(-wide, -wide, wide, wide))
    for path, _ in parts:
        rest = rest.subtracted(path)
    for path, ink in [(rest, color), *parts]:
        painter.save()
        painter.setClipPath(path, Qt.ClipOperation.IntersectClip)
        edge = None if outline is None else outline_color_for(ink)
        draw_text(painter, rect, flags, text, ink, edge, outline_px)
        painter.restore()
