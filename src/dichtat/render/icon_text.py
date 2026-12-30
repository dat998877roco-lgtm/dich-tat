"""Vẽ hình phím bấm vào giữa câu dịch: "Nhấn [hình phím] để mở bản đồ" (core/inline_icons.py).

Trong chữ đem đi bố cục, mỗi hình là một dãy dấu cách không ngắt rộng bằng hình: đo cỡ chữ, xuống
dòng, rút gọn chạy như chữ thường. Vẽ chữ xong mới đặt hình vào các chỗ trống đó.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QFontMetricsF, QImage, QPainter, QTextLayout, QTextOption

from dichtat.core.inline_icons import split_marks

_NBSP = "\u00a0"
_ICON_GAP = re.compile(f"{_NBSP}{{3,}}")
_ICON_HEIGHT = 1.2  # hình cao bằng chừng này lần cỡ chữ
_NBSP_WIDTH = 0.27  # bề ngang dấu cách so với cỡ chữ (Segoe UI 0,274)


def place_icons(text: str, pictures: Sequence[np.ndarray]) -> tuple[str, tuple[np.ndarray, ...]]:
    """Đổi [K1], [K2] thành chỗ trống không ngắt dòng đủ rộng cho hình, kèm các hình theo đúng thứ
    tự trong câu dịch."""
    if not pictures:
        return text, ()
    out, order = "", []
    for part in split_marks(text, len(pictures)):
        if isinstance(part, str):
            glued = part[0] in ",.;:!?…)" if part else False
            out += part if not out or glued else f" {part}"
            continue
        h, w = pictures[part].shape[:2]
        gap = max(3, math.ceil((_ICON_HEIGHT * w / max(1, h) + 0.1) / _NBSP_WIDTH))
        out += (" " if out else "") + _NBSP * gap
        order.append(pictures[part])
    return out, tuple(order)


def icon_rects(text: str, font: QFont, rect: QRectF, flags: int) -> list[QRectF]:
    """Chỗ vẽ từng hình trong `text` khi chữ được vẽ bằng draw_text với cùng `rect`, `flags`."""
    gaps = [(m.start(), m.end()) for m in _ICON_GAP.finditer(text)]
    if not gaps:
        return []
    fm = QFontMetricsF(font)
    layout = QTextLayout(text, font)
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
    whole = step * (len(lines) - 1) + fm.height()
    top = rect.y()
    if flags & int(Qt.AlignmentFlag.AlignVCenter):
        top += (rect.height() - whole) / 2
    side = _ICON_HEIGHT * font.pixelSize()
    out = []
    for start, end in gaps:
        for n, line in enumerate(lines):
            if not line.textStart() <= start < line.textStart() + line.textLength():
                continue
            x0, x1 = line.cursorToX(start)[0], line.cursorToX(end)[0]
            spare = rect.width() - line.naturalTextWidth()
            shift = 0.0
            if flags & int(Qt.AlignmentFlag.AlignHCenter):
                shift = spare / 2
            elif flags & int(Qt.AlignmentFlag.AlignRight):
                shift = spare
            # Giữa hình ngang giữa chữ hoa, như hình phím trong chữ gốc.
            middle = top + n * step + fm.ascent() - fm.capHeight() / 2
            out.append(QRectF(rect.x() + shift + x0, middle - side / 2, x1 - x0, side))
            break
    return out


def draw_icons(
    painter: QPainter, icons: Sequence[np.ndarray], text: str, font: QFont, rect: QRectF, flags: int
) -> None:
    for picture, room in zip(icons, icon_rects(text, font, rect, flags), strict=False):
        rgba = np.ascontiguousarray(picture)
        h, w = rgba.shape[:2]
        image = QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)
        wide = min(room.width(), room.height() * w / h)
        high = wide * h / w
        spot = QRectF(room.center().x() - wide / 2, room.center().y() - high / 2, wide, high)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawImage(spot, image)
