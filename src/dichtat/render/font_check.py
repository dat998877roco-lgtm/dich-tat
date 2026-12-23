"""Kiểm tra lỗi phông khi vẽ chữ: ô vuông (thiếu chữ) và dấu bị cắt.

Dùng cho bài tự kiểm tra `--render-test` và unit test. Hai lỗi người dùng gặp nhiều nhất khi
hiện bản dịch tiếng Việt đè lên game:
- Ô vuông/chữ trống: không phông nào trên máy có chữ đó, kể cả phông dự phòng của Qt.
- Dấu bị cắt: chữ hoa nhiều dấu (Ặ, Ỗ, Ẫ) cao hơn khung dòng, Qt cắt phần thừa.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QTextLayout

from dichtat.render.text_style import draw_text


def missing_glyphs(font: QFont, text: str) -> str:
    """Các chữ hiện thành ô vuông dù Qt đã thử phông dự phòng (glyph 0 = .notdef)."""
    missing = []
    for ch in sorted(set(text)):
        if ch.isspace():
            continue
        layout = QTextLayout(ch, font)
        layout.beginLayout()
        line = layout.createLine()
        line.setLineWidth(1e6)
        layout.endLayout()
        runs = layout.glyphRuns()
        if not runs or any(0 in run.glyphIndexes() for run in runs):
            missing.append(ch)
    return "".join(missing)


def _ink_rows(img: QImage) -> tuple[int, int] | None:
    ptr = img.constBits()
    a = np.frombuffer(ptr, np.uint8).reshape(img.height(), img.bytesPerLine())
    alpha = a[:, : img.width() * 4].reshape(img.height(), img.width(), 4)[:, :, 3]
    rows = np.where(alpha.max(axis=1) > 40)[0]
    return (int(rows[0]), int(rows[-1])) if rows.size else None


def render_ink(
    font: QFont, text: str, box: QRectF, flags: int, clip: bool
) -> tuple[int, int] | None:
    """Vẽ chữ vào `box` (lề rộng xung quanh), trả về hàng điểm ảnh có mực trên cùng/dưới cùng."""
    margin = int(box.height()) + 40
    img = QImage(
        int(box.width()) + 2 * margin,
        int(box.height()) + 2 * margin,
        QImage.Format.Format_ARGB32_Premultiplied,
    )
    img.fill(0)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setFont(font)
    f = flags & ~int(Qt.TextFlag.TextDontClip)
    if not clip:
        f |= int(Qt.TextFlag.TextDontClip)
    draw_text(p, box.translated(margin, margin), f, text, QColor(255, 255, 255))
    p.end()
    return _ink_rows(img)


def clipped_px(font: QFont, text: str, box: QRectF, flags: int) -> int:
    """Số hàng điểm ảnh của chữ bị cắt mất nếu vẽ trong `box` mà không có TextDontClip."""
    a = render_ink(font, text, box, flags, clip=True)
    b = render_ink(font, text, box, flags, clip=False)
    if a is None or b is None:
        return 0
    return max(0, a[0] - b[0]) + max(0, b[1] - a[1])


def color_fringe(font: QFont, text: str) -> int:
    """Độ lệch màu lớn nhất (0-255) khi vẽ chữ trắng lên nền tối đặc.

    Khử răng cưa xám cho 0; ClearType (subpixel) để lại viền xanh/cam, lệch hàng chục đơn vị.
    """
    px = max(8, font.pixelSize())
    img = QImage(px * max(4, len(text)), px * 3, QImage.Format.Format_RGB32)
    img.fill(QColor(24, 24, 24))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setFont(font)
    # Vẽ đúng như app (qua draw_text), để đo chính đường vẽ chữ của lớp phủ và phụ đề.
    box = QRectF(0, 0, img.width(), img.height())
    draw_text(p, box, int(Qt.AlignmentFlag.AlignVCenter), text, QColor(255, 255, 255))
    p.end()
    a = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
    rgb = a[:, : img.width() * 4].reshape(img.height(), img.width(), 4)[:, :, :3].astype(np.int16)
    return int((rgb.max(axis=2) - rgb.min(axis=2)).max())
