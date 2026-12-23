"""Phông và cách vẽ chữ dùng chung cho lớp phủ bản dịch và phụ đề.

- Chỉ đề xuất phông có bộ chữ tiếng Việt (đủ dấu ă, ơ, ư, ễ, ặ...), để chữ không bị ô vuông
  hoặc mất dấu.
- Kiểu "outline": chữ có viền tương phản, không nền. Đọc được trên mọi cảnh video/game mà
  không che hình; viền vẽ bằng cách in chữ lệch quanh 8 hướng (giữ được xuống dòng tự động).
"""

from __future__ import annotations

import functools
import sys
import unicodedata

from PySide6.QtCore import QPointF, QRectF
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QRawFont

STYLE_BOX = "box"  # nền tối mờ phía sau chữ
STYLE_OUTLINE = "outline"  # chữ viền, không nền
TEXT_STYLES = (STYLE_BOX, STYLE_OUTLINE)

DEFAULT_FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
# Phông hay có sẵn trên Windows và đủ dấu tiếng Việt, đưa lên đầu danh sách chọn.
PREFERRED_FONTS = ("Segoe UI", "Arial", "Tahoma", "Verdana", "Times New Roman", "Calibri")
VI_SAMPLE = "Xin chào lữ khách! Ặ ẵ ễ ộ ữ ỹ"


def _vietnamese_letters() -> str:
    """Đủ 146 chữ cái tiếng Việt có dấu (dựng sẵn, NFC), hoa và thường."""
    bases = "aăâeêioôơuưy"
    tones = ("", "\u0300", "\u0301", "\u0309", "\u0303", "\u0323")
    lower = [unicodedata.normalize("NFC", b + t) for b in bases for t in tones] + ["đ"]
    return "".join(lower) + "".join(c.upper() for c in lower)


VI_LETTERS = _vietnamese_letters()


def covers_vietnamese(family: str) -> bool:
    """Phông tự có đủ mọi chữ tiếng Việt dựng sẵn, không phải mượn phông khác.

    Qt xếp phông vào nhóm "Vietnamese" theo bảng mã khai báo trong phông (cp1258), mà cp1258
    dùng dấu ghép rời: phông có thể khai báo tiếng Việt nhưng thiếu "ặ", "ỗ" dựng sẵn. Khi đó
    Qt mượn phông khác cho riêng các chữ đó, một từ lẫn hai kiểu chữ (lỗi phông hay gặp).
    """
    raw = QRawFont.fromFont(QFont(family))
    if not raw.isValid():
        return False
    # Truyền mã số: bản PySide nhận str sẽ đổi sang QChar sai với chữ ngoài Latin-1.
    return all(raw.supportsCharacter(ord(ch)) for ch in VI_LETTERS)


@functools.cache
def vietnamese_fonts() -> list[str]:
    """Phông có đủ chữ tiếng Việt trên máy, phông quen thuộc đứng trước. Cần QApplication.

    Kết quả được nhớ lại (dò hết phông mất vài trăm ms); cài phông mới thì mở lại app.
    """
    vi = QFontDatabase.WritingSystem.Vietnamese
    found = [
        f
        for f in QFontDatabase.families(vi)
        if not QFontDatabase.isPrivateFamily(f) and not f.startswith("@") and covers_vietnamese(f)
    ]
    first = [f for f in PREFERRED_FONTS if f in found]
    return first + sorted(f for f in found if f not in first)


def make_font(family: str, px: int, bold: bool = False) -> QFont:
    font = QFont(family or DEFAULT_FONT)
    font.setPixelSize(max(1, int(px)))
    font.setBold(bold)
    # Chữ nhỏ trên nền game: bật khử răng cưa, không ép hinting làm méo dấu.
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    return font


def outline_color_for(fg: QColor) -> QColor:
    """Viền đen cho chữ sáng, viền trắng cho chữ tối."""
    light = 0.299 * fg.red() + 0.587 * fg.green() + 0.114 * fg.blue()
    return QColor(0, 0, 0, 230) if light >= 128 else QColor(255, 255, 255, 230)


def draw_text(
    painter: QPainter,
    rect: QRectF,
    flags: int,
    text: str,
    color: QColor,
    outline: QColor | None = None,
    outline_px: float = 0.0,
) -> None:
    """Vẽ chữ (tự xuống dòng theo flags), có viền nếu outline_px > 0."""
    if outline is not None and outline_px > 0:
        painter.setPen(outline)
        d = outline_px
        for dx, dy in ((-d, 0), (d, 0), (0, -d), (0, d), (-d, -d), (d, -d), (-d, d), (d, d)):
            painter.drawText(rect.translated(QPointF(dx, dy)), flags, text)
    painter.setPen(color)
    painter.drawText(rect, flags, text)
