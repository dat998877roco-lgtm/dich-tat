"""Phông và cách vẽ chữ dùng chung cho lớp phủ bản dịch và phụ đề.

- Chỉ đề xuất phông có bộ chữ tiếng Việt (đủ dấu ă, ơ, ư, ễ, ặ...), để chữ không bị ô vuông
  hoặc mất dấu.
- Kiểu "outline": chữ có viền tương phản, không nền. Đọc được trên mọi cảnh video/game mà
  không che hình; viền vẽ bằng cách in chữ lệch quanh 8 hướng (giữ được xuống dòng tự động).
"""

from __future__ import annotations

import functools
import logging
import math
import sys
import unicodedata

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QImage,
    QPainter,
    QRawFont,
    QTransform,
)

STYLE_BOX = "box"  # nền tối mờ phía sau chữ
STYLE_OUTLINE = "outline"  # chữ viền, không nền
TEXT_STYLES = (STYLE_BOX, STYLE_OUTLINE)

log = logging.getLogger(__name__)

DEFAULT_FONT = "Segoe UI" if sys.platform == "win32" else "DejaVu Sans"
# Phông hay có sẵn trên Windows và đủ dấu tiếng Việt, đưa lên đầu danh sách chọn.
PREFERRED_FONTS = ("Segoe UI", "Arial", "Tahoma", "Verdana", "Times New Roman", "Calibri")
# Phông có chân cho bản dịch khi chữ game có chân. Times New Roman đứng đầu: đã soi trên laptop,
# chữ hai dấu (Ỗ, Ẫ) rõ từ 14 px. Hai phông cuối cho máy Linux chạy kiểm thử.
SERIF_FONTS = ("Times New Roman", "Cambria", "Georgia", "DejaVu Serif", "Liberation Serif")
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


def usable_font(family: str) -> str:
    """Phông dùng để vẽ: phông đã chọn nếu đủ chữ tiếng Việt, không thì phông mặc định.

    settings.json có thể còn phông chọn từ trước khi danh sách được lọc (hoặc phông đã gỡ).
    """
    if family and covers_vietnamese(family):
        return family
    if family and family != DEFAULT_FONT:
        log.warning("Phông %r thiếu chữ tiếng Việt, dùng %s", family, DEFAULT_FONT)
    return DEFAULT_FONT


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


@functools.cache
def serif_font() -> str | None:
    """Phông có chân đủ chữ tiếng Việt có sẵn trên máy; None: không có. Cần QApplication."""
    installed = set(QFontDatabase.families())
    return next((f for f in SERIF_FONTS if f in installed and covers_vietnamese(f)), None)


def tune_font(font: QFont) -> QFont:
    """Cách vẽ chữ dùng chung cho lớp phủ và phụ đề.

    Khử răng cưa xám, không ClearType: viền xanh/cam của ClearType lộ rõ khi đè lên nền game
    nhiều màu (soi ảnh --render-test trên Windows, 24/12). Không ép hinting: thử trên máy thì
    hinting đầy đủ làm dấu chồng (Ỗ, Ẫ) rõ hơn ở phông này nhưng dính hơn ở phông khác.
    """
    font.setStyleStrategy(
        QFont.StyleStrategy.PreferAntialias | QFont.StyleStrategy.NoSubpixelAntialias
    )
    return font


def make_font(family: str, px: int, bold: bool = False) -> QFont:
    font = QFont(family or DEFAULT_FONT)
    font.setPixelSize(max(1, int(px)))
    font.setBold(bold)
    return tune_font(font)


def keep_last_words(text: str, short: int = 10) -> str:
    """Không để từ cuối đứng một mình ở dòng cuối: nối khoảng trắng cuối bằng dấu cách không ngắt.

    Chỉ khi từ cuối ngắn (ví dụ "à?”"), để dòng cuối không còn một mẩu lẻ loi.
    """
    t = text.rstrip()
    i = t.rfind(" ")
    if i <= 0 or len(t) - i - 1 > short or "\n" in t[i:] or " " not in t[:i]:
        return text
    return t[:i] + "\u00a0" + t[i + 1 :]


def outline_color_for(fg: QColor) -> QColor:
    """Viền đen cho chữ sáng, viền trắng cho chữ tối."""
    light = 0.299 * fg.red() + 0.587 * fg.green() + 0.114 * fg.blue()
    return QColor(0, 0, 0, 230) if light >= 128 else QColor(255, 255, 255, 230)


def _draw_direct(
    painter: QPainter,
    rect: QRectF,
    flags: int,
    text: str,
    color: QColor,
    outline: QColor | None,
    outline_px: float,
) -> None:
    if outline is not None and outline_px > 0:
        painter.setPen(outline)
        d = outline_px
        for dx, dy in ((-d, 0), (d, 0), (0, -d), (0, d), (-d, -d), (d, -d), (-d, d), (d, d)):
            painter.drawText(rect.translated(QPointF(dx, dy)), flags, text)
    painter.setPen(color)
    painter.drawText(rect, flags, text)


# Lớp ảnh lớn hơn mức này (chữ tràn rất dài) thì vẽ thẳng, không tốn bộ nhớ.
_MAX_LAYER_PX = 16_000_000


def draw_text(
    painter: QPainter,
    rect: QRectF,
    flags: int,
    text: str,
    color: QColor,
    outline: QColor | None = None,
    outline_px: float = 0.0,
) -> None:
    """Vẽ chữ (tự xuống dòng theo flags), có viền nếu outline_px > 0.

    Chữ được vẽ vào một lớp ảnh ARGB32 trong suốt rồi mới ghép lên. Lý do: trên Windows, engine
    phông DirectWrite bỏ qua NoSubpixelAntialias khi vẽ lên điểm ảnh đục (khung nền che chữ gốc,
    nền phụ đề) và vẫn ra ClearType, để lại viền xanh/cam quanh nét chữ; vẽ lên nền trong suốt
    thì nó dùng khử răng cưa xám (đo trên laptop 24/12: lệch màu 165/255 xuống 0).
    """
    if not text:
        return
    font = painter.font()
    margin = math.ceil(QFontMetricsF(font).height() * 0.5 + outline_px + 2)
    turn = painter.transform()
    area = rect
    if turn.isRotating():  # chữ nghiêng: lớp ảnh là khung ngang ôm trọn chữ đã xoay
        area = turn.mapRect(rect)
    elif not turn.isIdentity():
        _draw_direct(painter, rect, flags, text, color, outline, outline_px)
        return
    dev = painter.device()
    dpr = dev.devicePixelRatioF() if dev is not None else 1.0
    # Gốc lớp ảnh trùng một điểm ảnh thật của màn hình, để ghép lên không bị lệch nửa điểm.
    dev_x = math.floor((area.x() - margin) * dpr)
    dev_y = math.floor((area.y() - margin) * dpr)
    ox, oy = dev_x / dpr, dev_y / dpr
    w = math.ceil((area.right() + margin - ox) * dpr)
    h = math.ceil((area.bottom() + margin - oy) * dpr)
    if w <= 0 or h <= 0 or w * h > _MAX_LAYER_PX:
        _draw_direct(painter, rect, flags, text, color, outline, outline_px)
        return
    layer = QImage(w, h, QImage.Format.Format_ARGB32)
    layer.setDevicePixelRatio(dpr)
    layer.fill(Qt.GlobalColor.transparent)
    lp = QPainter(layer)
    lp.setRenderHints(painter.renderHints())
    lp.setFont(font)
    local = QRectF(rect.x() - ox, rect.y() - oy, rect.width(), rect.height())
    if turn.isRotating():
        local = rect
        lp.setTransform(turn * QTransform.fromTranslate(-ox, -oy))
    _draw_direct(lp, local, flags, text, color, outline, outline_px)
    lp.end()
    if turn.isRotating():
        painter.save()
        painter.resetTransform()
        painter.drawImage(QPointF(ox, oy), layer)
        painter.restore()
        return
    painter.drawImage(QPointF(ox, oy), layer)
