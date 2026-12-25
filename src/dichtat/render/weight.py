"""Chữ gốc đậm hay thường, để bản dịch vẽ cùng độ đậm.

Bề dày nét chia cỡ chữ không đủ để kết luận: nó đổi theo từng chữ, từng cỡ (chữ Hán nhiều nét, chữ
nhỏ bị khử răng cưa). Nên dựng chính chữ gốc đó bằng một phông mẫu, bản thường và bản đậm, đo cùng
một cách rồi xem chữ trên màn hình gần bản nào hơn. Công thức bề dày nét (hai lần diện tích chia
chu vi) giống star-hengxing/localization-kit (MIT); mã viết lại, đo trên độ phủ thay vì mặt nạ.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QFont, QFontMetricsF, QGuiApplication, QImage, QPainter

from dichtat.core.models import Rect
from dichtat.render.style import SourceInk, source_ink

# Phông mẫu theo thứ tự ưu tiên: Latin, Hàn, Nhật, Trung. Máy thiếu phông nào thì Qt tự thay.
SAMPLE_FAMILIES = ["Arial", "Malgun Gothic", "Yu Gothic UI", "Microsoft YaHei UI"]
BOLD_SCORE = 0.4  # 0: như chữ thường, 1: như chữ đậm
_MAX_SAMPLE = 16  # chữ dài: đủ từng này ký tự để so
_MAX_PX = 32  # chữ to hơn thì bề dày nét chia cỡ chữ không đổi nữa
_PAD = 4


@lru_cache(maxsize=128)
def _sample_font(px: int, bold: bool) -> tuple[QFont, QFontMetricsF]:
    font = QFont()
    font.setFamilies(SAMPLE_FAMILIES)
    font.setPixelSize(px)
    font.setBold(bold)
    return font, QFontMetricsF(font)


@lru_cache(maxsize=512)
def _sample_stroke(text: str, px: int, bold: bool) -> float | None:
    font, fm = _sample_font(px, bold)
    ink = fm.tightBoundingRect(text)
    w, h = int(ink.width()) + 2 * _PAD + 2, int(ink.height()) + 2 * _PAD + 2
    image = QImage(w, h, QImage.Format.Format_RGB32)
    image.fill(Qt.GlobalColor.black)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.setFont(font)
    painter.setPen(Qt.GlobalColor.white)
    painter.drawText(QPointF(_PAD - ink.x(), _PAD - ink.y()), text)
    painter.end()
    frame = np.frombuffer(image.constBits(), np.uint8).reshape(h, image.bytesPerLine() // 4, 4)
    found = source_ink(frame, Rect(0, 0, w, h), text)
    return found.stroke if found else None


def bold_score(text: str, ink: SourceInk | None) -> float | None:
    """0 khi nét dày như chữ thường, 1 khi như chữ đậm; None khi không so được."""
    if ink is None or ink.stroke <= 0:
        return None
    if not isinstance(QGuiApplication.instance(), QGuiApplication):
        return None  # chạy không giao diện (công cụ đo): Qt không dựng được chữ
    text = text.strip()[:_MAX_SAMPLE]
    px = min(_MAX_PX, max(8, round(ink.px)))
    normal, heavy = _sample_stroke(text, px, False), _sample_stroke(text, px, True)
    if normal is None or heavy is None or heavy < 1.1 * normal:
        return None  # phông mẫu không có bản đậm thật
    return (ink.stroke - normal) / (heavy - normal)
