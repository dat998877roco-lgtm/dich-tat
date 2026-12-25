"""Nhật ký hội thoại trong game: cột tên bên trái, cột lời bên phải.

Lời của các nhân vật nằm sát nhau, thẳng lề, thường cùng màu: gom theo khoảng cách thì lời của
nhiều người thành một đoạn, tên cũng dính thành một chuỗi. Dòng nào có tên nằm cùng hàng bên trái
thì mở đầu một lời mới; dòng không có tên là phần ngắt xuống của lời ngay trên.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from dichtat.core.models import OcrLine
from dichtat.core.page_layout import text_units

_ALIGN = 0.6  # lề lệch nhau tối đa chừng này lần chiều cao dòng thì là cùng một cột
_MIN_GAP = 0.7  # tên cách lời ít nhất, nhiều nhất chừng này lần chiều cao dòng
_MAX_GAP = 14.0
_TIGHT_GAP = 0.15  # tên dài gần chạm cột lời: chỉ nhận khi bảng đã có hai hàng rõ
_NAME_UNITS = 10.0  # tên dài tối đa chừng này chữ Hán, hai mươi chữ cái
# Lời dài nhất phải dài gấp chừng này lần tên dài nhất, ngắn hơn là bảng "tên   giá trị".
_SPEECH = 2.5
# Phải có ít nhất một lời kết bằng dấu câu hay dài chừng này: "Window   Borderless view" thì không.
_END = re.compile(r"[.!?…。！？]['\"”’」』)）]*\s*$")
_LONG_UNITS = 14.0
_UNKNOWN = re.compile(r"[?？]{2,}")  # nhân vật chưa lộ tên


def same_row(a: OcrLine, b: OcrLine) -> bool:
    low = min(a.rect.h, b.rect.h)
    return min(a.rect.bottom, b.rect.bottom) - max(a.rect.y, b.rect.y) >= 0.5 * low


def speech_rows(lines: Sequence[OcrLine]) -> list[tuple[OcrLine, OcrLine]]:
    """Các cặp (tên, mẩu đầu của lời) khi `lines` có một bảng tên và lời từ hai hàng trở lên."""
    pairs: list[tuple[OcrLine, OcrLine]] = []
    for name in lines:
        text = name.text.strip()
        named = any(ch.isalpha() for ch in text) or _UNKNOWN.fullmatch(text)
        if not named or text_units(text) > _NAME_UNITS:
            continue
        right = [ln for ln in lines if ln.rect.x >= name.rect.right and same_row(name, ln)]
        if not right:
            continue
        speech = min(right, key=lambda ln: ln.rect.x)
        h = min(name.rect.h, speech.rect.h)
        if _TIGHT_GAP * h <= speech.rect.x - name.rect.right <= _MAX_GAP * h:
            pairs.append((name, speech))
    out: list[tuple[OcrLine, OcrLine]] = []
    while pairs:
        first = pairs.pop(0)
        table = [first, *(p for p in pairs if _same_table(first, p))]
        pairs = [p for p in pairs if p not in table]
        widest = max(name.rect.w for name, _ in table)
        clear = sum(
            speech.rect.x - name.rect.right >= _MIN_GAP * speech.rect.h for name, speech in table
        )
        spoken = any(_END.search(ln.text) or text_units(ln.text) >= _LONG_UNITS for _, ln in table)
        if spoken and clear >= 2 and max(ln.rect.w for _, ln in table) >= _SPEECH * widest:
            out += table
    return out


def _same_table(a: tuple[OcrLine, OcrLine], b: tuple[OcrLine, OcrLine]) -> bool:
    slack = _ALIGN * min(a[1].rect.h, b[1].rect.h)
    names = min(abs(a[0].rect.x - b[0].rect.x), abs(a[0].rect.right - b[0].rect.right))
    return names <= slack and abs(a[1].rect.x - b[1].rect.x) <= slack
