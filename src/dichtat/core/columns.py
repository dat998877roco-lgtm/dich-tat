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

# Giờ gửi thư, thông báo: "2h ago", "5 days ago", "3天前", "2時間前", "1일 전", "21:05", "12/24".
_WHEN = re.compile(
    r"\d+\s*(?:s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?|d|days?|w|wks?|weeks?|mo|months?|y"
    r"|years?)\s*ago|just now|yesterday|today"
    r"|\d+\s*(?:秒|分|分钟|分鐘|小时|小時|時間|天|日|周|週|週間|个月|個月|か月|ヶ月|カ月|月|年)\s*前"
    r"|刚刚|剛剛|昨天|今天|たった今|昨日|今日"
    r"|\d+\s*(?:초|분|시간|일|주|주일|개월|달|년)\s*전|방금|어제|오늘"
    r"|\d{1,2}:\d{2}|\d{1,4}[/.-]\d{1,2}(?:[/.-]\d{1,4})?",
    re.IGNORECASE,
)
_CELL_GAP = 0.6  # tên ở hai ô cạnh nhau cách nhau ít nhất chừng này lần chiều cao dòng
_EVEN = 0.35  # tâm lệch nhau tối đa chừng này lần chiều cao dòng thì là thẳng tâm, cách đều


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


def grid_cells(lines: Sequence[OcrLine]) -> set[int]:
    """Id các nhãn dưới những ô cạnh nhau: tên món đồ trong cửa hàng, túi đồ. Tên dài gần chạm tên
    ở ô bên nên bị nối thành một dòng. Nhận ra nhờ mỗi tên có một chữ khác (giá, số lượng) thẳng
    tâm ngay dưới hay trên, hoặc từ ba tên trở lên có tâm cách đều nhau."""
    out: set[int] = set()
    left = sorted(lines, key=lambda ln: ln.rect.x)
    while left:
        row = [left.pop(0)]
        for line in list(left):
            if same_row(row[-1], line) and line.rect.x >= row[-1].rect.right:
                row.append(line)
                left.remove(line)
        h = min(ln.rect.h for ln in row)
        pairs = list(zip(row, row[1:], strict=False))
        for a, b in pairs:
            if b.rect.x - a.rect.right >= _CELL_GAP * h:
                under = _partner(a, lines), _partner(b, lines)
                if None not in under and under[0] is not under[1]:
                    out |= {id(a), id(b)}
        for (a, b), (_, c) in zip(pairs, pairs[1:], strict=False):
            steps = _center(b) - _center(a), _center(c) - _center(b)
            gaps = b.rect.x - a.rect.right, c.rect.x - b.rect.right
            even = min(gaps) >= _CELL_GAP * h and abs(steps[0] - steps[1]) <= _EVEN * h
            # Bảng nhiều cột (thư: người gửi, tiêu đề, giờ) thì các hàng thẳng lề trái.
            if even and sum(_same_left(ln, lines) for ln in (a, b, c)) < 2:
                out |= {id(a), id(b), id(c)}
    return out


def dated_rows(lines: Sequence[OcrLine]) -> set[int]:
    """Id các chữ mở đầu một mục trong hộp thư, thông báo: mỗi mục có một hàng kết bằng giờ gửi.

    Mọi chữ trên hàng đó đứng riêng, dòng ngay dưới (tiêu đề thư) cũng mở đoạn mới. Giờ đứng đầu
    hàng là khung chat, xét ở chat_log."""
    dates = []
    for line in lines:
        if _WHEN.fullmatch(line.text.strip()):
            row = [ln for ln in lines if ln is not line and same_row(line, ln)]
            if row and all(ln.rect.right <= line.rect.x for ln in row):
                dates.append((line, row))
    out: set[int] = set()
    for date, row in dates:
        if not any(
            min(abs(o.rect.x - date.rect.x), abs(o.rect.right - date.rect.right))
            <= _ALIGN * date.rect.h
            for o, _ in dates
            if o is not date
        ):
            continue  # một giờ lẻ chưa phải là một danh sách
        out |= {id(ln) for ln in (date, *row)}
        for head in row:
            below = [
                ln
                for ln in lines
                if 0 <= ln.rect.y - head.rect.y - 0.7 * head.rect.h <= 2 * head.rect.h
                and not same_row(head, ln)
                and abs(ln.rect.x - head.rect.x) <= _ALIGN * head.rect.h
            ]
            if below:
                out.add(id(min(below, key=lambda ln: ln.rect.y)))
    return out


def _center(line: OcrLine) -> float:
    return line.rect.x + line.rect.w / 2


def _same_left(line: OcrLine, lines: Sequence[OcrLine]) -> bool:
    """Có chữ ở hàng khác, cách không quá ba dòng, thẳng lề trái với `line`."""
    r = line.rect
    return any(
        not same_row(line, other)
        and abs(other.rect.x - r.x) <= _EVEN * r.h
        and abs(other.rect.y - r.y) <= 4 * r.h
        for other in lines
        if other is not line
    )


def _partner(line: OcrLine, lines: Sequence[OcrLine]) -> OcrLine | None:
    """Chữ thẳng tâm với `line` ở ngay hàng dưới hay hàng trên."""
    r = line.rect
    for other in lines:
        o = other.rect
        gap = max(o.y - r.bottom, r.y - o.bottom)
        if (
            other is not line
            and abs(o.x - r.x) > _EVEN * r.h
            and -0.3 * r.h <= gap <= r.h
            and abs(_center(other) - _center(line)) <= _EVEN * r.h
        ):
            return other
    return None


def _same_table(a: tuple[OcrLine, OcrLine], b: tuple[OcrLine, OcrLine]) -> bool:
    slack = _ALIGN * min(a[1].rect.h, b[1].rect.h)
    names = min(abs(a[0].rect.x - b[0].rect.x), abs(a[0].rect.right - b[0].rect.right))
    return names <= slack and abs(a[1].rect.x - b[1].rect.x) <= slack
