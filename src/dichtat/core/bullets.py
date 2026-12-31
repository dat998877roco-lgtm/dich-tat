"""Dấu chấm tròn, ô vuông đầu mục mà OCR bỏ sót ("● Add 1 card...", mô tả lá bài, bảng cập nhật).

Dòng có dấu bắt đầu sau dấu, dòng xuống hàng lại thẳng với dấu, nên khung cả đoạn trùm lên dấu mà
app không biết: chữ dịch vẽ đè lên nó, và các mục bị gộp thành một câu. Ở đây dấu được tìm trên
hình rồi ghi lại vào đầu dòng, từ đó phần chia mục (core/item_list.py) và phần dịch xử lý như dấu
đọc được.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import cv2
import numpy as np

from dichtat.core.grouping import part_of
from dichtat.core.models import OcrLine, Rect, TextBlock

_NEAR, _FAR = 0.45, 2.4  # dòng lùi vào so với dấu từ chừng này lần chiều cao dòng
_SMALL, _BIG = 0.2, 0.85  # cỡ dấu so với chiều cao dòng
_BIG_READ = 0.95  # dấu OCR đã đọc thành ký tự khác: khung dòng ôm sát nên dấu gần cao bằng nó
_SQUARE = 0.93  # hình lấp kín khung từ mức này là ô vuông
_SOLID = 0.7  # hình tròn lấp 0,785 khung của nó
_KEPT = frozenset("•●○◦■□▪")  # model làm rơi thì gắn lại
_SAME_EDGE, _SAME_LIST = 0.5, 10.0  # mục cùng danh sách: lệch lề, cách nhau tối đa (lần dòng)
SOLID_MARKS = ("●", "■", "•", "▪")
_MISREAD = tuple("'\u2018\u2019`\u00b4\"\u201c\u201d\u00b0")  # OCR đọc dấu ● thành
_MARKS = frozenset("•●○◦■□▪▶►◆◇★☆※☑・·*-–—－")


def _strip(line: Rect, others: Sequence[Rect]) -> tuple[int, int] | None:
    """Khoảng ngang bên trái `line` có thể chứa dấu: từ lề của một dòng liền kề tới đầu dòng này."""
    h = line.h
    lefts = []
    for o in others:
        gap = max(o.y - line.bottom, line.y - o.bottom)
        beside = min(o.right, line.right) - max(o.x, line.x) > 0
        if not beside or gap > 1.2 * h or not 0.6 * h <= o.h <= 1.7 * h:
            continue
        if o.y < line.bottom - 0.4 * h and line.y < o.bottom - 0.4 * h:
            continue  # cùng một hàng
        if _NEAR * h <= line.x - o.x <= _FAR * h:
            lefts.append(o.x)
    if not lefts:
        return None
    return round(max(lefts) - 0.3 * h), round(line.x - 0.05 * h)


def _mark(
    frame: np.ndarray, line: Rect, left: int, right: int, alone: bool = True
) -> tuple[Rect, str] | None:
    """Hình đặc duy nhất trong khoảng trước dòng, tròn hay vuông, nằm ngang giữa dòng.
    `alone` sai: khoảng đó có cả chữ, chỉ xét hình ngoài cùng bên trái."""
    fh, fw = frame.shape[:2]
    x0, x1, y0, y1 = max(0, left), min(fw, right), max(0, line.y), min(fh, line.bottom)
    if x1 - x0 < 5 or y1 - y0 < 8:
        return None
    part = frame[y0:y1, x0:x1, :3].astype(np.int16)
    # Nền lấy theo cả dòng: khoảng nhỏ quanh dấu thì dấu chiếm nhiều chỗ, trung vị ra màu xám ở giữa
    # (laptop 31/12, mô tả lá bài, khoảng 28 x 20).
    row = frame[y0:y1, x0 : max(x1, min(fw, line.right)), :3].reshape(-1, 3)
    away = np.abs(part - np.median(row, axis=0)).sum(axis=2)
    if away.max() < 90:
        return None
    solid = (away > 0.5 * float(away.max())).astype(np.uint8)
    count, _, stats, middles = cv2.connectedComponentsWithStats(solid, connectivity=8)
    shapes = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 6]
    if not shapes or (alone and len(shapes) != 1):
        return None  # nền rối, hay chữ của thứ khác
    shapes.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    x, y, w, h, area = (int(v) for v in stats[shapes[0]])
    big = (_BIG if alone else _BIG_READ) * line.h
    if not _SMALL * line.h <= max(w, h) <= big or abs(w - h) > max(1.5, 0.2 * max(w, h)):
        return None
    if x == 0 or x + w == x1 - x0 or area < _SOLID * w * h:
        return None
    if not 0.3 <= float(middles[shapes[0]][1]) / (y1 - y0) <= 0.75:
        return None
    return Rect(x0 + x, y0 + y, w, h), "■" if area >= _SQUARE * w * h else "●"


def mark_bullets(lines: Sequence[OcrLine], frame: np.ndarray) -> list[OcrLine]:
    """Thêm dấu đầu mục OCR bỏ sót vào chữ và khung của dòng. Toạ độ theo `frame`."""
    rects = [ln.rect for ln in lines]
    out = []
    for i, line in enumerate(lines):
        text = line.text.lstrip()
        r = line.rect
        if text[:1] in _MISREAD and text[1:2].isupper():
            # Windows OCR đọc "● Destroy all" thành "'Destroy all", khung đã gồm cả dấu (laptop
            # 31/12, mô tả lá bài). Dấu nháy thật thì mảnh và nằm cao, không qua được _mark.
            found = _mark(frame, r, round(r.x - 0.3 * r.h), round(r.x + 1.1 * r.h), alone=False)
            if found is not None:
                line = replace(line, text=f"{found[1]} {text[1:]}", rect=r.union(found[0]))
        elif text and text[0] not in _MARKS and r.w > 3 * r.h:
            where = _strip(r, rects[:i] + rects[i + 1 :])
            found = None if where is None else _mark(frame, r, *where)
            if found is not None:
                line = replace(line, text=f"{found[1]} {text}", rect=r.union(found[0]))
        out.append(line)
    return out


def split_known_items(
    blocks: Sequence[TextBlock], known: Sequence[tuple[Rect, str]]
) -> list[TextBlock]:
    """Tách mục "● ..." dính vào đoạn trên khi chỗ đó đã biết là danh sách.

    Đọc cả bảng thì hai dấu cho biết đây là danh sách; đọc lại một phần chỉ gặp một dấu nên khối bị
    gộp, vùng lúc tách lúc dính (laptop 31/12, mô tả lá bài). `known`: khung và chữ các vùng đang
    theo dõi. Có vùng mở đầu bằng dấu, thẳng lề với dòng này, thì một dấu là đủ."""
    marks = [rect for rect, text in known if text.lstrip()[:1] in SOLID_MARKS]
    if not marks:
        return list(blocks)

    def opens(line: OcrLine) -> bool:
        r = line.rect
        return line.text.lstrip()[:1] in SOLID_MARKS and any(
            abs(m.x - r.x) <= _SAME_EDGE * r.h and abs(m.y - r.y) <= _SAME_LIST * r.h for m in marks
        )

    out: list[TextBlock] = []
    for block in blocks:
        lines = block.lines
        cuts = [0, *(i for i in range(1, len(lines)) if opens(lines[i])), len(lines)]
        if len(cuts) == 2 or block.tilt is not None or block.read:
            out.append(block)
            continue
        out += [part_of(block, a, b) for a, b in zip(cuts, cuts[1:], strict=False)]
    return out


def has_mark(text: str) -> bool:
    """Chữ có dấu đầu mục vẽ thành hình đặc trên màn hình."""
    return any(sign in text for sign in SOLID_MARKS)


def keep_mark(source: str, translated: str) -> str:
    """Gắn lại dấu đầu mục mà model bỏ mất: "● Destroy all..." thành "Tiêu diệt tất cả..."."""
    text = source.lstrip()
    if not translated or not text or text[0] not in _KEPT or translated[0] in _MARKS:
        return translated
    if not any(ch.isalpha() for ch in text):
        return translated
    return f"{text[0]} {translated}"
