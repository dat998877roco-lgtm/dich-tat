"""Dấu gạch dài —— / ―― giữa dòng chữ Trung, Nhật bị đọc sót hoặc đọc thành 一一, ーー.

Mất dấu thì hai vế câu dính liền ("同胞们让战争..."), thành 一一 thì câu dịch thừa "từng cái".
Ở đây tìm vạch bằng hình trong khung dòng: một nét liền dài hơn một chữ, mảnh, nằm giữa dòng, một
mình trong cột của nó. Thấy vạch thì đọc riêng phần trước và phần sau; hai phần khớp với dòng đã
đọc mới đặt dấu vào giữa. Chữ 一一 hay ーー thật là hai nét rời nên không bị đổi.

Cách kiểm bằng hai nửa dòng học từ Hon-Lu/OverTranslate (MIT, Services/Ocr/HorizontalInnerDashes).
Mã và cách nhận hình viết riêng.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

DASHES = {"zh": "——", "zh-tw": "——", "ja": "――"}

# Tính theo chiều cao khung dòng (khung cao hơn chữ chừng 1,1 tới 1,4 lần).
_LONG = 0.95  # một chữ 一 hay ー dài nhất khoảng 0,85
_LETTERS = 1.3  # và so với bề rộng một chữ trong dòng
_THICK = 0.3  # kể cả viền chữ
_MIDDLE = 0.2
_MIN_HEIGHT = 11
_MIN_STEP = 18
_FAINT = 0.35  # vạch lệch màu nền ít nhất chừng này phần độ tương phản của chữ
_STILL = 0.3  # hai cột cạnh nhau lệch dưới chừng này thì coi như không đổi
_MOST = 3  # một dòng có nhiều vạch hơn thế là hình vẽ, không phải dấu câu
_LIKE_MOST = 3
# Những gì mô hình hay đọc ra ở chỗ có vạch.
_LIKE = "一ー―—─━－-‐–~～_"

_DASHED = re.compile("[―—─━]{2}")

ReadCrops = Callable[[list[np.ndarray]], Sequence[str]]


def find_dashes(strip: np.ndarray) -> list[tuple[int, int]]:
    """Cột đầu và cuối của từng vạch nằm giữa ảnh một dòng, trái sang phải.

    Đi ngang theo vạch thì cột nào cũng như cột trước nó, còn đi qua chữ thì đổi liên tục. Nên tìm
    đoạn các cột gần như không đổi, dài hơn một chữ, rồi xem ở giữa đoạn đó có nét mảnh hay chỉ là
    chỗ trống."""
    h, w = strip.shape[:2]
    if h < _MIN_HEIGHT or w < 3 * h:
        return []
    img = strip.astype(np.int16)
    step = np.abs(np.diff(img, axis=1)).max(axis=2)
    contrast = float(np.percentile(step, 97))
    if contrast < _MIN_STEP:
        return []
    still = np.percentile(step, 92, axis=0) < _STILL * contrast
    edges = np.flatnonzero(np.diff(np.concatenate(([False], still, [False])).astype(np.int8)))
    found = []
    for a, b in zip(edges[::2], edges[1::2], strict=True):
        if b - a < _LONG * h or a < 0.5 * h or b > w - 0.5 * h:
            continue
        rows = np.median(img[:, a : b + 1], axis=1)
        away = np.abs(np.arange(h) + 0.5 - h / 2) > 0.3 * h
        ground = np.median(rows[away], axis=0)
        off = np.abs(rows - ground).max(axis=1) > _FAINT * contrast
        line = np.flatnonzero(off)
        if not line.size or line[-1] - line[0] + 1 > max(3, _THICK * h):
            continue
        if abs((line[0] + line[-1] + 1) / 2 - h / 2) > _MIDDLE * h:
            continue
        # Bỏ khoảng trống hai bên, không thì chữ ー cộng khoảng trống cũng dài bằng ――.
        core = img[int(np.argmax(np.abs(rows - ground).max(axis=1))), a : b + 1]
        drawn = np.flatnonzero(np.abs(core - ground).max(axis=1) > _FAINT * contrast)
        if drawn.size and drawn[-1] - drawn[0] + 1 >= _LONG * h:
            found.append((int(a + drawn[0]), int(a + drawn[-1]) + 1))
    return found if len(found) <= _MOST else []


def _misread(middle: str) -> bool:
    """Chữ đọc được ở chỗ có vạch có phải là đọc nhầm không. Một chữ 一 hay ー đứng lẻ thì mô hình
    đọc đúng: phông rộng vẽ nó dài gần bằng dấu gạch."""
    return middle not in ("一", "ー") and len(middle) <= _LIKE_MOST


def put_dash(text: str, before: str, after: str, dash: str) -> str:
    """`text` có `dash` ở chỗ giáp nhau của `before` và `after`; không chắc thì trả nguyên `text`.

    Một phần phải khớp từ đầu dòng (hay tới cuối dòng), phần kia khớp hai chữ sát dấu: chữ ở xa có
    thể đọc lệch ("。" thành "."). Giữa hai phần chỉ được trống hoặc là nét ngang đọc nhầm."""
    before, after = before.strip(), after.strip()
    if before and after:
        near, far = before.rstrip(_LIKE)[-2:], after.lstrip(_LIKE)[:2]
        for start in {len(before), len(before.rstrip(_LIKE))}:
            if near and far and text.startswith(before[:start]):
                rest = text[start:].lstrip(_LIKE)
                read = text[start : len(text) - len(rest)]
                if _misread(read) and rest.startswith(far):
                    return text[:start] + dash + rest
        for size in {len(after), len(after.lstrip(_LIKE))}:
            if near and far and text.endswith(after[len(after) - size :]):
                head = text[: len(text) - size]
                rest = head.rstrip(_LIKE)
                if _misread(head[len(rest) :]) and rest.endswith(near):
                    return rest + dash + text[len(text) - size :]
    return text


def _pitch(width: float, text: str) -> float:
    """Bề rộng trung bình một chữ vuông khi `text` nằm trong `width` điểm ảnh."""
    units = sum(0.5 if ord(c) < 0x250 or 0xFF61 <= ord(c) <= 0xFF9F else 1.0 for c in text)
    return width / max(1.0, units)


def restore_dashes(img: np.ndarray, box: np.ndarray, text: str, dash: str, read: ReadCrops) -> str:
    """Dòng `text` trong khung `box` (4, 2) với các dấu gạch dài giữa dòng đặt lại đúng chỗ."""
    if len(text) < 2 or not _level(box):
        return text
    x0, y0, x1, y1 = _bounds(box)
    strip = np.ascontiguousarray(img[y0:y1, x0:x1, :3])
    if strip.size == 0:
        return text
    found = find_dashes(strip)
    words = "".join(c for c in text if c not in "―—─━")
    # Chữ ー, 一 cũng là vạch, nhưng không dài hơn một chữ: phông rộng thì chỉ so với chiều cao
    # khung là nhầm. Tính cả chỗ của vạch, nên bề rộng một chữ chỉ có thể ước hơi rộng.
    size = _pitch(strip.shape[1], words)
    found = [(a, b) for a, b in found if b - a >= _LETTERS * size]
    if len(_DASHED.findall(text)) >= len(found):
        return text  # không có vạch, hoặc đã đọc đủ dấu
    for a, b in reversed(found):
        halves = read([strip[:, :a], strip[:, b:]])
        if len(halves) == 2:
            text = put_dash(text, *(str(t) for t in halves), dash)
    return text


def dashes_between(
    img: np.ndarray, boxes: Sequence[np.ndarray], texts: list[str], dash: str
) -> None:
    """Dấu gạch dài nằm vắt giữa hai khung cùng hàng (bước tìm chữ cắt dòng ngay tại vạch): thêm vào
    cuối chữ của khung trái, sửa thẳng trong `texts`."""
    for i, left in enumerate(boxes):
        if not texts[i] or not _level(left):
            continue
        ax0, ay0, ax1, ay1 = _bounds(left)
        h = ay1 - ay0
        for j, right in enumerate(boxes):
            if i == j or not texts[j] or not _level(right):
                continue
            bx0, by0, bx1, by1 = _bounds(right)
            if not -0.8 * h <= bx0 - ax1 <= 2.2 * h or abs(by0 + by1 - ay0 - ay1) > 0.4 * h:
                continue
            if bx0 <= ax0 or not 0.7 <= (by1 - by0) / max(1, h) <= 1.4:
                continue
            x0, x1 = max(ax0, ax1 - 3 * h), min(bx1, bx0 + 3 * h)
            strip = np.ascontiguousarray(img[ay0:ay1, x0:x1, :3])
            size = _pitch(ax1 - ax0, texts[i])
            for a, b in find_dashes(strip):
                if b - a < _LETTERS * size or x0 + a > ax1 + 0.3 * h or x0 + b < bx0 - 0.3 * h:
                    continue
                texts[i] = texts[i].rstrip(_LIKE) + dash
                texts[j] = texts[j].lstrip(_LIKE)
                break


def _bounds(box: np.ndarray) -> tuple[int, int, int, int]:
    x0, y0 = np.floor(np.min(box, axis=0)).astype(int)
    x1, y1 = np.ceil(np.max(box, axis=0)).astype(int)
    return max(0, int(x0)), max(0, int(y0)), int(x1), int(y1)


def _level(box: np.ndarray) -> bool:
    height = float(np.max(box[:, 1]) - np.min(box[:, 1]))
    return abs(float(box[0][1]) - float(box[1][1])) <= 0.15 * height
