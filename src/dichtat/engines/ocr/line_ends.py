"""Nới khung một dòng chữ cho kín dấu …… hoặc ―― ở đầu và cuối dòng.

Bước tìm chữ của RapidOCR hay dừng ngay trước các dấu này (chấm quá nhỏ, vạch quá mảnh). Dấu nằm
ngoài khung thì không được che: bản dịch hiện ra mà mấy chấm gốc vẫn còn bên cạnh. Ở đây đi từ mép
khung ra ngoài, tìm đúng hai hình đó: ít nhất ba chấm bằng nhau, cách đều, thẳng hàng; hoặc một vạch
ngang mảnh nằm giữa dòng và có điểm dừng. Hình khác (biểu tượng, viền nút, tranh nền) thì bỏ qua.

Lỗi này và ý "đi từ mép khung, chỉ nhận hình giống dấu câu" học từ Hon-Lu/OverTranslate (MIT, C#,
Services/Ocr/HorizontalLineEnds). Mã và cách nhận hình viết riêng.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import cv2
import numpy as np

# Mọi số dưới đây tính theo chiều cao khung dòng chữ (h).
_REACH = 3.4  # nhìn ra ngoài mép khung chừng này
_BACK = 2.6  # và nhìn lại vào trong, vì vài chấm đầu có thể đã nằm trong khung
_STROKE = 0.32  # nét dày nhất
_DOT = 0.3  # chấm lớn nhất
_DOT_STEP = 0.62  # hai chấm cách nhau (tâm tới tâm) nhiều nhất
_LEVEL = 0.03  # các chấm lệch hàng nhiều nhất, cộng 1 px
_DASH_LONG = 0.75
_DASH_THICK = 0.2
_DASH_PART = 0.3
_DASH_GAP = 0.2
_ROOM = 0.18  # chừa thêm sau dấu, cho kín cả viền và bóng của nó
_START = 0.75  # dấu bắt đầu cách mép khung nhiều nhất
_MIN_HEIGHT = 11  # chữ nhỏ hơn thì chấm lẫn với nhiễu
_FAINT = 0.35  # dấu phải rõ ít nhất chừng này phần nét chữ của dòng
_MIN_STEP = 18


class _Piece(NamedTuple):
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def _dots_end(pieces: list[_Piece], edge: int, h: float, ink: np.ndarray) -> int | None:
    """Mép phải của dãy chấm chạm hoặc nằm ngay sau `edge`, None khi không có dãy nào."""
    best: int | None = None
    for i, first in enumerate(pieces):
        run = [first]
        for p in pieces[i + 1 :]:
            step = p.cx - run[-1].cx
            if step > _DOT_STEP * h:
                break
            if abs(p.cy - first.cy) > _LEVEL * h + 1 or step < 2:
                continue
            if len(run) >= 2 and abs(step - (run[1].cx - run[0].cx)) > 0.12 * h + 1:
                # Giữa hai dấu … liền nhau khoảng cách có thể khác khoảng trong một dấu, nhưng
                # không quá gấp rưỡi.
                if not 0.6 <= step / max(1.0, run[1].cx - run[0].cx) <= 1.6:
                    break
            size = (first.x1 - first.x0) * (first.y1 - first.y0)
            if not 0.4 <= (p.x1 - p.x0) * (p.y1 - p.y0) / size <= 2.5:
                break
            run.append(p)
        if len(run) < 3 or run[0].x0 > edge + _START * h or run[-1].x1 <= edge:
            continue
        # Chấm dẫn từ tên sang số trong bảng ("攻撃力........120") kéo dài mãi: không phải dấu câu.
        if run[-1].x1 + run[-1].cx - run[-2].cx >= ink.shape[1]:
            continue
        # Giữa các chấm của dấu là khoảng trống; chấm nhặt từ tranh nền thì chung quanh lắm nét.
        inside = ink[:, run[0].x0 : run[-1].x1]
        own = sum(np.count_nonzero(ink[p.y0 : p.y1, p.x0 : p.x1]) for p in run)
        if np.count_nonzero(inside) > 1.15 * own:
            continue
        best = max(best or 0, run[-1].x1)
    return best


def _dash_end(pieces: list[_Piece], edge: int, h: float, ink: np.ndarray) -> int | None:
    best: int | None = None
    for i, first in enumerate(pieces):
        last, thick = first, first.y1 - first.y0
        for p in pieces[i + 1 :]:  # —— có phông vẽ thành hai vạch rời
            if p.x0 - last.x1 > _DASH_GAP * h or abs(p.cy - first.cy) > 1:
                break
            last = p
        x0, x1 = first.x0, last.x1
        if (
            x1 - x0 < _DASH_LONG * h
            or x1 >= ink.shape[1] - 1
            or x1 <= edge
            or x0 > edge + _START * h
        ):
            continue
        # Vạch của dấu nằm một mình trong cột của nó; gạch ngang chữ hay viền nút thì không.
        if np.count_nonzero(ink[:, x0:x1].sum(axis=0) > thick + 1) > 0.15 * (x1 - x0):
            continue
        best = max(best or 0, x1)
    return best


def _reach(strip: np.ndarray, edge: int, h: float) -> int | None:
    """`strip` là dải ảnh cao bằng khung, phần trái cột `edge` nằm trong khung. Trả về cột mà dấu
    …… hay ―― kết thúc, None khi không thấy."""
    near = strip[:, edge : edge + max(2, round(_START * h))]
    if int(near.max()) - int(near.min()) <= _MIN_STEP:  # ngay ngoài mép là nền trơn
        return None
    size = 2 * max(1, round(_STROKE * h / 2)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    best: int | None = None
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        response = cv2.morphologyEx(strip, op, kernel).max(axis=2)
        inside = response[:, :edge]
        strokes = inside[inside > _MIN_STEP]
        if strokes.size < 0.04 * inside.size:
            continue
        ink = response > max(_MIN_STEP, _FAINT * float(np.percentile(strokes, 80)))
        _, _, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        _, y, wide, tall = stats[1:, :4].T
        middle = np.abs(y + tall / 2 - h / 2) <= 0.2 * h
        dot = np.maximum(wide, tall) <= _DOT * h
        flat = (tall <= max(2, _DASH_THICK * h)) & (wide >= max(4, _DASH_PART * h)) & middle

        def pieces(chosen: np.ndarray, boxes: np.ndarray = stats[1:]) -> list[_Piece]:
            found = [
                _Piece(int(a), int(b), int(a + c), int(b + d)) for a, b, c, d, _ in boxes[chosen]
            ]
            return sorted(found, key=lambda p: p.cx)

        for end in (
            _dots_end(pieces(dot), edge, h, ink) if np.count_nonzero(dot) >= 3 else None,
            _dash_end(pieces(flat), edge, h, ink) if flat.any() else None,
        ):
            if end is not None:
                best = max(best or 0, end)
    return best


def cover_ends(img: np.ndarray, boxes: Any) -> np.ndarray:
    """Các khung (n, 4, 2) với hai đầu nới ra cho kín …… và ――. Khung đứng, nghiêng, quá nhỏ và
    khung không có dấu đó giữ nguyên; không bao giờ nới chạm khung khác trên cùng dòng."""
    out = np.array(boxes, dtype=np.float32)
    if out.ndim != 3 or out.shape[1:] != (4, 2) or img.ndim != 3:
        return out
    height, width = img.shape[:2]
    bounds = [(*b.min(axis=0), *b.max(axis=0)) for b in out]
    for i, (x0, y0, x1, y1) in enumerate(bounds):
        h = float(y1 - y0)
        if h < _MIN_HEIGHT or x1 - x0 < h or abs(out[i, 0, 1] - out[i, 1, 1]) > 0.15 * h:
            continue
        left, right = 0.0, float(width)
        for j, (a0, b0, a1, b1) in enumerate(bounds):
            if j == i or min(b1, y1) - max(b0, y0) <= 0.2 * min(h, b1 - b0):
                continue
            if a0 >= x1 - 0.5 * h:
                right = min(right, a0)
            if a1 <= x0 + 0.5 * h:
                left = max(left, a1)
        top, bottom = max(0, round(y0)), min(height, round(y1))
        if bottom - top < 0.8 * h:
            continue
        back = min(_BACK * h, x1 - x0)
        for side in (1, -1):
            if side > 0:
                a, b = round(x1 - back), min(round(right), round(x1 + _REACH * h))
                strip, edge = img[top:bottom, max(0, a) : b], round(x1) - max(0, a)
            else:
                a, b = max(round(left), round(x0 - _REACH * h)), round(x0 + back)
                strip, edge = img[top:bottom, max(0, a) : b][:, ::-1], b - round(x0)
            if strip.shape[1] - edge < 0.25 * h or edge < 2:
                continue
            end = _reach(np.ascontiguousarray(strip[:, :, :3]), edge, h)
            if end is None:
                continue
            grow = min(float(end - edge) + _ROOM * h, strip.shape[1] - edge)
            if side > 0:
                out[i, (1, 2), 0] += grow
            else:
                out[i, (0, 3), 0] -= grow
    return out
