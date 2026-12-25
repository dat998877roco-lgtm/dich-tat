"""Chữ nghiêng: bảng hiệu, tựa cách điệu, menu xiên trong game, chữ xiên trong truyện.

Khung ôm của dòng nghiêng to hơn dòng chữ nhiều (dòng dài 400 điểm nghiêng 20 độ có khung cao hơn
160 điểm) và đè lên khung dòng kế, nên gom dòng theo khung ôm thì câu bị cắt vụn, bản dịch thì vẽ
nằm ngang giữa một mảng nền lớn. Ở đây giữ góc và cỡ thật của dòng; gom dòng và lấy nền làm trên
toạ độ đã xoay cho thẳng. Ý gom chữ theo góc lấy từ devdipe/ScreenTranslator-AR (MIT).

Góc tính theo độ, dương là cuối dòng thấp hơn đầu dòng (cùng chiều QPainter.rotate).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import reduce
from typing import Any

import numpy as np

from dichtat.core.models import OcrLine, Rect, TextBlock, Tilt

MIN_ANGLE = 4.0  # nghiêng ít hơn thế thì vẽ ngang không ai nhận ra, mà góc đo được cũng lẫn nhiễu
SEEN_ANGLE = 2.0  # từ mức này thì ghi lại góc của dòng; nhóm dòng nghiêng dưới MIN_ANGLE vẽ ngang
MAX_ANGLE = 50.0  # xiên hơn nữa: chữ dọc, hoặc khung bốn điểm không còn rõ đầu dòng ở đâu
MIN_RISE = 0.3  # đầu và cuối dòng phải lệch nhau ít nhất bấy nhiêu lần chiều cao chữ
SHORT = 2.5  # dòng ngắn hơn bấy nhiêu lần chiều cao: góc đo không chắc, theo góc dòng cạnh nó
SAME_ANGLE = 3.0  # các dòng của một câu nghiêng lệch góc nhau tối đa chừng này


def box_tilt(box: Any) -> Tilt | None:
    """Độ nghiêng của khung bốn điểm (trên trái, trên phải, dưới phải, dưới trái); None: ngang."""
    p = np.asarray(box, dtype=np.float64).reshape(-1, 2)
    if len(p) != 4:
        return None
    along = (p[1] - p[0]) + (p[2] - p[3])
    w = (np.hypot(*(p[1] - p[0])) + np.hypot(*(p[2] - p[3]))) / 2
    h = (np.hypot(*(p[3] - p[0])) + np.hypot(*(p[2] - p[1]))) / 2
    if w < 1.2 * h or h < 1:
        return None
    angle = math.degrees(math.atan2(along[1], along[0]))
    if not SEEN_ANGLE <= abs(angle) <= MAX_ANGLE:
        return None
    if w * abs(math.sin(math.radians(angle))) < MIN_RISE * h:
        return None
    return Tilt(round(angle, 1), float(w), float(h))


def scale_tilt(tilt: Tilt | None, k: float) -> Tilt | None:
    return None if tilt is None else Tilt(tilt.angle, tilt.w * k, tilt.h * k)


def _turn(x: float, y: float, degrees: float) -> tuple[float, float]:
    t = math.radians(degrees)
    return x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t)


def _center(r: Rect) -> tuple[float, float]:
    return r.x + r.w / 2, r.y + r.h / 2


def around(cx: float, cy: float, w: float, h: float) -> Rect:
    """Khung ngang cỡ w x h có tâm (cx, cy)."""
    return Rect(round(cx - w / 2), round(cy - h / 2), max(1, round(w)), max(1, round(h)))


def straight_rect(rect: Rect, tilt: Tilt | None) -> Rect:
    """Khung ngang đúng cỡ dòng chữ, cùng tâm với khung ôm `rect`."""
    return rect if tilt is None else around(*_center(rect), tilt.w, tilt.h)


def _hull(cx: float, cy: float, tilt: Tilt) -> Rect:
    """Khung ôm của khung nghiêng có tâm (cx, cy)."""
    c, s = abs(math.cos(math.radians(tilt.angle))), abs(math.sin(math.radians(tilt.angle)))
    return around(cx, cy, tilt.w * c + tilt.h * s, tilt.w * s + tilt.h * c)


def corners(rect: Rect, tilt: Tilt | None) -> np.ndarray:
    """Bốn góc thật của khung chữ (float32, theo chiều kim đồng hồ)."""
    if tilt is None:
        pts = [(rect.x, rect.y), (rect.right, rect.y), (rect.right, rect.bottom)]
        return np.array([*pts, (rect.x, rect.bottom)], dtype=np.float32)
    cx, cy = _center(rect)
    half = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    turned = [_turn(a * tilt.w / 2, b * tilt.h / 2, tilt.angle) for a, b in half]
    return np.array([(cx + x, cy + y) for x, y in turned], dtype=np.float32)


def shared(a: Rect, at: Tilt | None, b: Rect, bt: Tilt | None) -> float:
    """Phần chồng nhau của hai khung chữ, tính theo khung nhỏ hơn (0 tới 1)."""
    import cv2

    pa, pb = corners(a, at), corners(b, bt)
    small = min(cv2.contourArea(pa), cv2.contourArea(pb))
    if small <= 0 or a.intersection(b) is None:
        return 0.0
    area, _ = cv2.intersectConvexConvex(pa, pb)
    return float(area) / small


def straighten(
    frame: np.ndarray, rect: Rect, tilt: Tilt, margin: int
) -> tuple[np.ndarray, Rect] | None:
    """Mảnh ảnh quanh khung nghiêng đã xoay cho chữ nằm ngang, và khung chữ trong mảnh đó."""
    import cv2

    if frame.size == 0:
        return None
    cx, cy = _center(rect)
    w, h = max(1, round(tilt.w)), max(1, round(tilt.h))
    out_w, out_h = w + 2 * margin, h + 2 * margin
    m = cv2.getRotationMatrix2D((cx, cy), tilt.angle, 1.0)
    m[0, 2] += out_w / 2 - cx
    m[1, 2] += out_h / 2 - cy
    image = cv2.warpAffine(
        np.ascontiguousarray(frame[:, :, :3]),
        m,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return image, Rect(margin, margin, w, h)


def _mean_angle(lines: Sequence[OcrLine]) -> float:
    """Góc chung của các dòng nghiêng, dòng dài đo chắc hơn nên nặng hơn."""
    tilts = [ln.tilt for ln in lines if ln.tilt]
    tilts = [t for t in tilts if t.w >= SHORT * t.h] or tilts
    return sum(t.angle * t.w for t in tilts) / sum(t.w for t in tilts)


def _clusters(lines: Sequence[OcrLine]) -> tuple[list[list[OcrLine]], list[OcrLine]]:
    """Chia dòng thành các nhóm cùng góc nghiêng, và phần còn lại (chữ ngang)."""
    tilted = [ln for ln in lines if ln.tilt is not None]
    long = [ln for ln in tilted if ln.tilt.w >= SHORT * ln.tilt.h]
    groups: list[list[OcrLine]] = []
    for ln in sorted(long, key=lambda ln: -ln.tilt.w):
        home = next((g for g in groups if abs(g[0].tilt.angle - ln.tilt.angle) <= SAME_ANGLE), None)
        if home is None:
            groups.append([ln])
        else:
            home.append(ln)
    groups = [g for g in groups if abs(_mean_angle(g)) >= MIN_ANGLE]
    angles = [_mean_angle(g) for g in groups]
    taken = {id(ln) for g in groups for ln in g}
    loose = []
    for ln in lines:
        if id(ln) in taken:
            continue
        slack = 2 * SAME_ANGLE  # dòng ngắn đo góc kém chắc hơn
        near = [
            (abs(a - ln.tilt.angle), i)
            for i, a in enumerate(angles)
            if ln.tilt is not None and abs(a - ln.tilt.angle) <= slack
        ]
        if near:
            groups[min(near)[1]].append(ln)
        elif ln.tilt is not None and abs(ln.tilt.angle) >= 2 * MIN_ANGLE:
            groups.append([ln])
            angles.append(ln.tilt.angle)
        else:
            loose.append(replace(ln, tilt=None) if ln.tilt else ln)
    # Từ lẻ cuối câu ("of", "する"), nhãn hai chữ: khung gần vuông không cho biết góc, theo dòng
    # sát nó. Vài nhãn ngắn liền nhau thì dòng trước kéo theo dòng sau.
    again = True
    while again:
        again = False
        for ln in [ln for ln in loose if ln.rect.w < SHORT * ln.rect.h]:
            for g, angle in zip(groups, angles, strict=True):
                if any(_touches(ln, other, angle) for other in g):
                    g.append(ln)
                    loose = [other for other in loose if other is not ln]
                    again = True
                    break
    return groups, loose


def _touches(small: OcrLine, other: OcrLine, angle: float) -> bool:
    """`small` nằm ngay dưới, trên, hay nối tiếp `other` khi nhìn theo góc `angle`."""
    (sx, sy), (ox, oy) = _center(small.rect), _center(other.rect)
    dx, dy = _turn(sx - ox, sy - oy, -angle)
    a, b = _size_in(small.rect, angle), other.tilt or _size_in(other.rect, angle)
    if not 0.6 <= a.h / b.h <= 1.6:
        return False
    beside = abs(dx) - (a.w + b.w) / 2
    return beside <= 1.5 * b.h and abs(dy) <= (0.5 if beside > 0 else 2.0) * b.h


def _size_in(hull: Rect, angle: float) -> Tilt:
    """Cỡ khung nghiêng `angle` độ nằm vừa trong khung ôm `hull` (OCR không cho biết góc)."""
    c, s = abs(math.cos(math.radians(angle))), abs(math.sin(math.radians(angle)))
    flat = c * c - s * s
    side = float(min(hull.w, hull.h))
    if flat < 0.3:
        return Tilt(angle, side, side)
    w, h = (hull.w * c - hull.h * s) / flat, (hull.h * c - hull.w * s) / flat
    return Tilt(angle, max(w, 0.5 * side), max(h, 0.5 * side))


def group_tilted(
    lines: Sequence[OcrLine],
    group: Callable[[list[OcrLine], Callable[[OcrLine], OcrLine]], list[TextBlock]],
) -> tuple[list[TextBlock], list[OcrLine]]:
    """Gom các dòng nghiêng thành khối. Trả về (khối nghiêng, các dòng ngang còn lại).

    `group(dòng, gốc)` là cách gom chữ ngang; nó nhận các dòng đã xoay cho thẳng, `gốc` đổi một
    dòng như thế về dòng OCR ban đầu (để hỏi màu chữ). `lines` trong khối trả về cũng là dòng đã
    xoay thẳng quanh tâm khối: so mép trái, tâm, mép phải trên đó mới đúng.
    """
    if not any(ln.tilt for ln in lines):
        return [], list(lines)
    groups, rest = _clusters(lines)
    out: list[TextBlock] = []
    for members in groups:
        angle = _mean_angle(members)
        flat, source = [], {}
        for ln in members:
            size = ln.tilt or _size_in(ln.rect, angle)
            turned = replace(
                ln, rect=around(*_turn(*_center(ln.rect), -angle), size.w, size.h), tilt=None
            )
            source[turned.text, turned.rect] = ln
            flat.append(turned)
        for b in group(flat, lambda ln, s=source: s.get((ln.text, ln.rect), ln)):
            box = reduce(Rect.union, (ln.rect for ln in b.lines), b.rect)
            tilt = Tilt(round(angle, 1), float(box.w), float(box.h))
            fx, fy = _center(box)
            cx, cy = _turn(fx, fy, angle)
            dx, dy = round(cx - fx), round(cy - fy)
            out.append(
                TextBlock(
                    lines=tuple(replace(ln, rect=ln.rect.offset(dx, dy)) for ln in b.lines),
                    rect=_hull(cx, cy, tilt),
                    text=b.text,
                    lang=b.lang,
                    tilt=tilt,
                )
            )
    return out, rest
