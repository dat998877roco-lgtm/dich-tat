"""Khung nền ôm khít khối chữ: theo bề rộng từng hàng, góc lồi góc lõm đều bo, mép mịn.

Khung chữ nhật quanh một đoạn nhiều hàng thừa ra cả mảng cạnh hàng ngắn. Ở đây khung là hợp của các
hàng chữ gốc (phải che) và các hàng chữ dịch (phải đỡ), nới đều vài điểm ảnh, rồi bo tròn.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import cv2
import numpy as np

Box = tuple[float, float, float, float]  # trái, trên, phải, dưới

_SNAP = 1.5  # hai hàng dài hơn kém nhau dưới chừng này lần chiều cao hàng thì cho bằng nhau
_FINE = 2  # vẽ to gấp chừng này lần rồi thu nhỏ cho mép mịn
_SOFT = 0.6  # làm mềm mép (điểm ảnh)


def even_rows(rows: Sequence[Box], height: float) -> list[Box]:
    """Các hàng liền nhau (không hở khe giữa hai hàng), mép gần thẳng thì cho thẳng hẳn để khung
    không răng cưa. `height`: chiều cao một hàng."""
    out = [list(r) for r in sorted(rows, key=lambda r: r[1] + r[3])]
    for a, b in zip(out, out[1:], strict=False):
        middle = (a[3] + b[1]) / 2
        a[3] = b[1] = middle
    for _ in out:  # lan dần: ba hàng so le từng chút một cũng thành một mép
        for a, b in zip(out, out[1:], strict=False):
            if abs(a[0] - b[0]) < _SNAP * height:
                a[0] = b[0] = min(a[0], b[0])
            if abs(a[2] - b[2]) < _SNAP * height:
                a[2] = b[2] = max(a[2], b[2])
    return [tuple(r) for r in out]


def no_bumps(rows: Sequence[Box]) -> list[Box]:
    """Hàng giữa dài hơn cả trên lẫn dưới thì lòi ra thành mấu. Lấp phía ít diện tích hơn cho bằng
    nó, nên mỗi bên khung chỉ còn một bậc."""
    tall = [r[3] - r[1] for r in rows]

    def fill(reach: list[float]) -> list[float]:
        most = max(reach)
        hits = [i for i, v in enumerate(reach) if v == most]
        above, below = range(hits[0]), range(hits[-1] + 1, len(reach))
        out = [most if hits[0] < i < hits[-1] else v for i, v in enumerate(reach)]
        if above and below:
            need = [sum((most - reach[i]) * tall[i] for i in part) for part in (above, below)]
            for i in above if need[0] <= need[1] else below:
                out[i] = most
        return out

    left, right = fill([-r[0] for r in rows]), fill([r[2] for r in rows])
    return [(-a, r[1], b, r[3]) for a, b, r in zip(left, right, rows, strict=True)]


def _grow(mask: np.ndarray, r: float) -> np.ndarray:
    return cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5) <= r


@lru_cache(maxsize=128)
def hug_mask(width: int, height: int, boxes: tuple[Box, ...], radius: float) -> np.ndarray:
    """Độ đậm (uint8, height x width) của hợp các `boxes` đã bo góc bán kính `radius`. Toạ độ và
    kích thước tính bằng điểm ảnh của ảnh trả về."""
    margin = int(np.ceil(2 * radius)) + 2
    w, h = (width + 2 * margin) * _FINE, (height + 2 * margin) * _FINE
    solid = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in boxes:
        a, b, c, d = (round((v + margin) * _FINE) for v in (x0, y0, x1, y1))
        solid[max(0, b) : max(0, d), max(0, a) : max(0, c)] = True
    r = radius * _FINE
    if r >= 1 and solid.any():
        solid = ~_grow(~_grow(solid, r), r)  # lấp góc lõm
        solid = _grow(~_grow(~solid, r), r)  # bo góc lồi
    alpha = cv2.resize(
        solid.astype(np.uint8) * 255,
        (width + 2 * margin, height + 2 * margin),
        interpolation=cv2.INTER_AREA,
    )
    alpha = cv2.GaussianBlur(alpha, (0, 0), _SOFT)
    return np.ascontiguousarray(alpha[margin : margin + height, margin : margin + width])
