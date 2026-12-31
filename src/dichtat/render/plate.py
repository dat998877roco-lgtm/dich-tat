"""Dải nền tối mà trình phát vẽ sau phụ đề (YouTube: mỗi dòng một dải đen trong mờ, góc vuông).

Khung chữ OCR ôm sát nét, dải nền thì rộng hơn mỗi bên vài điểm ảnh. Bản dịch che theo khung chữ nên
mép dải lòi ra thành hình bậc thang quanh tấm nền bo góc. Ở đây tìm mép ngoài của dải để tấm nền phủ
trọn.

Dải trong mờ làm mọi điểm sau nó tối đi cùng một tỉ lệ. Nên mép dải là đường thẳng mà dọc theo nó,
phía trong luôn tối hơn hẳn phía ngoài, dù cảnh phim phía sau có nhiều màu.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dichtat.core.models import Rect

_REACH = 0.75  # tìm mép cách khung chữ xa nhất chừng này lần chiều cao một dòng
_INSET = 0.12  # khung OCR có khi rộng hơn dải một chút: tìm cả vào trong chừng này
_DARKER = 0.55  # phía trong còn sáng nhiều nhất chừng này phần phía ngoài (YouTube: 0,25)
_STEP = 16.0  # và tối hơn ít nhất chừng này mức
_SHARE = 0.3  # phần chiều dài cạnh phải thấy bậc tối: hai dòng dài ngắn khác nhau thì chỉ một nửa
_PARTS = 8  # chia cạnh làm chừng này đoạn
_PART_SHARE = 0.92  # đoạn thấy trọn: từ chừng này phần có bậc tối
_DARK = 90.0  # dải nền tối hơn mức này
_COLOR_JUMP = 12  # màu sáng hơn chừng này thì coi là lẫn cảnh, giữ màu cũ
# Hai cạnh đối diện nới lệch nhau tối đa chừng này lần chiều cao một dòng. Trên và dưới lệch nhiều
# hơn vì khung chữ ôm sát nét, có dòng không có chữ thò xuống.
_UNEVEN_TALL = 0.45
_UNEVEN_WIDE = 0.2
_MIN_ROW = 10
_STEADY = 3  # mép đo lệch lần trước tới chừng này điểm ảnh thì giữ mép cũ


def _edge(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Mức thấy bậc tối dọc cạnh, cho từng vị trí mép. Mảng (số vị trí, chiều dài)."""
    seen = (inner < _DARKER * outer + 4) & (outer - inner > _STEP)
    whole = seen.mean(axis=1)
    if seen.shape[1] < 5 * _PARTS:
        return whole
    # Dòng dưới vừa bắt đầu chỉ có một hai từ: cả cạnh thì thấy ít, nhưng một đoạn thấy trọn.
    parts = np.array([p.mean(axis=1) for p in np.array_split(seen, _PARTS, axis=1)])
    return np.maximum(whole, np.where(parts >= _PART_SHARE, _SHARE, 0.0).max(axis=0))


def _outside(gray: np.ndarray, stop: int) -> int | None:
    """Hàng đầu tiên thuộc dải, tìm từ mép ngoài vào tới hàng `stop`."""
    rows = np.arange(2, min(stop, gray.shape[0] - 2))
    if not rows.size:
        return None
    # Mép có thể nằm giữa hai điểm ảnh (trình phát thu phóng): so cách nhau một hàng.
    outer = (gray[rows - 2] + gray[rows - 1]) / 2
    outer = np.minimum(outer, gray[rows - 2])
    share = _edge(outer, gray[np.minimum(rows + 1, gray.shape[0] - 1)])
    best = int(np.argmax(share))
    if share[best] < _SHARE:
        return None
    # Vài hàng liền nhau cùng thấy một mép: lấy hàng ngoài cùng, không để sót vạch mép.
    first = best
    while first > 0 and share[first - 1] >= 0.8 * share[best]:
        first -= 1
    return int(rows[first])


def _pad(lines: np.ndarray, start: int, inset: int) -> int | None:
    found = _outside(lines, start + inset)
    return None if found is None else start - found


def _pair(a: int | None, b: int | None, limit: int) -> tuple[int, int]:
    """Hai cạnh đối diện nới gần bằng nhau. Cạnh không thấy mép lấy theo cạnh kia; lệch nhau nhiều
    thì cạnh xa là một đường tối của cảnh phim, không phải mép dải."""
    if a is None or b is None:
        known = a if a is not None else b or 0
        return known, known
    near = min(a, b)
    return (a if a <= near + limit else near), (b if b <= near + limit else near)


@dataclass(frozen=True, slots=True)
class Plate:
    """Dải nền rộng hơn khung chữ bao nhiêu điểm ảnh ở mỗi cạnh (âm: hẹp hơn), và màu RGB."""

    left: int
    top: int
    right: int
    bottom: int
    color: tuple[int, int, int]

    def around(self, rect: Rect) -> Rect:
        return Rect(
            rect.x - self.left,
            rect.y - self.top,
            rect.w + self.left + self.right,
            rect.h + self.top + self.bottom,
        )


def keep_steady(before: Plate | None, now: Plate | None) -> Plate | None:
    """Tấm nền của cùng một khung chữ: chỉ lớn lên, không co lại. Dòng dưới vừa bắt đầu hay cảnh
    phim tối đi làm mép đo được hụt vào, có lần không thấy; co theo thì
    tấm nền rung và lộ mép dải."""
    if before is None or now is None:
        return now or before
    sides = [
        b if b > a + _STEADY else a
        for a, b in zip(
            (before.left, before.top, before.right, before.bottom),
            (now.left, now.top, now.right, now.bottom),
            strict=True,
        )
    ]
    # Màu đo được sáng vọt lên là lẫn cảnh phim: giữ màu cũ, tấm nền không nhấp nháy.
    jumped = max(now.color) > max(before.color) + _COLOR_JUMP
    return Plate(*sides, before.color if jumped else now.color)


def find_plate(frame: np.ndarray, rect: Rect, rows: int) -> Plate | None:
    """Dải nền của phụ đề `rect` trong khung hình BGR(A); None khi không thấy dải.

    `rows`: số dòng chữ. Cạnh nằm trên cảnh tối thì không thấy mép, mà cũng không lộ: lấy theo cạnh
    đối diện."""
    row_h = rect.h / max(1, rows)
    if row_h < _MIN_ROW:
        return None
    reach, inset = round(_REACH * row_h) + 3, max(1, round(_INSET * row_h))
    h, w = frame.shape[:2]
    ax, ay = max(0, rect.x - reach), max(0, rect.y - reach)
    bx, by = min(w, rect.right + reach), min(h, rect.bottom + reach)
    if bx - ax < 8 or by - ay < 8:
        return None
    img = frame[ay:by, ax:bx, :3].astype(np.float32)
    gray = img.max(axis=2)
    l, t, r, b = rect.x - ax, rect.y - ay, rect.right - ax, rect.bottom - ay  # noqa: E741
    across, down = gray[:, max(0, l) : r], gray[max(0, t) : b, :].T
    high, wide = gray.shape
    # Mỗi cạnh nhìn từ ngoài vào: khung chữ nới ra bao nhiêu điểm ảnh thì tới mép dải.
    pads = [
        _pad(across, t, inset),
        _pad(across[::-1], high - b, inset),
        _pad(down, l, inset),
        _pad(down[::-1], wide - r, inset),
    ]
    # Dải chạm đáy video, hoặc dòng ngắn hơn khung: chỉ cần thấy một cạnh ngang và một cạnh dọc.
    if (pads[0] is None and pads[1] is None) or (pads[2] is None and pads[3] is None):
        return None
    top, bottom = _pair(pads[0], pads[1], round(_UNEVEN_TALL * row_h))
    left, right = _pair(pads[2], pads[3], round(_UNEVEN_WIDE * row_h))
    inside = img[max(0, t) : b, max(0, l) : r].reshape(-1, 3)
    # Phần tối nhất của ô là dải nền, không phải chữ hay khoảng trống cạnh dòng ngắn; khung rộng
    # có thể nửa là cảnh phim nên lấy một phần tư tối nhất.
    level = inside.max(axis=1)
    base = inside[level <= np.percentile(level, 25)]
    colour = np.median(base, axis=0)
    if colour.max() > _DARK:
        return None
    return Plate(left, top, right, bottom, (int(colour[2]), int(colour[1]), int(colour[0])))
