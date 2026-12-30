"""Chỗ trống hai bên một dòng chữ, trong cùng khung thoại, nút, ô menu.

Câu tiếng Trung, Hàn một dòng ngắn hơn hẳn bản dịch tiếng Việt nên chữ dịch phải co nhỏ, trong khi
khung thoại còn trống cả nửa. Ở đây đo xem nền trơn kéo tới đâu: dừng ở viền khung, hình vẽ, biểu
tượng, chữ khác. Nền là tranh, cảnh game thì không có chỗ trống nào. Phần nới chỉ in chữ lên nền
trơn có sẵn, không tô đè gì.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dichtat.core.models import Rect

_BAND = 0.15  # xem cao hơn, thấp hơn dòng chữ chừng này lần chiều cao dòng
_PLAIN = 20.0  # nền trơn: điểm trong cột lệch cột mẫu tối đa chừng này (trung bình ba kênh)
_FEW = 0.03  # phần điểm trong cột được phép lệch hơn thế (hạt nhiễu)
_STEP = 8  # xét mỗi lượt chừng này cột
_DRIFT = 0.4  # sau mỗi lượt cột mẫu trôi theo nền chuyển màu
_MARGIN = 0.6  # chừa lại trước viền khung, hình, chữ khác, theo chiều cao dòng
_FURTHEST = 1.2  # nới mỗi bên tối đa chừng này lần bề ngang dòng chữ gốc
_LEAST = 0.4  # hẹp hơn chừng này lần chiều cao dòng thì coi như không có
_EVEN = 0.25  # hai bên chênh nhau trong mức này: chữ nằm giữa khung


def spare_room(frame: np.ndarray, rect: Rect, pad: int = 3) -> tuple[int, int]:
    """(trái, phải): số điểm ảnh nền trơn liền sát ngoài khung chữ `rect` nới `pad`, đã trừ lề."""
    h, w = frame.shape[:2]
    reach = round(_FURTHEST * rect.w + _MARGIN * rect.h)
    extra = max(1, round(_BAND * rect.h))
    y0, y1 = max(0, rect.y - extra), min(h, rect.bottom + extra)
    x0, x1 = rect.x - pad, rect.right + pad
    if y1 - y0 < 4 or x0 < 0 or x1 > w:
        return 0, 0
    right = frame[y0:y1, x1 : min(w, x1 + reach), :3]
    left = frame[y0:y1, max(0, x0 - reach) : x0, :3][:, ::-1]
    return tuple(_usable(_plain_run(side), rect) for side in (left, right))


def _usable(run: int, rect: Rect) -> int:
    room = min(run - round(_MARGIN * rect.h), round(_FURTHEST * rect.w))
    return room if room >= _LEAST * rect.h else 0


def _plain_run(side: np.ndarray) -> int:
    """Số cột đầu tiên của `side` còn là nền trơn."""
    if side.shape[1] < 4:
        return 0
    sample = np.median(side[:, :3], axis=1).astype(np.float32)
    if float(np.ptp(np.median(sample, axis=1))) > 3 * _PLAIN:
        return 0  # ngay cạnh chữ đã có viền, hình
    rows = len(side)
    for x in range(0, side.shape[1], _STEP):
        cols = side[:, x : x + _STEP].astype(np.float32)
        off = np.abs(cols - sample[:, None]) @ np.full(3, 1 / 3, np.float32)
        busy = np.count_nonzero(off > _PLAIN, axis=0) > _FEW * rows
        if busy.any():
            return x + int(busy.argmax())
        sample += _DRIFT * (cols.mean(axis=1) - sample)
    return side.shape[1]


def widened(
    rect: Rect, room: tuple[int, int], others: Sequence[Rect], align: str | None
) -> tuple[Rect, str] | None:
    """(khung đặt chữ, kiểu căn) khi nới ra chỗ trống; None nếu không nới được.

    others: khung các đoạn chữ khác lúc này; chữ mới hiện ra ở chỗ trống thì phần nới lùi lại."""
    left, right = room
    keep = round(_MARGIN * rect.h)
    for o in others:
        if min(rect.bottom, o.bottom) - max(rect.y, o.y) <= 0.1 * min(rect.h, o.h):
            continue
        if o.x + o.w / 2 >= rect.x + rect.w / 2:
            right = min(right, o.x - rect.right - keep)
        else:
            left = min(left, rect.x - o.right - keep)
    left, right = (side if side >= _LEAST * rect.h else 0 for side in (left, right))
    if align is None:
        align = (
            "center" if left and right and abs(left - right) <= _EVEN * (left + right) else "left"
        )
    if align == "center":
        left = right = min(left, right)
    elif align == "left":
        left = 0
    else:
        right = 0
    if not left and not right:
        return None
    return Rect(rect.x - left, rect.y, rect.w + left + right, rect.h), align
