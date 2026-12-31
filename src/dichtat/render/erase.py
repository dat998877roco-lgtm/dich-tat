"""Xoá đúng nét chữ gốc khỏi ảnh nền, giữ lại phần tranh nằm giữa các nét.

`background_patch` dựng cả ô từ bốn cạnh nên chữ nằm trên tranh, trên cảnh game thì ô bản dịch thành
một vệt nhoè hình chữ nhật. Ở đây chỉ các điểm thuộc nét chữ bị thay, bằng cv2.inpaint.

Nét chữ là chỗ sáng hơn hoặc tối hơn hẳn chung quanh ở cỡ một nét (biến đổi top-hat, black-hat),
không dựa vào màu chữ: câu có từ tô màu khác, chữ gần màu nền vẫn được xoá. Từ nét, lần ra ngoài
theo viền, bóng cho tới khi hết khác nền. Cách làm này học từ Hon-Lu/OverTranslate (MIT, C#,
Background/CpuTextMask); mã viết riêng bằng OpenCV, bỏ nhiều phần xử lý riêng cho trang web.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from dichtat.core.models import Rect
from dichtat.render.style import avoid_mask

_STROKE = 0.3  # nét dày nhất so với chiều cao dòng chữ
_REACH = 0.2  # viền, bóng lần ra xa nét tối đa chừng này lần chiều cao dòng...
_MAX_REACH = 7  # ...và chừng này điểm ảnh
_MIN_STEP = 24  # nét phải lệch chung quanh ít nhất chừng này
_TAIL = 10  # viền, bóng còn lệch từ chừng này thì vẫn thuộc về chữ
_CONTEXT = 6  # xem thêm chừng này điểm ảnh quanh ô để vá sát mép
_ICON_EDGE = 0.15  # viền tối, bóng mờ quanh hình phím, tính theo chiều cao hình
_MARK_ROOM = 6  # nhìn thêm chừng này điểm ảnh bên trái khung để thấy trọn dấu đầu mục
_BIG_MARK = 1.15  # dấu đầu mục to nhất so với chiều cao dòng
# Còn ít hơn chừng này phần ô không dính nét thì vá cũng chỉ là đoán: dựng từ bốn cạnh tốt hơn.
_MIN_KEPT = 0.12
# Quầng sáng mềm quanh chữ không lần hết được. Nhận ra nó khi nền giữa các nét lệch nền ngoài ô từ
# chừng này (tổng ba kênh), cùng một hướng màu ở gần hết chiều dài dòng chữ.
_GLOW_STEP = 30.0
_GLOW_SAME = 0.8
_HALF_FROM = 12_000  # số điểm phải vá từ chừng này thì vá ở nửa cỡ
_BOX = np.ones((3, 3), np.uint8)
_RIM = np.ones((5, 5), np.uint8)  # sát mép nét, nơi quầng sáng còn rõ nhất


def ink_mask(img: np.ndarray, row_h: float, box: tuple[slice, slice]) -> np.ndarray:
    """Các điểm (bool) của `img` thuộc nét chữ cao `row_h`, gồm viền và bóng. Ngưỡng lấy theo phần
    `box`, nơi chắc chắn có chữ."""
    size = 2 * max(1, round(_STROKE * row_h / 2)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    body = np.zeros(img.shape[:2], bool)
    stands_out = np.zeros(img.shape[:2], np.uint8)
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        response = cv2.morphologyEx(img, op, kernel).max(axis=2)
        level, _ = cv2.threshold(response[box], 0, 255, cv2.THRESH_OTSU)
        body |= response > max(_MIN_STEP, level)
        stands_out = np.maximum(stands_out, response)
    fade = (stands_out > _TAIL).astype(np.uint8)
    mask = body.astype(np.uint8)
    for _ in range(max(1, min(_MAX_REACH, round(_REACH * row_h)))):
        mask |= cv2.dilate(mask, _BOX) & fade
    return cv2.dilate(mask, _BOX).astype(bool)


def _blobs(img: np.ndarray, row_h: float, wide: bool) -> np.ndarray:
    """Các hình đặc (dấu ●, ■) nhỏ hơn dòng chữ, cả mép mờ."""
    size = 2 * max(1, round((1.2 if wide else 0.9) * row_h / 2)) + 1
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)  # nhanh gấp ba so với xét từng kênh màu
    padded = cv2.copyMakeBorder(gray, size, size, size, size, cv2.BORDER_REPLICATE)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
    out = np.zeros(padded.shape[:2], np.uint8)
    for op in (cv2.MORPH_TOPHAT, cv2.MORPH_BLACKHAT):
        found = cv2.morphologyEx(padded, op, kernel)
        count, marks, stats, _ = cv2.connectedComponentsWithStats((found > 90).astype(np.uint8))
        for i in range(1, count):
            w, h, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, 4]
            round_ = abs(int(w) - int(h)) <= max(1.5, 0.25 * max(w, h)) and area >= 0.65 * w * h
            if round_ and 0.2 * row_h <= max(w, h) <= (_BIG_MARK if wide else 1.0) * row_h:
                out |= (marks == i).astype(np.uint8)
    return cv2.dilate(out, _RIM)[size:-size, size:-size].astype(bool)


def _glows(img: np.ndarray, kept: np.ndarray, outside: np.ndarray) -> bool:
    """Phần còn lại giữa các nét (`kept`) mang màu của quầng sáng chứ không phải của nền."""
    diffs = []
    for part in np.array_split(np.arange(img.shape[1]), 6):
        cols = slice(part[0], part[-1] + 1)
        near, far = img[:, cols][kept[:, cols]], img[:, cols][outside[:, cols]]
        if len(near) >= 8 and len(far) >= 8:
            diffs.append(np.median(near, axis=0) - np.median(far, axis=0))
    if len(diffs) < 3:
        return False
    mean = np.mean(diffs, axis=0)
    size = float(np.linalg.norm(mean))
    if np.abs(mean).sum() < _GLOW_STEP:
        return False
    along = [float(d @ mean) / size for d in diffs]
    return float(np.mean([a >= 0.5 * size for a in along])) >= _GLOW_SAME


def _fill(img: np.ndarray, holes: np.ndarray) -> np.ndarray:
    if np.count_nonzero(holes) <= _HALF_FROM:
        return cv2.inpaint(img, holes.astype(np.uint8), 3, cv2.INPAINT_NS)
    # Đoạn văn lớn: vá ở nửa cỡ rồi chỉ chép vào chỗ có nét, nhanh gấp đôi.
    h, w = holes.shape
    half = (max(1, w // 2), max(1, h // 2))
    kept = (~holes).astype(np.float32)
    share = cv2.resize(kept, half, interpolation=cv2.INTER_AREA)
    colour = cv2.resize(img * kept[..., None], half, interpolation=cv2.INTER_AREA)
    small = colour / np.maximum(share, 1e-3)[..., None]
    empty = (share < 0.2).astype(np.uint8)
    small = cv2.inpaint(small.clip(0, 255).astype(np.uint8), empty, 3, cv2.INPAINT_NS)
    out = img.copy()
    out[holes] = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)[holes]
    return out


def erased_patch(
    frame: np.ndarray,
    rect: Rect,
    rows: int,
    inflate: int = 3,
    avoid: Sequence[Rect] = (),
    icons: Sequence[Rect] = (),
    marked: bool = False,
) -> np.ndarray | None:
    """Ảnh nền RGB (h, w, 3) uint8 cho `rect` nới `inflate` px với nét chữ đã xoá; None khi không
    làm được (chữ dọc, chữ quá nhỏ, nét phủ gần kín ô).

    rows: số hàng chữ trong khung. avoid: khung các đoạn chữ khác, không lấy màu từ đó.
    icons: khung các hình nằm giữa câu, xoá cả hình.
    marked: chữ trong khung có dấu đầu mục ●, ■, xoá cả dấu."""
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x - inflate), max(0, rect.y - inflate)
    x1, y1 = min(w, rect.right + inflate), min(h, rect.bottom + inflate)
    if rows < 1 or rect.h < 8 * rows or x1 - x0 < 8 or y1 - y0 < 8:
        return None
    ax, ay = max(0, x0 - _CONTEXT), max(0, y0 - _CONTEXT)
    img = frame[ay : min(h, y1 + _CONTEXT), ax : min(w, x1 + _CONTEXT), :3].copy()
    if img.shape[2] < 3:
        return None
    spot = slice(y0 - ay, y1 - ay), slice(x0 - ax, x1 - ax)
    box = (
        slice(max(0, rect.y - ay), rect.bottom - ay),
        slice(max(0, rect.x - ax), rect.right - ax),
    )
    # Dòng cách dòng thường 1,2-1,5 lần cỡ chữ.
    row_h = rect.h / rows if rows == 1 else 0.8 * rect.h / rows
    holes = np.zeros(img.shape[:2], bool)
    holes[spot] = ink_mask(img, row_h, box)[spot]
    if marked:
        # Dấu to hơn một nét nên không lọt vào mặt nạ trên: tìm riêng ở lề trái. Dấu hay nằm sát mép
        # khung (khung nới ra ôm lấy nó), nên phải nhìn rộng hơn khung thì mới thấy trọn hình.
        left = box[1].start
        side = (
            slice(0, img.shape[0]),
            slice(max(0, left - _MARK_ROOM), min(box[1].stop, left + round(1.6 * row_h))),
        )
        holes[side] |= _blobs(img[side], row_h, True)
    else:
        # Chữ đọc ra chưa thành dấu đầu mục (vd "'Destroy") vẫn có thể có chấm: tìm hẹp như cũ.
        side = box[0], slice(box[1].start, min(box[1].stop, box[1].start + round(1.2 * row_h)))
        holes[side] |= _blobs(img[side], row_h, False)
    holes |= avoid_mask(img.shape[:2], ax, ay, avoid)
    for icon in icons:
        more = max(1, round(_ICON_EDGE * icon.h))
        top, left = max(0, icon.y - more - ay), max(0, icon.x - more - ax)
        holes[top : icon.bottom + more - ay, left : icon.right + more - ax] = True
    if 1.0 - holes[spot].mean() < _MIN_KEPT:
        return None
    inside = np.zeros(img.shape[:2], bool)
    inside[box] = True
    outside = ~inside & ~holes
    outside[spot] = False
    rim = cv2.dilate(holes.astype(np.uint8), _RIM).astype(bool) & ~holes
    if _glows(img, rim & inside, outside):
        return None
    filled = _fill(img, holes)
    return np.ascontiguousarray(filled[spot][..., ::-1])
