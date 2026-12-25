"""Tìm xem chữ vừa rời chỗ cũ đã trôi đi đâu quanh đó, để dời bản dịch theo mà không phải đọc lại.

Trong game, chữ hay trôi: danh sách cuộn trong một khung nhỏ, bảng trượt ra, tên trên đầu nhân vật,
camera xoay. Coi chữ là mất thì bản dịch tắt, đợi OCR đọc lại rồi mới hiện: chớp suốt lúc trôi.
Ở đây đem nét chữ đã nhớ (core/presence.py) dò trong vùng quanh chỗ cũ; thấy nét y như cũ thì chữ
đã trôi tới đó. Đoạn trôi của vùng vừa tìm ra được thử trước cho các vùng khác, vì danh sách hay
camera làm mọi chữ trôi như nhau.

Ý tưởng dò chữ trôi và thử lại đoạn trôi của chữ khác: mortrop/glossover (MIT, C#,
Glossover.Core/Live/LetterMap.cs và TrackedText.cs). Mã ở đây viết riêng, dùng cv2.matchTemplate.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from dichtat.core.models import Rect
from dichtat.core.presence import SAME_INK, InkSignature, ink_detail, ink_rms, ink_similarity

FARTHEST = 160  # dò xa tối đa chừng này điểm ảnh mỗi phía, giữa hai lần xem
MIN_PEAK = 0.6  # khớp thô dưới mức này thì khỏi dò kỹ
MIN_STRENGTH = 0.5  # nét ở chỗ mới phải đậm ít nhất chừng này phần nét cũ (nền chìm cũng "giống")
MIN_INK = 400  # ít điểm nét hơn thì dễ khớp nhầm ("1", "I"): không dò


def can_chase(sig: InkSignature | None) -> bool:
    return sig is not None and sig.clear and float(sig.mask.sum()) >= MIN_INK


def is_at(sig: InkSignature, frame: np.ndarray, rect: Rect, slack: int = 1) -> float:
    """Độ giống của nét chữ ở `rect` (0 khi ra ngoài khung hình hoặc nét ở đó quá chìm)."""
    h, w = frame.shape[:2]
    if rect.x < 0 or rect.y < 0 or rect.right > w or rect.bottom > h:
        return 0.0
    if (ink_rms(sig, frame, rect) or 0.0) < MIN_STRENGTH * sig.rms:
        return 0.0
    return ink_similarity(sig, frame, rect, slack) or 0.0


def find_move(
    sig: InkSignature, frame: np.ndarray, rect: Rect, reach: int = FARTHEST
) -> tuple[int, int] | None:
    """(dx, dy) từ `rect` (toạ độ khung hình) tới chỗ chữ đang nằm, None khi không thấy quanh đó."""
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x - reach), max(0, rect.y - reach)
    x1, y1 = min(w, rect.right + reach), min(h, rect.bottom + reach)
    rows, cols = sig.detail.shape
    scale_x, scale_y = cols / rect.w, rows / rect.h
    size = (round((x1 - x0) * scale_x), round((y1 - y0) * scale_y))
    if size[0] < cols or size[1] < rows:
        return None
    area = ink_detail(frame[y0:y1, x0:x1], size)
    scores = cv2.matchTemplate(area, sig.detail, cv2.TM_CCORR_NORMED, mask=sig.mask)
    scores = np.where(np.isfinite(scores), scores, 0.0)
    _, peak, _, (col, row) = cv2.minMaxLoc(scores)
    if peak < MIN_PEAK:
        return None
    # Ảnh dò đã thu nhỏ: dò kỹ từng điểm ảnh thật quanh chỗ khớp nhất.
    left, top = x0 + col / scale_x, y0 + row / scale_y
    slack = max(1, math.ceil(0.5 / min(scale_x, scale_y)))
    best, where = 0.0, None
    for y in range(round(top) - slack, round(top) + slack + 1):
        for x in range(round(left) - slack, round(left) + slack + 1):
            score = is_at(sig, frame, Rect(x, y, rect.w, rect.h), slack=0)
            if score > best:
                best, where = score, (x - rect.x, y - rect.y)
    return where if best >= SAME_INK and where != (0, 0) else None
