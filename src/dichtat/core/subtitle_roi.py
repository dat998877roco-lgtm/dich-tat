"""Tự tìm vùng phụ đề trong cửa sổ game/video ("chỉ dịch phụ đề").

Ý tưởng và các ngưỡng lấy từ TA-LiveSub (github.com/AnhNgo18/TA-LiveSub, tệp talivesub/autoroi.py,
giấy phép MIT, Copyright (c) 2026 TA-LiveSub), viết lại cho kiểu dữ liệu của app: thay vì chạy riêng
bước dò chữ, dùng luôn các dòng OCR mà lần quét cửa sổ đã đọc.

Dòng giống phụ đề: nằm ở nửa dưới, căn giữa theo chiều ngang (hoặc trùm qua giữa), đủ dài, cao vừa
cỡ chữ phụ đề. Chữ HUD (bản đồ nhỏ, đồng hồ, tiền ở các góc) lệch ra mép nên bị loại. Vùng phụ đề =
bao quanh các dòng phụ đề thấy trong 5 phút gần nhất, chừa chỗ cho phụ đề 2-3 dòng; cần thấy ở ít
nhất hai lần quét khác nhau mới dời vùng. Chưa thấy lần nào thì dùng dải giữa dưới màn hình.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from dichtat.core.models import Rect

SEARCH_TOP = 0.45  # chỉ tìm phụ đề ở phần dưới mốc này (0 = mép trên)
MEMORY_S = 300.0  # nhớ chỗ phụ đề đã thấy trong chừng này giây (vùng không nhảy liên tục)
MIN_HITS = 2  # cần thấy phụ đề ở ít nhất chừng này lần quét khác nhau mới dời vùng
MAX_HITS = 300
# Chưa thấy phụ đề nào: dải giữa dưới màn hình (x, y, w, h chuẩn hoá 0..1).
DEFAULT_ROI = (0.15, 0.78, 0.70, 0.20)

Box = tuple[float, float, float, float]  # x0, y0, x1, y1 chuẩn hoá 0..1


def subtitle_boxes(rects: Iterable[Rect], frame_w: int, frame_h: int) -> list[Box]:
    """Các khung (toạ độ trong khung hình) trông giống một dòng phụ đề, chuẩn hoá 0..1."""
    out: list[Box] = []
    if frame_w <= 0 or frame_h <= 0:
        return out
    for r in rects:
        x0, x1 = r.x / frame_w, r.right / frame_w
        y0, y1 = r.y / frame_h, r.bottom / frame_h
        w, h = x1 - x0, y1 - y0
        if y0 < SEARCH_TOP:
            continue
        if not 0.012 <= h <= 0.08:  # cỡ chữ phụ đề: khoảng 13-86 px ở màn 1080p
            continue
        if w < 0.05 or r.w < 3 * r.h:  # dòng chữ phải dài, không phải biểu tượng lẻ
            continue
        cx = (x0 + x1) / 2
        if abs(cx - 0.5) > 0.12 and not (x0 < 0.45 and x1 > 0.55):  # phụ đề căn giữa
            continue
        out.append((x0, y0, x1, y1))
    return out


class SubtitleLocator:
    """Nhớ chỗ các dòng phụ đề đã thấy và suy ra vùng phụ đề (x, y, w, h chuẩn hoá)."""

    def __init__(self) -> None:
        self.hits: list[tuple[float, Box]] = []  # (lúc thấy, khung)
        self.roi: tuple[float, float, float, float] | None = None

    def reset(self) -> None:
        self.hits.clear()
        self.roi = None

    def feed(self, boxes: list[Box], now: float) -> tuple[float, float, float, float] | None:
        """Khung phụ đề của MỘT lần quét. Trả về vùng mới nếu vùng phải dời, ngược lại None."""
        self.hits = [(t, b) for t, b in self.hits if now - t <= MEMORY_S]
        self.hits += [(now, b) for b in boxes]
        del self.hits[:-MAX_HITS]
        if len({round(t, 2) for t, _ in self.hits}) < MIN_HITS:
            return None
        roi = self._fit([b for _, b in self.hits])
        if self.roi is None or max(abs(a - b) for a, b in zip(roi, self.roi, strict=True)) > 0.012:
            self.roi = roi
            return roi
        return None

    def current(self) -> tuple[float, float, float, float]:
        return self.roi or DEFAULT_ROI

    def contains(self, rect: Rect, frame_w: int, frame_h: int) -> bool:
        """Tâm khung (toạ độ trong khung hình) có nằm trong vùng phụ đề không."""
        if frame_w <= 0 or frame_h <= 0:
            return False
        x, y, w, h = self.current()
        cx, cy = (rect.x + rect.w / 2) / frame_w, (rect.y + rect.h / 2) / frame_h
        return x <= cx <= x + w and y <= cy <= y + h

    def area(self, frame_w: int, frame_h: int) -> Rect:
        """Phần khung hình cần OCR để vừa đọc phụ đề vừa tìm được chỗ phụ đề mới: từ mốc
        SEARCH_TOP xuống hết khung hình."""
        top = int(frame_h * SEARCH_TOP)
        return Rect(0, top, frame_w, max(1, frame_h - top))

    @staticmethod
    def _fit(boxes: list[Box]) -> tuple[float, float, float, float]:
        a = np.array(boxes, dtype=np.float32)
        lh = float(np.median(a[:, 3] - a[:, 1]))
        bottom = min(1.0, float(np.percentile(a[:, 3], 95)) + 0.6 * lh)
        top = float(np.percentile(a[:, 1], 5)) - 0.6 * lh
        top = max(0.0, min(top, bottom - 3.2 * lh))  # luôn đủ chỗ cho phụ đề 2 dòng
        half = (
            max(0.5 - float(np.percentile(a[:, 0], 5)), float(np.percentile(a[:, 2], 95)) - 0.5)
            + 0.05
        )
        half = min(max(half, 0.30), 0.46)  # chừa chỗ cho câu dài hơn những câu đã thấy
        return (
            round(0.5 - half, 4),
            round(top, 4),
            round(2 * half, 4),
            round(bottom - top, 4),
        )
