"""Đổi toạ độ pixel vật lý (từ capture/OCR) sang toạ độ logic của Qt (OV-03).

Giả định về Qt 6 trên Windows với DPI-aware theo từng màn hình: mỗi màn hình giữ
nguyên gốc toạ độ vật lý, còn kích thước chia cho devicePixelRatio. Tức là:
    logic = gốc_màn_hình + (vật_lý - gốc_màn_hình) / dpr
GIẢ ĐỊNH NÀY CẦN XÁC MINH Ở SP-04 trên 2 màn hình khác scale.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from dichtat.core.models import Rect


@dataclass(frozen=True, slots=True)
class ScreenInfo:
    logical_x: int
    logical_y: int
    logical_w: int
    logical_h: int
    dpr: float

    @property
    def physical(self) -> Rect:
        return Rect(
            self.logical_x,
            self.logical_y,
            round(self.logical_w * self.dpr),
            round(self.logical_h * self.dpr),
        )


@dataclass(frozen=True, slots=True)
class LogicalRect:
    x: float
    y: float
    w: float
    h: float


def screen_for(rect: Rect, screens: Sequence[ScreenInfo]) -> ScreenInfo:
    """Màn hình chứa tâm rect; không thấy thì màn hình giao nhiều nhất, rồi màn đầu tiên."""
    if not screens:
        raise ValueError("Không có thông tin màn hình")
    cx, cy = rect.x + rect.w / 2, rect.y + rect.h / 2
    for s in screens:
        p = s.physical
        if p.x <= cx < p.right and p.y <= cy < p.bottom:
            return s
    best = max(
        screens,
        key=lambda s: (s.physical.intersection(rect).area if s.physical.intersection(rect) else 0),
    )
    return best


def physical_to_logical(rect: Rect, screens: Sequence[ScreenInfo]) -> LogicalRect:
    s = screen_for(rect, screens)
    return LogicalRect(
        s.logical_x + (rect.x - s.logical_x) / s.dpr,
        s.logical_y + (rect.y - s.logical_y) / s.dpr,
        rect.w / s.dpr,
        rect.h / s.dpr,
    )
