"""Chọn màu nền và màu chữ cho chế độ thay thế chữ gốc (OV-01).

MVP dùng nền màu trơn lấy từ viền quanh vùng chữ (trung vị), chưa inpainting.
"""

from __future__ import annotations

import numpy as np

from dichtat.core.models import Rect


def border_color(frame: np.ndarray, rect: Rect, ring: int = 3) -> tuple[int, int, int]:
    """Màu (R, G, B) trung vị của dải viền `ring` px quanh rect, toạ độ theo khung hình.

    Khung hình dạng BGRA hoặc BGR. Vùng chạm mép ảnh thì chỉ lấy phần viền có thật.
    """
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x - ring), max(0, rect.y - ring)
    x1, y1 = min(w, rect.right + ring), min(h, rect.bottom + ring)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0)
    patch = frame[y0:y1, x0:x1, :3]
    mask = np.ones(patch.shape[:2], dtype=bool)
    ix0, iy0 = rect.x - x0, rect.y - y0
    ix1, iy1 = ix0 + rect.w, iy0 + rect.h
    mask[max(0, iy0) : max(0, iy1), max(0, ix0) : max(0, ix1)] = False
    pixels = patch[mask] if mask.any() else patch.reshape(-1, 3)
    b, g, r = np.median(pixels, axis=0)
    return int(r), int(g), int(b)


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    def ch(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def text_color_for(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    """Đen hoặc trắng, chọn màu có độ tương phản cao hơn với nền."""
    lum = relative_luminance(bg)
    contrast_white = 1.05 / (lum + 0.05)
    contrast_black = (lum + 0.05) / 0.05
    return (255, 255, 255) if contrast_white >= contrast_black else (0, 0, 0)
