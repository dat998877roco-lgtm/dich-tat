"""Đọc/ghi ảnh cho các script spike (Pillow). Khung hình nội bộ dùng BGRA."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_bgra(path: str | Path) -> np.ndarray:
    from PIL import Image

    rgba = np.asarray(Image.open(path).convert("RGBA"))
    return np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]])


def save_bgra(frame: np.ndarray, path: str | Path) -> None:
    from PIL import Image

    rgb = frame[:, :, [2, 1, 0]] if frame.shape[2] >= 3 else frame
    Image.fromarray(np.ascontiguousarray(rgb)).save(path)
