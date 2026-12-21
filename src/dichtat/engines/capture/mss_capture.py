"""Chụp một vùng màn hình bằng mss (dự phòng, và cho chế độ quét vùng).

CHƯA CHẠY THỬ TRÊN WINDOWS. mss 10.2.0: mss.mss().grab(dict) trả ScreenShot,
np.asarray(ScreenShot) cho mảng BGRA (H, W, 4).
"""

from __future__ import annotations

import numpy as np

from dichtat.core.models import Rect


class MssRegionCapture:
    name = "mss"

    def __init__(self, region: Rect) -> None:
        import mss

        if region.w <= 0 or region.h <= 0:
            raise ValueError("Vùng chụp phải có kích thước dương")
        self._region = region
        self._sct = mss.mss()

    def grab(self) -> tuple[np.ndarray, Rect]:
        shot = self._sct.grab(
            {"left": self._region.x, "top": self._region.y,
             "width": self._region.w, "height": self._region.h}
        )
        return np.asarray(shot), self._region

    def close(self) -> None:
        self._sct.close()
