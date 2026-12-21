"""Interface chụp màn hình."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from dichtat.core.models import Rect


@runtime_checkable
class CaptureEngine(Protocol):
    name: str

    def grab(self) -> tuple[np.ndarray, Rect]:
        """Chụp một khung. Trả về (ảnh BGRA, vị trí ảnh trên màn hình theo pixel vật lý)."""
        ...

    def close(self) -> None: ...
