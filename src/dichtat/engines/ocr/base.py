"""Interface OCR. Engine nhận ảnh numpy (H, W, 3|4) và trả dòng chữ kèm toạ độ."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from dichtat.core.models import OcrLine


@runtime_checkable
class OcrEngine(Protocol):
    name: str

    def recognize(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        """Toạ độ trả về tính theo ảnh đầu vào (góc trên trái ảnh = 0, 0)."""
        ...
