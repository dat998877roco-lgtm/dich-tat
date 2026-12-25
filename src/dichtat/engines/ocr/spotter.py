"""Nhìn một khung hình rồi cho biết chữ trong đó là tiếng gì, để khỏi phải chọn tay.

Chỉ đọc vài dòng to nhất: model PP-OCRv6 (Nhật, Trung, Anh, có sẵn trong gói rapidocr) đọc trước,
dòng nào nó không đọc nổi mới đưa cho model tiếng Hàn. Luật chọn tiếng ở core/spot_language.py.
Ý chọn tiếng bằng cách đọc thử nhiều model rồi so độ chắc: ramjke/Translumo (Apache-2.0).
"""

from __future__ import annotations

import logging
import threading
import time

import numpy as np

from dichtat.core.spot_language import SURE_READ, spot_language
from dichtat.engines.ocr.rapid_ocr import RapidOcr

log = logging.getLogger(__name__)

MAX_LINES = 12  # đủ để đoán, mà không phải đọc cả khung


class LanguageSpotter:
    """Nạp model ở lần gọi đầu. Luồng quét và luồng đọc một lần dùng chung."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._reader: RapidOcr | None = None
        self._korean: RapidOcr | None = None

    def __call__(self, frame: np.ndarray) -> str | None:
        with self._lock:
            return self._spot(frame)

    def _spot(self, frame: np.ndarray) -> str | None:
        t0 = time.perf_counter()
        if self._reader is None:
            self._reader = RapidOcr("zh")
        crops = self._reader.line_crops(frame, MAX_LINES)
        readings = self._reader.read_crops(crops)
        unread = [c for c, (_, s) in zip(crops, readings, strict=True) if s < SURE_READ]
        lang = spot_language(readings, self._read_korean(unread))
        log.info(
            "Tự nhận tiếng: %s (%d dòng, %.0f ms)",
            lang,
            len(crops),
            (time.perf_counter() - t0) * 1000,
        )
        return lang

    def _read_korean(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        if not crops:
            return []
        try:
            if self._korean is None:
                self._korean = RapidOcr("ko")
            return self._korean.read_crops(crops)
        except RuntimeError as e:  # chưa tải được model Hàn: vẫn nhận được các tiếng khác
            log.warning("Không đọc thử được chữ Hàn: %s", e)
            return []

    def close(self) -> None:
        with self._lock:
            for reader in (self._reader, self._korean):
                if reader is not None:
                    reader.close()
            self._reader = self._korean = None
