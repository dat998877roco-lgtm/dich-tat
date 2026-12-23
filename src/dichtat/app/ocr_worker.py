"""Luồng nền chạy OCR (và dịch thử) để giao diện không bị đứng.

WindowsOcr giữ event loop riêng nên chỉ dùng từ một luồng: worker tạo engine
ngay trong luồng của nó và tạo lại khi đổi ngôn ngữ.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot

from dichtat.core.grouping import group_lines
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.ocr.base import OcrEngine
from dichtat.engines.translate.base import TranslationError, Translator

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class OcrResult:
    text: str  # các khối cách nhau một dòng trống
    blocks: tuple[str, ...]
    line_count: int
    ms: float


def lines_to_result(lines, lang: str | None, ms: float) -> OcrResult:  # noqa: ANN001
    blocks = tuple(b.text for b in group_lines(lines, lang=lang) if b.text.strip())
    return OcrResult("\n\n".join(blocks), blocks, len(lines), ms)


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]


class OcrWorker(QObject):
    ocr_done = Signal(int, object)  # req_id, OcrResult
    ocr_failed = Signal(int, str)
    translate_done = Signal(int, str)
    translate_failed = Signal(int, str)

    def __init__(
        self,
        ocr_factory: Callable[[str], OcrEngine],
        translator_factory: Callable[[], Translator] | None = None,
    ) -> None:
        super().__init__()
        self._ocr_factory = ocr_factory
        self._translator_factory = translator_factory
        self._engine: OcrEngine | None = None
        self._engine_lang: str | None = None
        self._translator: Translator | None = None

    @Slot(int, object, str)
    def recognize(self, req_id: int, image: np.ndarray, lang: str) -> None:
        try:
            if self._engine is None or self._engine_lang != lang:
                self._close_engine()
                self._engine = self._ocr_factory(lang)
                self._engine_lang = lang
            t0 = time.perf_counter()
            lines = self._engine.recognize(image, lang)
            ms = (time.perf_counter() - t0) * 1000
            self.ocr_done.emit(req_id, lines_to_result(lines, lang, ms))
        except Exception as e:  # noqa: BLE001 - báo mọi lỗi lên giao diện
            log.exception("OCR lỗi")
            self.ocr_failed.emit(req_id, str(e) or type(e).__name__)

    @Slot(int, str, str)
    def translate(self, req_id: int, text: str, lang: str) -> None:
        try:
            if self._translator_factory is None:
                raise TranslationError("Chưa có bộ dịch")
            if self._translator is None:
                self._translator = self._translator_factory()
            paragraphs = split_paragraphs(text)
            if not paragraphs:
                self.translate_done.emit(req_id, "")
                return
            segments = [Segment(i, 1, p) for i, p in enumerate(paragraphs)]
            ctx = TranslationContext(source_lang=lang or None)
            out = self._translator.translate(segments, ctx)
            missing = "(chưa dịch được đoạn này)"
            self.translate_done.emit(
                req_id, "\n\n".join(out.get(i, missing) for i in range(len(paragraphs)))
            )
        except Exception as e:  # noqa: BLE001
            log.exception("Dịch lỗi")
            self.translate_failed.emit(req_id, str(e) or type(e).__name__)

    def _close_engine(self) -> None:
        close = getattr(self._engine, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001
                log.exception("Lỗi khi đóng OCR engine")
        self._engine = None
        self._engine_lang = None

    def shutdown(self) -> None:
        """Gọi sau khi luồng đã dừng."""
        self._close_engine()


class WorkerThread:
    """Gói QThread + OcrWorker; `stop()` dừng luồng rồi giải phóng engine."""

    def __init__(self, worker: OcrWorker) -> None:
        self.worker = worker
        self.thread = QThread()
        self.thread.setObjectName("ocr")
        worker.moveToThread(self.thread)
        self.thread.start()

    def stop(self, timeout_ms: int = 3000) -> None:
        self.thread.quit()
        if not self.thread.wait(timeout_ms):
            log.warning("Luồng OCR không dừng sau %d ms", timeout_ms)
            return
        self.worker.shutdown()
