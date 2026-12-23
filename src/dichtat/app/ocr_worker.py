"""Luồng nền chạy OCR và dịch để giao diện không bị đứng.

WindowsOcr giữ event loop riêng nên chỉ dùng từ một luồng: worker tạo engine
ngay trong luồng của nó và tạo lại khi đổi ngôn ngữ.
Dịch đi qua TranslationService: câu đã dịch được lưu vào SQLite, gặp lại thì lấy
từ bộ nhớ, không gọi API (đỡ tốn lượt miễn phí).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot

from dichtat.core.grouping import group_lines
from dichtat.core.models import Rect, Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.ocr.base import OcrEngine
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.render.style import border_color, text_color_for
from dichtat.storage.db import Database

log = logging.getLogger(__name__)


RGB = tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class OcrResult:
    text: str  # các khối cách nhau một dòng trống
    blocks: tuple[str, ...]
    line_count: int
    ms: float
    block_rects: tuple[Rect, ...] = ()  # toạ độ trong ảnh vùng chọn (pixel vật lý)
    block_colors: tuple[tuple[RGB, RGB], ...] = ()  # (nền, chữ) cho lớp phủ


@dataclass(frozen=True, slots=True)
class TranslateResult:
    text: str
    paragraphs: int
    from_cache: int
    missing: int
    ms: float
    model: str
    parts: tuple[str, ...] = ()  # bản dịch từng đoạn, cùng thứ tự với đoạn gốc


def lines_to_result(
    lines,  # noqa: ANN001
    lang: str | None,
    ms: float,
    image: np.ndarray | None = None,
) -> OcrResult:
    groups = [b for b in group_lines(lines, lang=lang) if b.text.strip()]
    blocks = tuple(b.text for b in groups)
    colors: list[tuple[RGB, RGB]] = []
    if image is not None:
        for b in groups:
            bg = border_color(image, b.rect)
            colors.append((bg, text_color_for(bg)))
    return OcrResult(
        "\n\n".join(blocks),
        blocks,
        len(lines),
        ms,
        block_rects=tuple(b.rect for b in groups),
        block_colors=tuple(colors),
    )


def split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]


class OcrWorker(QObject):
    ocr_done = Signal(int, object)  # req_id, OcrResult
    ocr_failed = Signal(int, str)
    translate_done = Signal(int, object)  # req_id, TranslateResult
    translate_failed = Signal(int, str)

    def __init__(
        self,
        ocr_factory: Callable[[str], OcrEngine],
        translator_factory: Callable[[str], Translator] | None = None,
        db_factory: Callable[[], Database] | None = None,
    ) -> None:
        super().__init__()
        self._ocr_factory = ocr_factory
        self._translator_factory = translator_factory
        self._db_factory = db_factory or (lambda: Database(":memory:"))
        self._db: Database | None = None
        self._engine: OcrEngine | None = None
        self._engine_lang: str | None = None
        self._services: dict[str, TranslationService] = {}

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
            self.ocr_done.emit(req_id, lines_to_result(lines, lang, ms, image))
        except Exception as e:  # noqa: BLE001 - báo mọi lỗi lên giao diện
            log.exception("OCR lỗi")
            self.ocr_failed.emit(req_id, str(e) or type(e).__name__)

    def _service(self, name: str) -> TranslationService:
        if name not in self._services:
            if self._translator_factory is None:
                raise TranslationError("Chưa có bộ dịch")
            if self._db is None:
                self._db = self._db_factory()
            self._services[name] = TranslationService(self._translator_factory(name), self._db)
        return self._services[name]

    @Slot()
    def reset_translators(self) -> None:
        """Gọi khi đổi key hoặc model: lần dịch sau tạo bộ dịch mới."""
        self._services.clear()

    @Slot(int, str, str, str)
    def translate(self, req_id: int, text: str, lang: str, translator: str) -> None:
        try:
            service = self._service(translator)
            paragraphs = split_paragraphs(text)
            if not paragraphs:
                self.translate_done.emit(req_id, TranslateResult("", 0, 0, 0, 0.0, translator))
                return
            segments = [Segment(i, 1, p) for i, p in enumerate(paragraphs)]
            ctx = TranslationContext(source_lang=lang or None)
            t0 = time.perf_counter()
            results = {t.region_id: t for t in service.translate(segments, ctx)}
            ms = (time.perf_counter() - t0) * 1000
            missing_text = "(chưa dịch được đoạn này)"
            parts = tuple(
                results[i].text if i in results else missing_text for i in range(len(paragraphs))
            )
            out = "\n\n".join(parts)
            self.translate_done.emit(
                req_id,
                TranslateResult(
                    text=out,
                    paragraphs=len(paragraphs),
                    from_cache=sum(1 for t in results.values() if t.from_cache),
                    missing=len(paragraphs) - len(results),
                    ms=ms,
                    model=translator,
                    parts=parts,
                ),
            )
        except Exception as e:  # noqa: BLE001
            if isinstance(e, TranslationError):
                log.warning("Dịch lỗi: %s", e)
            else:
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
