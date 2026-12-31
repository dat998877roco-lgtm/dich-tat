"""Luồng nền chạy OCR và dịch để giao diện không bị đứng.

WindowsOcr giữ event loop riêng nên chỉ dùng từ một luồng: worker tạo engine
ngay trong luồng của nó và tạo lại khi đổi ngôn ngữ.
Dịch đi qua TranslationService: câu đã dịch được lưu vào SQLite, gặp lại thì lấy
từ bộ nhớ, không gọi API (đỡ tốn lượt miễn phí).
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np
from PySide6.QtCore import QObject, QThread, Signal, Slot

from dichtat.context.normalize import strip_footnotes
from dichtat.context.profiles import DEFAULT_GLOSSARY, DEFAULT_GLOSSARY_VERSION
from dichtat.context.recent import RecentPairs
from dichtat.core.alignment import column_aligns, lines_align, row_count
from dichtat.core.bullets import has_mark
from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect, Segment, Tilt, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.core.spot_language import AUTO
from dichtat.core.tilt import scale_tilt, straight_rect, straighten
from dichtat.engines.ocr.base import OcrEngine
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.render.erase import erased_patch
from dichtat.render.style import background_patch, border_color, text_color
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
    # nền dựng lại dưới từng khối chữ (RGB uint8), cho kiểu nền "hoà theo ảnh gốc"
    block_patches: tuple[np.ndarray | None, ...] = ()
    block_aligns: tuple[str | None, ...] = ()  # căn trái, giữa, phải của từng đoạn
    upscaled: bool = False  # đã đọc lại ở ảnh phóng to 2x
    lang: str = ""  # đọc bằng tiếng nào (khi để "Tự nhận" thì là tiếng nhận ra)
    block_tilts: tuple[Tilt | None, ...] = ()  # độ nghiêng từng đoạn (nền đã xoay cho thẳng)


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
    patches: list[np.ndarray | None] = []
    if image is not None:
        for b in groups:
            look, rect = image, b.rect
            turned = straighten(image, rect, b.tilt, LOOK_MARGIN) if b.tilt else None
            others = [o.rect for o in groups if o is not b]
            if turned is not None:
                look, rect = turned
                others = []  # khung của đoạn khác không còn đúng chỗ trên ảnh đã xoay
            bg = border_color(look, rect)
            patch = erased_patch(
                look, rect, row_count(b.lines), avoid=others, marked=has_mark(b.text)
            )
            if patch is None:
                patch = background_patch(look, rect, avoid=others)
            patches.append(patch)
            colors.append((bg, text_color(look, rect, bg, patch, 3)))
    return OcrResult(
        "\n\n".join(blocks),
        blocks,
        len(lines),
        ms,
        block_rects=tuple(b.rect for b in groups),
        block_aligns=tuple(
            column_aligns(
                [straight_rect(b.rect, b.tilt) for b in groups],
                [lines_align(b.lines) for b in groups],
            )
        ),
        block_colors=tuple(colors),
        block_patches=tuple(patches),
        block_tilts=tuple(b.tilt for b in groups),
    )


# Từ điển mặc định cho thuật ngữ game model hay dịch sai (tìm được khi thử thật).
# Đổi nội dung thì tăng version để không dùng lại bản dịch cũ trong bộ nhớ.

LOOK_MARGIN = 6  # ảnh xoay thẳng quanh chữ nghiêng chừa thêm bấy nhiêu điểm để lấy màu nền
SMALL_LINE_PX = 18  # dòng thấp hơn mức này: đọc lại ở ảnh phóng to 2 lần


def _char_count(lines: list[OcrLine]) -> int:
    return sum(len(ln.text.strip()) for ln in lines)


def recognize_adaptive(
    engine: OcrEngine, image: np.ndarray, lang: str | None
) -> tuple[list[OcrLine], bool]:
    """OCR một lần; nếu chữ nhỏ (chữ game thường 12-16 px) thì đọc lại ở ảnh phóng to 2x.

    Giữ kết quả đọc được nhiều ký tự hơn. Toạ độ luôn theo ảnh gốc.
    Trả về (các dòng, có dùng ảnh phóng to hay không).
    """
    lines = engine.recognize(image, lang)
    if getattr(engine, "handles_small_text", False):
        return lines, False
    heights = sorted(ln.rect.h for ln in lines)
    small = not heights or heights[len(heights) // 2] < SMALL_LINE_PX
    if not small or max(image.shape[:2]) * 2 > 8000:
        return lines, False
    big = np.repeat(np.repeat(image, 2, axis=0), 2, axis=1)
    try:
        big_lines = engine.recognize(big, lang)
    except Exception:  # noqa: BLE001 - lần đọc thêm lỗi thì giữ kết quả lần đầu
        log.exception("OCR ảnh phóng to lỗi")
        return lines, False
    if _char_count(big_lines) <= _char_count(lines):
        return lines, False
    out = []
    for ln in big_lines:
        r = ln.rect
        rect = Rect(r.x // 2, r.y // 2, max(1, r.w // 2), max(1, r.h // 2))
        out.append(replace(ln, rect=rect, tilt=scale_tilt(ln.tilt, 0.5)))
    return out, True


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
        spotter: Callable[[np.ndarray], str | None] | None = None,
    ) -> None:
        """spotter: nhìn ảnh cho biết chữ là tiếng gì, khi để "Tự nhận"."""
        super().__init__()
        self._ocr_factory = ocr_factory
        self._spotter = spotter
        self._translator_factory = translator_factory
        self._db_factory = db_factory or (lambda: Database(":memory:"))
        self._db: Database | None = None
        self._engine: OcrEngine | None = None
        self._engine_lang: str | None = None
        self._services: dict[str, TranslationService] = {}
        # Câu vừa dịch ở vùng đang theo dõi (khung thoại): giữ xưng hô giữa các câu nối tiếp.
        self.recent = RecentPairs()

    @Slot(int, object, str)
    def recognize(self, req_id: int, image: np.ndarray, lang: str) -> None:
        try:
            if lang == AUTO:
                lang = (self._spotter(image) if self._spotter is not None else None) or "en"
            if self._engine is None or self._engine_lang != lang:
                self._close_engine()
                self._engine = self._ocr_factory(lang)
                self._engine_lang = lang
            t0 = time.perf_counter()
            lines, upscaled = recognize_adaptive(self._engine, image, lang)
            ms = (time.perf_counter() - t0) * 1000
            result = lines_to_result(lines, lang, ms, image)
            result = replace(result, upscaled=upscaled, lang=lang)
            log.info(
                "OCR %dx%d: %d dòng, %.0f ms%s",
                image.shape[1],
                image.shape[0],
                result.line_count,
                ms,
                " (đọc lại ở ảnh 2x)" if upscaled else "",
            )
            self.ocr_done.emit(req_id, result)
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

    def warmup(self, translator: str) -> None:
        """Nạp sẵn thư viện và bộ dịch (lần đầu mất ~1 s) để lần dịch đầu không phải chờ."""
        try:
            t0 = time.perf_counter()
            self._service(translator)
            log.info(
                "Đã nạp sẵn bộ dịch %s trong %.0f ms", translator, (time.perf_counter() - t0) * 1000
            )
        except Exception as e:  # noqa: BLE001 - chưa có key...: để lần dịch thật báo lỗi
            log.info("Chưa nạp sẵn được bộ dịch %s: %s", translator, e)

    @Slot()
    def reset_translators(self) -> None:
        """Gọi khi đổi key hoặc model: lần dịch sau tạo bộ dịch mới."""
        self._services.clear()

    def translate(
        self,
        req_id: int,
        text: str,
        lang: str,
        translator: str,
        ctx: TranslationContext | None = None,
    ) -> None:
        """ctx: ngữ cảnh của hồ sơ game (từ điển, xưng hô). None = hồ sơ mặc định."""
        try:
            service = self._service(translator)
            paragraphs = [strip_footnotes(p) for p in split_paragraphs(text)]
            paragraphs = [p for p in paragraphs if p]
            if not paragraphs:
                self.translate_done.emit(req_id, TranslateResult("", 0, 0, 0, 0.0, translator))
                return
            segments = [Segment(i, 1, p) for i, p in enumerate(paragraphs)]
            if ctx is None:
                ctx = TranslationContext(
                    source_lang=lang or None,
                    glossary=DEFAULT_GLOSSARY,
                    glossary_version=DEFAULT_GLOSSARY_VERSION,
                )
            recent = self.recent.lines(exclude={s.text for s in segments})
            if recent:
                ctx = replace(ctx, recent_lines=recent)
            t0 = time.perf_counter()
            results = {t.region_id: t for t in service.translate(segments, ctx)}
            for seg in segments:
                if seg.region_id in results:
                    self.recent.add(seg.text, results[seg.region_id].text)
            ms = (time.perf_counter() - t0) * 1000
            log.info(
                "Dịch %d đoạn bằng %s: %.0f ms, %d từ bộ nhớ",
                len(paragraphs),
                translator,
                ms,
                sum(1 for t in results.values() if t.from_cache),
            )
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


class TranslateQueue:
    """Chạy worker.translate trên một luồng nền riêng (daemon).

    Tách khỏi luồng OCR để lời gọi API chậm (tới vài chục giây) không chặn OCR và
    không giữ app lại khi thoát: luồng daemon dừng cùng tiến trình. SQLite ở chế độ
    WAL nên tắt ngang lúc đang ghi cũng không hỏng dữ liệu.
    """

    _STOP = object()
    _RESET = object()

    def __init__(self, worker: OcrWorker) -> None:
        self.worker = worker
        self._q: queue.Queue = queue.Queue()
        self._thread = threading.Thread(target=self._loop, name="translate", daemon=True)
        self._thread.start()

    def submit(
        self,
        req_id: int,
        text: str,
        lang: str,
        translator: str,
        ctx: TranslationContext | None = None,
    ) -> None:
        self._q.put((req_id, text, lang, translator, ctx))

    def reset(self) -> None:
        self._q.put(self._RESET)

    def warmup(self, translator: str) -> None:
        self._q.put(("warmup", translator))

    def stop(self) -> None:
        self._q.put(self._STOP)

    def _loop(self) -> None:
        while True:
            job = self._q.get()
            if job is self._STOP:
                return
            if job is self._RESET:
                self.worker.reset_translators()
                continue
            if job[0] == "warmup":
                self.worker.warmup(job[1])
                continue
            # Chỉ dịch yêu cầu mới nhất: bỏ các yêu cầu cũ còn trong hàng đợi.
            while True:
                try:
                    nxt = self._q.get_nowait()
                except queue.Empty:
                    break
                if nxt is self._STOP:
                    return
                if nxt is self._RESET:
                    self.worker.reset_translators()
                    continue
                if nxt[0] == "warmup":
                    continue
                job = nxt
            self.worker.translate(*job)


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
