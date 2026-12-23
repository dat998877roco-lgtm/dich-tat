"""Dịch giọng nói: nghe tiếng máy đang phát (game, video), chuyển thành chữ, dịch, hiện phụ đề.

Ba luồng nền, nối với nhau bằng hàng đợi:
- Luồng nghe: đọc âm thanh từ loa (loopback) -> VAD cắt thành từng câu.
- Luồng nhận giọng: Whisper chuyển câu thành chữ -> lọc câu "ảo" -> hiện chữ gốc ngay.
- Luồng dịch: tra cache trước, phần còn lại gom nhiều câu vào MỘT lượt gọi model, giãn nhịp
  bằng RateGate như chế độ dịch cả cửa sổ (không vượt giới hạn miễn phí của Gemini).

Nguồn chữ (SOURCE_TEXT, chế độ dịch clipboard): không có luồng nghe, chữ được đưa vào bằng
`add_text()` từ luồng giao diện, phần dịch và phụ đề dùng chung.

Phụ đề chỉ có ích khi kịp lúc: câu nào chờ quá `stale_s` mà chưa dịch được thì bỏ, còn
hàng đợi nhận giọng bị dồn (máy chậm) thì bỏ câu cũ, giữ câu mới.
"""

from __future__ import annotations

import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from PySide6.QtCore import QObject, Signal

from dichtat.app.window_mode import RateGate
from dichtat.core.models import ContentKind, Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.audio.capture import AudioSource
from dichtat.engines.audio.vad import SAMPLE_RATE, UtteranceSegmenter
from dichtat.engines.stt.base import SttEngine, SttError, is_hallucination
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.storage.db import Database

SOURCE_WHISPER = "whisper"  # thu tiếng loa + Whisper chạy trên máy
SOURCE_CAPTIONS = "livecaptions"  # đọc chữ từ Live Captions của Windows 11
SOURCE_TEXT = "text"  # chữ đưa vào bằng add_text() (chép từ game, công cụ móc chữ)


class CaptionReader(Protocol):
    name: str

    def start(self) -> None: ...
    def read(self) -> str: ...
    def stop(self) -> None: ...


def _default_captions_reader() -> CaptionReader:
    from dichtat.engines.stt.live_captions import LiveCaptionsReader

    return LiveCaptionsReader()


log = logging.getLogger("dichtat.voice")


@dataclass
class VoiceLine:
    line_id: int
    text: str
    language: str | None
    heard_at: float
    translated: str | None = None


class VoiceTranslator(QObject):
    """Điều khiển ba luồng. Giao diện chỉ nhận signal, không chạm vào luồng nền."""

    line_heard = Signal(int, str)  # id, chữ gốc
    line_translated = Signal(int, str)  # id, bản dịch
    notice = Signal(str, bool)  # nội dung, nghiêm trọng (True thì đã tự tắt hoặc cần xử lý)
    state_changed = Signal(str)  # "loading" | "listening" | "stopped"
    finished = Signal(str)  # luồng tự dừng vì lỗi, kèm lý do

    def __init__(
        self,
        source_factory: Callable[[], AudioSource],
        engine_factory: Callable[[], SttEngine],
        translator_factory: Callable[[str], Translator],
        db_factory: Callable[[], Database],
        segmenter_factory: Callable[[], UtteranceSegmenter] | None = None,
        captions_factory: Callable[[], CaptionReader] | None = None,
        min_call_s: float = 4.0,
        batch_max: int = 6,
        stale_s: float = 20.0,
        max_pending_audio: int = 3,
        clock: Callable[[], float] = time.monotonic,
        label: str = "Giọng nói",
    ) -> None:
        super().__init__()
        self.label = label  # tên chế độ trong nhật ký ("Giọng nói", "Clipboard")
        self._source_factory = source_factory
        self._engine_factory = engine_factory
        self._translator_factory = translator_factory
        self._db_factory = db_factory
        self._segmenter_factory = segmenter_factory or UtteranceSegmenter
        self._captions_factory = captions_factory or _default_captions_reader
        self._batch_max = batch_max
        self._stale_s = stale_s
        self._clock = clock
        self.gate = RateGate(min_interval_s=min_call_s)
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue(maxsize=max_pending_audio)
        self._pending: list[VoiceLine] = []
        self._pending_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._next_id = 1
        # Vài câu vừa nghe (chữ gốc), gửi kèm khi dịch để giữ xưng hô và mạch hội thoại.
        self._recent: deque[tuple[int, str]] = deque(maxlen=6)
        # Bản dịch của các câu đó: gửi kèm để model giữ đúng xưng hô, tên riêng đã dùng.
        self._recent_vi: dict[int, str] = {}
        self.ctx = TranslationContext()
        self.language: str | None = None
        self.stats = {
            "utterances": 0,
            "dropped_audio": 0,
            "lines": 0,
            "filtered": 0,
            "model_calls": 0,
            "translated": 0,
            "stale": 0,
        }

    # ----- điều khiển -----
    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads)

    def start(
        self,
        translator: str,
        ctx: TranslationContext,
        language: str | None,
        source: str = SOURCE_WHISPER,
    ) -> None:
        """language: mã Whisper ("en", "ja"...) hoặc None để tự nhận.

        source: SOURCE_WHISPER (thu tiếng loa, Whisper) hoặc SOURCE_CAPTIONS (Live Captions).
        """
        self.stop()
        self.ctx = ctx
        self.language = language
        self.gate.reset()
        self._stop = stop = threading.Event()
        self._wake = threading.Event()
        self._audio_q = queue.Queue(maxsize=self._audio_q.maxsize)
        with self._pending_lock:
            self._pending = []
        self.state_changed.emit("loading")
        engine_ready = threading.Event()
        hearing: list[threading.Thread]
        if source == SOURCE_TEXT:
            hearing = []
        elif source == SOURCE_CAPTIONS:
            try:
                from dichtat.engines.stt.live_captions import prepare_com

                prepare_com()  # phải ở luồng gọi start() (luồng giao diện), xem docstring
            except Exception:  # noqa: BLE001 - luồng đọc sẽ báo lỗi rõ hơn
                log.exception("Chuẩn bị COM cho Live Captions lỗi")
            hearing = [
                threading.Thread(
                    target=self._captions_loop, args=(stop,), name="voice-captions", daemon=True
                )
            ]
        else:
            hearing = [
                threading.Thread(
                    target=self._listen_loop,
                    args=(stop, engine_ready),
                    name="voice-listen",
                    daemon=True,
                ),
                threading.Thread(
                    target=self._stt_loop,
                    args=(stop, engine_ready),
                    name="voice-stt",
                    daemon=True,
                ),
            ]
        self._threads = [
            *hearing,
            threading.Thread(
                target=self._translate_loop,
                args=(translator, stop),
                name="voice-translate",
                daemon=True,
            ),
        ]
        for t in self._threads:
            t.start()
        if source == SOURCE_TEXT:
            self.state_changed.emit("listening")

    def add_text(self, text: str, language: str | None = None) -> bool:
        """Đưa một câu chữ vào hàng dịch (nguồn SOURCE_TEXT). False nếu đang tắt hoặc rỗng."""
        if not text.strip() or not self.running or self._stop.is_set():
            return False
        self._add_line(text, language)
        return True

    def set_context(self, ctx: TranslationContext) -> None:
        """Đổi hồ sơ game khi đang nghe (luồng dịch đọc ctx mỗi vòng)."""
        self.ctx = ctx

    def stop(self, join_s: float = 2.0) -> None:
        was_running = self.running
        self._stop.set()
        self._wake.set()
        deadline = time.monotonic() + join_s
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(max(0.0, deadline - time.monotonic()))
        self._threads = []
        if was_running:
            self.state_changed.emit("stopped")

    def _finish(self, stop: threading.Event, reason: str) -> None:
        """Một luồng gặp lỗi không gỡ được: dừng cả ba và báo lên giao diện."""
        if stop.is_set():
            return
        stop.set()
        self._wake.set()
        self.finished.emit(reason)
        self.state_changed.emit("stopped")

    # ----- luồng nghe -----
    def _listen_loop(self, stop: threading.Event, engine_ready: threading.Event) -> None:
        source: AudioSource | None = None
        try:
            segmenter = self._segmenter_factory()
            source = self._source_factory()
            source.start()
            # Chờ nạp xong model (lần đầu có thể phải tải về) rồi mới bắt đầu cắt câu,
            # để không dồn hàng chục câu cũ khi model sẵn sàng.
            while not engine_ready.wait(0.2):
                if stop.is_set():
                    return
                source.read(0.0)
            source.read(0.0)
            while not stop.is_set():
                audio = source.read(0.25)
                for utt in segmenter.feed(audio):
                    self._push_audio(utt)
            tail = segmenter.flush()
            if tail is not None and tail.size >= SAMPLE_RATE // 2:
                self._push_audio(tail)
        except Exception as e:  # noqa: BLE001
            log.exception("Luồng nghe lỗi")
            self._finish(stop, f"Không nghe được tiếng máy: {e}")
        finally:
            if source is not None:
                try:
                    source.stop()
                except Exception:  # noqa: BLE001
                    log.exception("Lỗi khi tắt nguồn âm thanh")

    def _push_audio(self, utt: np.ndarray) -> None:
        self.stats["utterances"] += 1
        while True:
            try:
                self._audio_q.put_nowait(utt)
                return
            except queue.Full:
                try:  # máy nhận giọng chậm hơn người nói: bỏ câu cũ nhất, giữ câu mới
                    self._audio_q.get_nowait()
                    self.stats["dropped_audio"] += 1
                except queue.Empty:
                    pass

    # ----- luồng nhận giọng -----
    def _stt_loop(self, stop: threading.Event, engine_ready: threading.Event) -> None:
        try:
            engine = self._engine_factory()
            load = getattr(engine, "load", None)
            if load is not None:
                load()
        except Exception as e:  # noqa: BLE001
            log.exception("Không nạp được bộ nhận giọng")
            self._finish(stop, str(e) if isinstance(e, SttError) else f"Lỗi bộ nhận giọng: {e}")
            return
        engine_ready.set()
        if stop.is_set():
            return
        self.state_changed.emit("listening")
        errors = 0
        while not stop.is_set():
            try:
                utt = self._audio_q.get(timeout=0.3)
            except queue.Empty:
                continue
            t0 = time.perf_counter()
            try:
                tr = engine.transcribe(utt, self.language)
                errors = 0
            except SttError as e:
                errors += 1
                log.warning("Nhận giọng lỗi: %s", e)
                if errors >= 3:
                    self._finish(stop, f"Bộ nhận giọng lỗi liên tục: {e}")
                    return
                continue
            ms = (time.perf_counter() - t0) * 1000
            if is_hallucination(tr):
                self.stats["filtered"] += 1
                log.info(
                    "Bỏ câu nghi bịa: %r (%.1f s, no_speech %.2f, logprob %.2f)",
                    tr.text,
                    tr.duration_s,
                    tr.no_speech_prob,
                    tr.avg_logprob,
                )
                continue
            log.info("Nghe %.1f s -> %r (%s, %.0f ms)", tr.duration_s, tr.text, tr.language, ms)
            self._add_line(tr.text, tr.language)

    def _add_line(self, text: str, language: str | None) -> None:
        """Câu vừa nghe được: hiện chữ gốc ngay, xếp hàng chờ dịch."""
        line = VoiceLine(self._next_id, text.strip(), language, self._clock())
        self._next_id += 1
        with self._pending_lock:
            self._recent.append((line.line_id, line.text))
        self.stats["lines"] += 1
        self.line_heard.emit(line.line_id, line.text)
        if language == "vi":  # đã là tiếng Việt thì không cần dịch
            self.line_translated.emit(line.line_id, line.text)
            return
        with self._pending_lock:
            self._pending.append(line)
        self._wake.set()

    # ----- nguồn nghe: Live Captions của Windows -----
    def _captions_loop(self, stop: threading.Event, poll_s: float = 0.1) -> None:
        from dichtat.engines.stt.live_captions import CaptionSentenceTracker

        reader: CaptionReader | None = None
        try:
            reader = self._captions_factory()
            reader.start()
            tracker = CaptionSentenceTracker()
            self.state_changed.emit("listening")
            while not stop.is_set():
                for sentence in tracker.feed(reader.read(), self._clock()):
                    log.info("Live Captions -> %r", sentence)
                    self._add_line(sentence, None)
                stop.wait(poll_s)
        except Exception as e:  # noqa: BLE001
            log.exception("Đọc Live Captions lỗi")
            self._finish(stop, str(e) or f"Lỗi Live Captions: {type(e).__name__}")
        finally:
            if reader is not None:
                try:
                    reader.stop()
                except Exception:  # noqa: BLE001
                    log.exception("Lỗi khi tắt Live Captions")

    # ----- luồng dịch -----
    def _translate_loop(self, translator: str, stop: threading.Event) -> None:
        try:
            service = TranslationService(
                self._translator_factory(translator), self._db_factory(), batch_size=self._batch_max
            )
        except Exception as e:  # noqa: BLE001
            log.exception("Không tạo được bộ dịch")
            self._finish(stop, f"Không tạo được bộ dịch: {e}")
            return
        timeout = 0.5
        while not stop.is_set():
            self._wake.wait(timeout)
            self._wake.clear()
            if stop.is_set():
                break
            try:
                timeout = self.translate_step(service, stop)
            except Exception as e:  # noqa: BLE001
                log.exception("%s: dịch lỗi", self.label)
                self.notice.emit(f"Lỗi dịch: {e}", False)
                timeout = 5.0

    def _remember(self, translations) -> None:  # noqa: ANN001
        with self._pending_lock:
            keep = {i for i, _ in self._recent}
            for t in translations:
                if t.region_id in keep:
                    self._recent_vi[t.region_id] = t.text
            for i in [i for i in self._recent_vi if i not in keep]:
                del self._recent_vi[i]

    def _take_pending(self) -> list[VoiceLine]:
        now = self._clock()
        with self._pending_lock:
            fresh = [ln for ln in self._pending if now - ln.heard_at <= self._stale_s]
            self.stats["stale"] += len(self._pending) - len(fresh)
            self._pending = fresh
            return list(fresh)

    def _done(self, line_ids: set[int]) -> None:
        with self._pending_lock:
            self._pending = [ln for ln in self._pending if ln.line_id not in line_ids]

    def translate_step(self, service: TranslationService, stop: threading.Event) -> float:
        """Một vòng dịch. Trả về số giây nên chờ trước vòng sau (nếu không bị đánh thức)."""
        lines = self._take_pending()
        if not lines:
            return 0.5
        segments = [Segment(ln.line_id, 1, ln.text, ContentKind.DIALOGUE) for ln in lines]
        first = min(ln.line_id for ln in lines)
        with self._pending_lock:
            recent = list(self._recent)
            recent_vi = dict(self._recent_vi)
        before = [
            f"{t} => {recent_vi[i]}" if i in recent_vi else t for i, t in recent if i < first
        ][-4:]
        ctx = replace(self.ctx, recent_lines=before) if before else self.ctx
        cached, misses = service.lookup(segments, ctx)
        self._remember(cached)
        for t in cached:
            self.line_translated.emit(t.region_id, t.text)
        done = {t.region_id for t in cached}
        # lookup bỏ qua đoạn rỗng sau chuẩn hóa: coi như xong để không lặp mãi
        done |= {s.region_id for s in segments} - done - {s.region_id for s in misses}
        self._done(done)
        if not misses:
            return 0.5
        wait = self.gate.wait_time(self._clock())
        if math.isinf(wait):
            self._done({s.region_id for s in misses})  # bộ dịch bị chặn: chỉ hiện chữ gốc
            return 1.0
        if wait > 0:
            return min(1.0, wait)
        batch = misses[: self._batch_max]
        self.gate.on_call(self._clock())
        self.stats["model_calls"] += 1
        t0 = time.perf_counter()
        try:
            results = service.translate(batch, ctx)
        except TranslationError as e:
            delay = self.gate.on_error(self._clock(), e)
            log.warning("%s: dịch lỗi: %s (đợi %s s)", self.label, e, delay)
            if not stop.is_set():
                self.notice.emit(str(e), math.isinf(delay) or self.gate.failures >= 3)
            return 1.0
        self.gate.on_success()
        self._remember(results)
        for t in results:
            self.line_translated.emit(t.region_id, t.text)
        self.stats["translated"] += len(results)
        # Câu model bỏ sót cũng thôi chờ: phụ đề trễ thì vô ích.
        self._done({s.region_id for s in batch})
        log.info(
            "%s: gửi %d câu, nhận %d, %.0f ms",
            self.label,
            len(batch),
            len(results),
            (time.perf_counter() - t0) * 1000,
        )
        return 0.05 if len(misses) > len(batch) else 0.5
