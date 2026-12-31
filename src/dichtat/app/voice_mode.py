"""Dịch giọng nói: nghe tiếng máy đang phát (game, video), chuyển thành chữ, dịch, hiện phụ đề.

Ba luồng nền, nối với nhau bằng hàng đợi:
- Luồng nghe: đọc âm thanh từ loa (loopback) -> VAD cắt thành từng câu.
- Luồng nhận giọng: Whisper chuyển câu thành chữ -> lọc câu "ảo" -> hiện chữ gốc ngay.
- Luồng dịch: tra cache trước, phần còn lại gom nhiều câu vào MỘT lượt gọi model, giãn nhịp
  bằng RateGate như chế độ dịch cả cửa sổ (không vượt giới hạn miễn phí của Gemini).

Nguồn chữ (SOURCE_TEXT, chế độ dịch clipboard): không có luồng nghe, chữ được đưa vào bằng
`add_text()` từ luồng giao diện, phần dịch và phụ đề dùng chung.

Phụ đề chỉ có ích khi kịp lúc: câu nào chờ quá `stale_s` mà chưa dịch được thì bỏ.

Nghe hội thoại dài (24/12): Whisper tốn gần như nhau cho câu 1 s hay 8 s (laptop 3,3-4,6 s),
nên khi người nói nhanh hơn máy nghe, các câu đang chờ được gộp vào một lượt nhận thay vì
bỏ câu cũ như trước. Loa ngừng phát (WASAPI không gửi mẫu nào) thì coi như im lặng để chốt
câu đang dở; lâu không có tiếng thì mở lại loa mặc định (đã cắm tai nghe, đổi loa).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np
from PySide6.QtCore import QObject, Signal

from dichtat.app.window_mode import RateGate
from dichtat.context.address import AddressBook
from dichtat.context.disfluency import clean_speech
from dichtat.context.heard_names import HeardNames
from dichtat.context.heard_names_cjk import HeardHanNames, HeardKanaNames
from dichtat.context.live_text import LiveText
from dichtat.context.unfinished import MAX_GAP_S, fits, join_pieces, unfinished
from dichtat.core.models import Address, ContentKind, Segment, Translation, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.audio.capture import AudioSource
from dichtat.engines.audio.speaker import SpeakerId
from dichtat.engines.audio.vad import SAMPLE_RATE, UtteranceSegmenter
from dichtat.engines.stt.base import (
    SttEngine,
    SttError,
    clean_transcript,
)
from dichtat.engines.stt.spoken import SpokenLanguage
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.storage.db import Database

SOURCE_WHISPER = "whisper"  # thu tiếng loa + Whisper chạy trên máy
SOURCE_CAPTIONS = "livecaptions"  # đọc chữ từ Live Captions của Windows 11
SOURCE_TEXT = "text"  # chữ đưa vào bằng add_text() (chép từ game, công cụ móc chữ)

SILENCE_FILL_S = 0.3  # loa không gửi mẫu nào quá lâu chừng này: bơm im lặng cho VAD
SOUND_FLOOR = 1e-4  # mẫu nhỏ hơn mức này coi là im lặng (loa vẫn gửi mẫu toàn số 0)
REOPEN_AFTER_S = (4.0, 8.0, 16.0, 30.0)  # im lặng bấy lâu thì mở lại loa mặc định, lùi dần
DRAFT_WAITING = 8  # câu chờ dịch nháp nhiều hơn chừng này (đang tải model) thì bỏ câu cũ
# Dịch dần câu đang nói: nghe lại phần đã nói mỗi chừng này giây. Máy nghe chậm thì thưa ra, để lúc
# nghe thử không quá một phần ba thời gian; chậm quá LIVE_MAX_S một lượt (Whisper trên CPU) thì
# thôi, vì câu trọn sẽ phải đợi lượt nghe thử xong.
LIVE_STEP_S = 1.0
# Nghe thử thấy dấu hết câu thì chốt câu ngay ở đó: câu dài từ SENTENCE_MIN_S, và sau dấu đã nghe
# thêm SENTENCE_REST_S (dấu ở sát cuối là do máy tự đặt).
SENTENCE_MIN_S = 2.0
SENTENCE_REST_S = 0.6
LIVE_LOAD = 3.0
LIVE_MAX_S = 0.8
# Bản nháp câu đang nói dở chỉ khác bản đang hiện ở các từ đệm này thì giữ bản đang hiện: laptop
# 25/12, "chuyển đến thành phố năm ngoái" <-> "... vào năm ngoái" đổi qua lại ba lần trong 2-3 s.
LIVE_FILLERS = frozenset("đã vào thì là rằng mà cái những các".split())
# Câu nghe trước câu đang dịch quá chừng này giây thì không gửi kèm làm ngữ cảnh nữa: thường
# đã sang cảnh khác, video khác, người nói khác (ý tưởng từ TA-LiveSub, MIT).
CONTEXT_MAX_AGE_S = 45.0
ANSWER_MAX_S = 12.0  # câu đáp cụt ("I have.") chỉ ghép với câu nghe cách đó không quá chừng này
# Bộ sửa tên riêng nghe sai của từng tiếng. Tiếng Hàn nghe tên gần như luôn đúng nên không cần.
NAME_FIXERS: dict[str, Callable[[Iterable[str]], NameFixer]] = {
    "en": HeardNames,
    "ja": HeardKanaNames,
    "zh": HeardHanNames,
}
ADDRESS_WAIT = 3  # hoãn hỏi cách xưng hô tối đa chừng này vòng dịch khi đang có câu chờ


class NameFixer(Protocol):
    def fix(self, text: str) -> str: ...


class CaptionReader(Protocol):
    name: str

    def start(self) -> None: ...
    def read(self) -> str: ...
    def stop(self) -> None: ...


def _default_captions_reader() -> CaptionReader:
    from dichtat.engines.stt.live_captions import LiveCaptionsReader

    return LiveCaptionsReader()


log = logging.getLogger("dichtat.voice")


def _live_words(text: str) -> list[str]:
    """Các từ của bản nháp câu đang nói, bỏ dấu câu và từ đệm (LIVE_FILLERS)."""
    words = (w.strip(".,;:!?\"'“”") for w in text.lower().split())
    return [w for w in words if w and w not in LIVE_FILLERS]


@dataclass
class VoiceLine:
    line_id: int
    text: str
    language: str | None
    heard_at: float
    translated: str | None = None
    speaker: int | None = None  # số của người nói (nhận ra bằng giọng), None = không biết
    # `text` là cả câu khi câu bị cắt thành mẩu rồi nối lại; `fresh` là phần chưa ghi vào
    # AddressBook, `parts` là chữ của từng mẩu.
    fresh: str = ""
    parts: tuple[str, ...] = ()

    @property
    def pieces(self) -> int:
        return max(1, len(self.parts))


class VoiceTranslator(QObject):
    """Điều khiển ba luồng. Giao diện chỉ nhận signal, không chạm vào luồng nền."""

    line_heard = Signal(int, str)  # id, chữ gốc
    line_joined = Signal(int, int, str)  # id, id câu trước mà nó nói tiếp, chữ gốc cả câu
    line_translated = Signal(int, str)  # id, bản dịch
    line_drafted = Signal(int, str)  # id, bản dịch nháp (bộ dịch nhanh), bản dịch thật tới sau
    # Câu đang nói dở: phần chữ gốc đã chắc, bản nháp của nó. Hai chuỗi rỗng: bỏ câu đó đi.
    line_live = Signal(str, str)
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
        max_pending_audio: int = 24,
        clock: Callable[[], float] = time.monotonic,
        label: str = "Giọng nói",
        speaker_id: SpeakerId | None = None,
        draft_factory: Callable[[str], Translator | None] | None = None,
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
        # Nhận ra ai đang nói để xưng hô đúng vai; None = không dùng.
        self._speaker_id = speaker_id
        self.speakers_on = True  # tắt trong Cài đặt thì giao diện đặt False trước start()
        # Bộ dịch nhanh theo tiếng nguồn cho bản nháp, hiện trong lúc chờ bộ dịch chính.
        self._draft_factory = draft_factory
        self.drafts_on = True  # tắt trong Cài đặt thì giao diện đặt False trước start()
        self.live_on = True  # dịch dần câu đang nói; chỉ chạy khi có bản nháp
        self._live_audio: tuple[int, np.ndarray] | None = None  # (số của câu, phần đã nói)
        self._live_draft: tuple[int, str, str | None] | None = None  # (số của câu, chữ, tiếng)
        self._sentence_end: tuple[int, float] | None = None  # (số của câu, giây hết một câu)
        self._utterance = 0  # số của câu đang nói, tăng khi bộ cắt câu trả ra một câu
        self._live_at = 0.0  # lượt nghe thử gần nhất: câu đã dài bấy nhiêu giây
        self._live_text = (0, LiveText())
        self._live_shown = False
        self._live_last = ""  # bản nháp câu đang nói đang hiện
        self._hear_s: float | None = None  # lượt nhận giọng gần nhất mất bao lâu cho một câu
        self._drafters: dict[str, Translator] = {}
        self._to_draft: deque[VoiceLine] = deque(maxlen=DRAFT_WAITING)
        self._draft_wake = threading.Event()
        self._asks_address = False  # bộ dịch đang dùng hỏi được cách xưng hô
        self._address = AddressBook()
        self._address_seen = 0  # id câu cuối đã ghi vào self._address
        self._address_wait = 0  # số vòng dịch đã hoãn câu hỏi vì còn câu chờ dịch
        # Câu âm thanh chờ nhận giọng: (lúc cắt xong, âm thanh, số giây lặng sau câu trước). Không
        # dùng queue.Queue vì cần lấy nhiều câu một lượt và xem tổng độ dài trước khi lấy.
        self._max_pending_audio = max(1, max_pending_audio)
        self._audio: deque[tuple[float, np.ndarray, float | None, bool]] = deque()
        self._batch_gaps: list[float | None] = []  # của lượt _next_batch vừa trả
        self._batch_shorts: list[bool] = []  # tiếng rất ngắn, chỉ tin khi máy nghe chắc
        self._last_line: VoiceLine | None = None  # câu vừa nghe, để nối mẩu kế tiếp vào
        self._audio_cv = threading.Condition()
        self._last_drop_log = 0.0
        self._spoken = SpokenLanguage()  # đang nghe tiếng gì khi để "tự nhận"
        self._pending: list[VoiceLine] = []
        self._pending_lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._next_id = 1
        # Vài câu vừa nghe (chữ gốc), gửi kèm khi dịch để giữ xưng hô và mạch hội thoại.
        self._recent: deque[tuple[int, str, float]] = deque(maxlen=6)  # (id, chữ, lúc nghe)
        # Bản dịch của các câu đó: gửi kèm để model giữ đúng xưng hô, tên riêng đã dùng.
        self._recent_vi: dict[int, str] = {}
        self.ctx = TranslationContext()
        # Tên trong từ điển đang dùng, đã đổi ra cách đọc (luồng nhận giọng).
        self._heard_names: tuple[str, dict[str, str], NameFixer] | None = None
        self.language: str | None = None
        self.stats = {
            "utterances": 0,
            "dropped_audio": 0,
            "stt_calls": 0,
            "reopened": 0,
            "lines": 0,
            "filtered": 0,
            "model_calls": 0,
            "translated": 0,
            "stale": 0,
            "address_asked": 0,
            "joined": 0,
            "drafts": 0,
            "live_heard": 0,
            "live_drafts": 0,
            "sentence_cuts": 0,
            "names_fixed": 0,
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
        self._draft_wake = threading.Event()
        self._to_draft.clear()
        with self._audio_cv:
            self._audio.clear()
            self._live_audio = self._live_draft = None
            self._utterance += 1
        self._live_shown = False
        self._live_at = 0.0
        self._hear_s = None
        self._spoken = SpokenLanguage(language)
        self._last_line = None
        self._asks_address = False
        self._address = AddressBook()
        self._address_wait = 0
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
        if self._draft_factory is not None and self.drafts_on:
            self._threads.append(
                threading.Thread(
                    target=self._draft_loop,
                    args=(stop, self._draft_wake),
                    name="voice-draft",
                    daemon=True,
                )
            )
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

    def new_topic(self) -> None:
        """Đã sang video khác: câu của video trước không còn là ngữ cảnh."""
        with self._pending_lock:
            self._recent.clear()
            self._recent_vi.clear()
        self._last_line = None
        self._address, self._address_wait = AddressBook(), 0  # người nói cũng là người khác

    def stop(self, join_s: float = 2.0) -> None:
        was_running = self.running
        self._stop.set()
        self._wake.set()
        self._draft_wake.set()
        with self._audio_cv:
            self._audio_cv.notify_all()
        deadline = time.monotonic() + join_s
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(max(0.0, deadline - time.monotonic()))
        self._threads = []
        if was_running:
            s = self.stats
            log.info(
                "%s tắt: nghe %d câu (%d lượt nhận, bỏ %d vì máy chậm, %d nghi bịa), "
                "dịch %d, %d quá hạn, mở lại loa %d lần",
                self.label,
                s["lines"],
                s["stt_calls"],
                s["dropped_audio"],
                s["filtered"],
                s["translated"],
                s["stale"],
                s["reopened"],
            )
            self.state_changed.emit("stopped")

    def _finish(self, stop: threading.Event, reason: str) -> None:
        """Một luồng gặp lỗi không gỡ được: dừng cả ba và báo lên giao diện."""
        if stop.is_set():
            return
        stop.set()
        self._wake.set()
        with self._audio_cv:
            self._audio_cv.notify_all()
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
            reopen = getattr(source, "restart", None)
            now = time.monotonic()
            last_audio = last_sound = last_reopen = now
            idle_step = 0
            while not stop.is_set():
                audio = source.read(0.25)
                now = time.monotonic()
                if audio.size:
                    last_audio = now
                    if float(np.max(np.abs(audio))) > SOUND_FLOOR:
                        last_sound = now
                        idle_step = 0
                elif getattr(segmenter, "active", False) and now - last_audio >= SILENCE_FILL_S:
                    # Loa ngừng phát thì WASAPI không gửi mẫu nào: không bơm im lặng thì câu
                    # đang dở cứ treo tới khi có tiếng lại.
                    gap = min(now - last_audio, 1.0)
                    audio = np.zeros(int(gap * SAMPLE_RATE), dtype=np.float32)
                    last_audio = now
                done = segmenter.feed(audio)
                gaps = getattr(segmenter, "gaps", None) or [None] * len(done)
                shorts = getattr(segmenter, "shorts", None) or [False] * len(done)
                for utt, quiet, short in zip(done, gaps, shorts, strict=True):
                    self._push_audio(utt, quiet, short)
                self._cut_sentence(segmenter)
                self._offer_live(segmenter)
                if reopen is None or getattr(segmenter, "active", False):
                    continue
                wait = REOPEN_AFTER_S[min(idle_step, len(REOPEN_AFTER_S) - 1)]
                if now - max(last_sound, last_reopen) >= wait:
                    last_reopen = now
                    idle_step += 1
                    self._reopen_source(source, reopen)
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

    def _reopen_source(self, source: AudioSource, reopen: Callable[[], None]) -> None:
        """Lâu không có tiếng: mở lại loa mặc định. Đã cắm tai nghe hay đổi loa thì từ giờ
        nghe loa mới; mở không được (loa vừa rút) thì để lượt sau thử lại, không tắt nghe."""
        before = getattr(source, "name", "")
        try:
            reopen()
        except Exception as e:  # noqa: BLE001
            log.warning("Mở lại loa lỗi (%s), sẽ thử lại", e)
            return
        self.stats["reopened"] += 1
        after = getattr(source, "name", "")
        if after != before:
            log.info("Loa mặc định đổi: '%s' -> '%s'", before, after)
            self.notice.emit(f"Đang nghe loa: {after}", False)

    def _offer_live(self, segmenter: UtteranceSegmenter) -> None:
        """Câu đang nói đã dài thêm: đưa phần đã nói cho luồng nhận giọng nghe thử."""
        if not self.live_on or not self.drafts_on or self._draft_factory is None:
            return
        if self._hear_s is None or self._hear_s > LIVE_MAX_S:
            return  # chưa biết máy nghe nhanh chậm ra sao, hoặc quá chậm
        length = getattr(segmenter, "seconds", 0.0)
        if length - self._live_at < max(LIVE_STEP_S, LIVE_LOAD * self._hear_s):
            return
        audio = segmenter.so_far()
        if audio is None:
            return
        self._live_at = length
        with self._audio_cv:
            if not self._audio:  # còn câu trọn đang chờ thì khỏi nghe thử
                self._live_audio = (self._utterance, audio)
                self._audio_cv.notify()

    def _cut_sentence(self, segmenter: UtteranceSegmenter) -> None:
        """Người nói liền mạch vừa xong một câu: chốt câu đó, không đợi khoảng lặng hay trần 8 s
        (ý tưởng của bilingual-subtitle-app và kumosub, MIT, viết lại)."""
        found, self._sentence_end = self._sentence_end, None
        if found is None or found[0] != self._utterance:
            return
        done = segmenter.cut_at(found[1])
        if done is None:
            return
        self.stats["sentence_cuts"] += 1
        for quiet, short in zip(segmenter.gaps, segmenter.shorts, strict=True):
            self._push_audio(done, quiet, short)

    def _hear_live(self, engine: SttEngine, limits: object) -> None:
        """Nghe thử câu đang nói, phần nào đã chắc thì chuyển cho luồng dịch nháp."""
        with self._audio_cv:
            job, self._live_audio = self._live_audio, None
        if job is None or job[0] != self._utterance:
            return
        number, audio = job
        t0 = time.perf_counter()
        try:
            raw, _ = self._spoken.hear(engine, [audio])[0]
        except SttError as e:  # câu trọn vẫn được nghe sau, lỗi ở đó mới tính
            log.warning("Nghe thử câu đang nói lỗi: %s", e)
            return
        self._hear_s = time.perf_counter() - t0
        self.stats["live_heard"] += 1
        tr = clean_transcript(raw, limits)
        if tr is None or tr.language == "vi":
            return
        length = audio.size / SAMPLE_RATE
        ends = [s for s in tr.sentence_ends if SENTENCE_MIN_S <= s <= length - SENTENCE_REST_S]
        if ends:
            self._sentence_end = (number, ends[-1])
        if self._live_text[0] != number:
            self._live_text = (number, LiveText())
        text = self._live_text[1].feed(self._as_meant(tr.text, tr.language), tr.language)
        if text is not None:
            self._live_draft = (number, text, tr.language)
            self._draft_wake.set()

    def _drop_live(self) -> None:
        if self._live_shown:
            self._live_shown = False
            self.line_live.emit("", "")

    def _push_audio(self, utt: np.ndarray, gap: float | None = None, short: bool = False) -> None:
        self.stats["utterances"] += 1
        dropped = 0
        with self._audio_cv:
            self._audio.append((time.monotonic(), utt, gap, short))
            self._utterance += 1  # từ đây phần nghe thử của câu này thành cũ
            self._live_audio = self._live_draft = None
            self._live_at = 0.0
            # Câu được gộp khi nhận, nên chỉ bỏ khi dồn quá nhiều (máy treo, model đang nạp).
            while len(self._audio) > self._max_pending_audio:
                self._drop_oldest()
                dropped += 1
            self._audio_cv.notify()
        if dropped:
            self._note_dropped(dropped)

    def _drop_oldest(self) -> None:
        """Bỏ câu chờ lâu nhất (đang giữ _audio_cv). Câu sau nó không còn nối vào đâu."""
        self._audio.popleft()
        if self._audio:
            at, utt, _, short = self._audio[0]
            self._audio[0] = (at, utt, None, short)

    def _note_dropped(self, n: int) -> None:
        self.stats["dropped_audio"] += n
        now = time.monotonic()
        if now - self._last_drop_log >= 10.0:
            self._last_drop_log = now
            log.warning(
                "%s: máy nghe chậm, đã bỏ tổng cộng %d câu", self.label, self.stats["dropped_audio"]
            )

    def _next_batch(self, stop: threading.Event, max_s: float) -> list[np.ndarray]:
        """Đợi câu kế tiếp rồi lấy luôn các câu đang chờ sau nó, tổng tối đa `max_s` giây
        (`max_s` = 0: từng câu một). Câu chờ quá `stale_s` thì bỏ: phụ đề trễ vậy là vô ích."""
        from dichtat.engines.stt.whisper import BATCH_GAP_S

        with self._audio_cv:
            if not self._audio and self._live_audio is None and not stop.is_set():
                self._audio_cv.wait(0.3)
            if not self._audio or stop.is_set():
                return []
            now = time.monotonic()
            old = 0
            while self._audio and now - self._audio[0][0] > self._stale_s:
                self._drop_oldest()
                old += 1
            batch: list[np.ndarray] = []
            self._batch_gaps, self._batch_shorts = [], []
            total = 0.0
            while self._audio:
                size = self._audio[0][1].size / SAMPLE_RATE
                extra = size + (BATCH_GAP_S if batch else 0.0)
                if batch and total + extra > max_s:
                    break
                _, utt, gap, short = self._audio.popleft()
                batch.append(utt)
                self._batch_gaps.append(gap)
                self._batch_shorts.append(short)
                total += extra
        if old:
            self._note_dropped(old)
        return batch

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
        skipped: float | None = None  # số giây từ câu trước tới hết tiếng động ngắn vừa bỏ
        max_s = (
            float(getattr(engine, "max_batch_s", 0.0))
            if hasattr(engine, "transcribe_many")
            else 0.0
        )
        limits = getattr(engine, "filter_limits", None)  # mỗi bộ nhận giọng một thang điểm
        refine = getattr(engine, "refine", None)  # đọc lại câu đã nói xong bằng model tốt hơn
        while not stop.is_set():
            batch = self._next_batch(stop, max_s)
            if not batch:
                self._hear_live(engine, limits)
                continue
            gaps = self._batch_gaps
            shorts = self._batch_shorts
            if any(shorts) and not getattr(limits, "sure_replies", False):
                # Bộ nhận giọng này không đủ chắc để tin một tiếng rất ngắn: coi là tiếng động.
                kept = [i for i, short in enumerate(shorts) if not short]
                if not kept:
                    continue
                batch, gaps = [batch[i] for i in kept], [gaps[i] for i in kept]
                shorts = [False] * len(kept)
            if self._speaker_id is not None and self._asks_address:
                parts = [self._speaker_id.split(audio) for audio in batch]
                batch = [part for split in parts for part in split]
                # Phần cắt thêm là lời người khác: không nối vào phần trước.
                gaps = [
                    gap if i == 0 else None
                    for split, gap in zip(parts, gaps, strict=True)
                    for i in range(len(split))
                ]
                shorts = [short for split, short in zip(parts, shorts, strict=True) for _ in split]
            t0 = time.perf_counter()
            try:
                results = self._spoken.hear(engine, batch)
                if refine is not None:
                    results = [
                        (raw if short else refine(raw, audio), heard_s)
                        for (raw, heard_s), audio, short in zip(results, batch, shorts, strict=True)
                    ]
                errors = 0
            except SttError as e:
                errors += 1
                log.warning("Nhận giọng lỗi: %s", e)
                if errors >= 3:
                    self._finish(stop, f"Bộ nhận giọng lỗi liên tục: {e}")
                    return
                continue
            self.stats["stt_calls"] += 1
            ms = (time.perf_counter() - t0) * 1000
            self._hear_s = ms / 1000 / len(batch)
            if len(batch) > 1:
                log.info(
                    "Nhận %d câu một lượt (%.1f s âm thanh, %.0f ms)",
                    len(batch),
                    sum(a.size for a in batch) / SAMPLE_RATE,
                    ms,
                )
            noted = False
            for (raw, heard_s), audio, gap, short in zip(results, batch, gaps, shorts, strict=True):
                if skipped is not None:  # bỏ một tiếng động ngắn ở giữa: tính cả vào khoảng lặng
                    gap = None if gap is None or skipped < 0 else gap + skipped
                    skipped = None
                tr = clean_transcript(raw, limits, short)
                if tr is None and short:
                    skipped = -1.0 if gap is None else gap + audio.size / SAMPLE_RATE
                    log.debug("Bỏ tiếng động ngắn: %r (logprob %.2f)", raw.text, raw.avg_logprob)
                    continue
                if tr is None:
                    self.stats["filtered"] += 1
                    self._drop_live()
                    self._last_line = None  # mất một mẩu ở giữa: câu sau không nối qua được
                    log.info(
                        "Bỏ câu nghi bịa: %r (%.1f s, no_speech %.2f, logprob %.2f)",
                        raw.text[:120],
                        raw.duration_s,
                        raw.no_speech_prob,
                        raw.avg_logprob,
                    )
                    continue
                if tr.text != raw.text:
                    log.info("Cắt đoạn lặp: %r -> %r", raw.text[:120], tr.text)
                log.info("Nghe %.1f s -> %r (%s, %.0f ms)", tr.duration_s, tr.text, tr.language, ms)
                if not noted:  # bộ gộp câu chỉ nhận ngôn ngữ một lần cho cả lượt: một phiếu
                    noted = hasattr(engine, "transcribe_many")
                    if self._spoken.note(engine, tr, heard_s):
                        log.info("%s: đang nghe tiếng '%s'", self.label, tr.language)
                text = self._as_meant(tr.text, tr.language)
                self._add_line(text, tr.language, self._who(audio), gap)

    def _as_meant(self, text: str, language: str | None) -> str:
        """Lời nói đem dịch: bỏ chỗ nói lắp, ngập ngừng, rồi viết lại đúng tên."""
        clean = clean_speech(text, language)
        if clean != text:
            log.info("Bỏ chỗ ngập ngừng: %r -> %r", text, clean)
        return self._right_names(clean, language)

    def _right_names(self, text: str, language: str | None) -> str:
        """Viết lại đúng tên trong từ điển hồ sơ mà bộ nhận giọng nghe sai (Anh, Nhật, Trung)."""
        glossary = self.ctx.glossary
        if language not in NAME_FIXERS or not glossary:
            return text
        if self._heard_names is None or self._heard_names[:2] != (language, glossary):
            self._heard_names = (language, dict(glossary), NAME_FIXERS[language](glossary))
        fixed = self._heard_names[2].fix(text)
        if fixed != text:
            self.stats["names_fixed"] += 1
            log.info("Sửa tên nghe sai: %r -> %r", text, fixed)
        return fixed

    def _who(self, audio: np.ndarray) -> int | None:
        """Người nói câu này. Chỉ tính khi bộ dịch đang dùng hỏi được cách xưng hô (model trên
        máy), không thì tốn CPU vô ích."""
        if self._speaker_id is None or not self._asks_address:
            return None
        return self._speaker_id(audio)

    def _continues(
        self, text: str, language: str | None, speaker: int | None, gap: float | None
    ) -> bool:
        """`text` là phần tiếp của câu vừa nghe: bộ cắt câu cắt ép giữa lời, hay chỉ lặng một chút
        mà câu trước còn dở. Khác người nói thì không."""
        last = self._last_line
        if last is None or gap is None or gap > MAX_GAP_S or last.language != language:
            return False
        forced = gap == 0.0
        if last.speaker != speaker and not (forced and None in (last.speaker, speaker)):
            return False
        if not forced and not unfinished(last.text, text, language):
            return False
        return fits(join_pieces(last.text, text, language), last.pieces + 1)

    def _add_line(
        self,
        text: str,
        language: str | None,
        speaker: int | None = None,
        gap: float | None = None,
    ) -> None:
        """Câu vừa nghe được: hiện chữ gốc ngay, xếp hàng chờ dịch. `gap`: số giây lặng giữa nó và
        câu trước, None khi không biết. Câu nói tiếp câu trước thì dịch lại cả câu đã nối."""
        text = text.strip()
        line = VoiceLine(self._next_id, text, language, self._clock(), speaker=speaker, fresh=text)
        line.parts = (text,)
        self._next_id += 1
        before = self._last_line if self._continues(text, language, speaker, gap) else None
        self._last_line = line
        if before is not None:
            line.text = join_pieces(before.text, text, language)
            line.parts = before.parts + (text,)
            line.speaker = before.speaker if speaker is None else speaker
            self.stats["joined"] += 1
        with self._pending_lock:
            if before is not None:
                waiting = [ln for ln in self._pending if ln.line_id == before.line_id]
                if waiting:  # mẩu trước chưa kịp dịch: chỉ dịch cả câu
                    self._pending.remove(waiting[0])
                    if before.line_id > self._address_seen:
                        line.fresh = join_pieces(before.fresh, text, language)
                if self._recent and self._recent[-1][0] == before.line_id:
                    self._recent.pop()
            self._recent.append((line.line_id, line.text, line.heard_at))
        self.stats["lines"] += 1
        self._live_shown = False  # phụ đề thay câu đang nói bằng câu này
        self.line_heard.emit(line.line_id, text)
        if before is not None:
            self.line_joined.emit(line.line_id, before.line_id, line.text)
        if language == "vi":  # đã là tiếng Việt thì không cần dịch
            self.line_translated.emit(line.line_id, line.text)
            return
        with self._pending_lock:
            self._pending.append(line)
        self._wake.set()
        self._to_draft.append(line)
        self._draft_wake.set()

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

    # ----- luồng dịch nháp -----
    def _draft_loop(self, stop: threading.Event, wake: threading.Event) -> None:
        """Câu vừa nghe có bản nháp ngay, không đợi lượt gọi bộ dịch chính (một đến vài giây; hết
        hạn mức thì không có). Bộ dịch nháp lỗi thì chỉ tắt bản nháp của tiếng đó."""
        services: dict[str, TranslationService | None] = {}
        while not stop.is_set():
            wake.wait(0.5)
            wake.clear()
            while not stop.is_set():
                if self._to_draft:
                    self.draft_step(services, stop)
                elif self._live_draft is not None:
                    self.live_step(services, stop)
                else:
                    break

    def draft_step(
        self, services: dict[str, TranslationService | None], stop: threading.Event
    ) -> None:
        """Dịch nháp câu chờ lâu nhất. `services`: bộ dịch nháp theo tiếng, None = không có."""
        line = self._to_draft.popleft()
        lang = line.language or self.language or self.ctx.source_lang
        try:
            service = self._draft_service(services, lang)
            if service is None or self._clock() - line.heard_at > self._stale_s:
                return
            found = service.translate(
                [Segment(line.line_id, 1, line.text, ContentKind.DIALOGUE)], self.ctx
            )
        except Exception as e:  # noqa: BLE001 - lỗi bản nháp không được làm hỏng dịch chính
            log.warning("%s: bộ dịch nháp lỗi, tắt bản nháp tiếng %s: %s", self.label, lang, e)
            services[lang] = None
            return
        for t in found:
            if not stop.is_set():
                self.stats["drafts"] += 1
                self.line_drafted.emit(t.region_id, t.text)

    def _draft_service(
        self, services: dict[str, TranslationService | None], lang: str
    ) -> TranslationService | None:
        if lang not in services:
            services[lang] = None
            drafter = self._draft_factory(lang)
            if drafter is not None:
                self._drafters[lang] = drafter
                services[lang] = TranslationService(drafter, self._db_factory(), batch_size=1)
        return services[lang]

    def live_step(
        self, services: dict[str, TranslationService | None], stop: threading.Event
    ) -> None:
        """Dịch nháp phần đã chắc của câu đang nói. Gọi thẳng bộ dịch: nửa câu không ghi vào bộ
        nhớ dịch."""
        job, self._live_draft = self._live_draft, None
        if job is None:
            return
        number, text, said = job
        lang = said or self.language or self.ctx.source_lang
        try:
            service = self._draft_service(services, lang)
            if service is None:
                return
            part = Segment(0, 1, text, ContentKind.DIALOGUE)
            # Tên app đã nhớ đi kèm như ở câu trọn, để nửa câu và cả câu viết tên giống nhau.
            ctx = service._with_known_names([part], self.ctx)
            found = self._drafters[lang].translate([part], ctx).get(0, "")
        except Exception as e:  # noqa: BLE001 - như draft_step
            log.warning("%s: bộ dịch nháp lỗi, tắt bản nháp tiếng %s: %s", self.label, lang, e)
            services[lang] = None
            return
        found = found.strip().rstrip(".,;:。、")
        if not found or number != self._utterance or stop.is_set():
            return
        if self._live_shown and _live_words(found) == _live_words(self._live_last):
            return  # chỉ đổi từ đệm: đổi chữ đang đọc mà không thêm nghĩa
        self.stats["live_drafts"] += 1
        self._live_shown, self._live_last = True, found
        self.line_live.emit(text, found)

    # ----- luồng dịch -----
    def _translate_loop(self, translator: str, stop: threading.Event) -> None:
        try:
            engine = self._translator_factory(translator)
            service = TranslationService(engine, self._db_factory(), batch_size=self._batch_max)
        except Exception as e:  # noqa: BLE001
            log.exception("Không tạo được bộ dịch")
            self._finish(stop, f"Không tạo được bộ dịch: {e}")
            return
        find = getattr(engine, "find_address", None)
        self._asks_address = (
            self._speaker_id is not None
            and self.speakers_on
            and find is not None
            and self.ctx.target_lang == "vi"
        )
        if self._asks_address:
            self._speaker_id.start()
        timeout = 0.5
        while not stop.is_set():
            self._wake.wait(timeout)
            self._wake.clear()
            if stop.is_set():
                break
            try:
                timeout = self.translate_step(service, stop)
                if self._asks_address and not stop.is_set():
                    self.ask_address(find)
            except Exception as e:  # noqa: BLE001
                log.exception("%s: dịch lỗi", self.label)
                self.notice.emit(f"Lỗi dịch: {e}", False)
                timeout = 5.0

    def _remember(self, translations) -> None:  # noqa: ANN001
        with self._pending_lock:
            keep = {i for i, _, _ in self._recent}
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

    def ask_address(self, find: Callable[..., tuple[Address, Address] | None]) -> bool:
        """Đủ câu của hai người thì hỏi model cách xưng hô, lúc không còn câu chờ dịch; người ta nói
        liên tục thì hoãn tối đa ADDRESS_WAIT vòng rồi vẫn hỏi. True nếu đã hỏi."""
        asked = self._address.question(self._clock())
        if asked is None:
            self._address_wait = 0
            return False
        with self._pending_lock:
            busy = bool(self._pending)
        if busy and self._address_wait < ADDRESS_WAIT:
            self._address_wait += 1
            return False
        self._address_wait = 0
        pair, lines = asked
        found = find(lines)
        self.stats["address_asked"] += 1
        if self._address.answer(pair, found) and found is not None:
            log.info(
                "%s: người %d %s; người %d %s",
                self.label,
                pair[0],
                found[0].note(),
                pair[1],
                found[1].note(),
            )
        return True

    def _translate_parts(
        self, service: TranslationService, line: VoiceLine, ctx: TranslationContext
    ) -> None:
        """Model bỏ sót câu đã nối: các mẩu trước đã rút khỏi hàng chờ nên sẽ không có bản dịch nào.
        Dịch từng mẩu rồi ghép lại, thà rời rạc còn hơn mất cả câu."""
        speaker = self._address.of(line.speaker, line.heard_at)
        parts = [
            Segment(i, 1, part, ContentKind.DIALOGUE, speaker=speaker)
            for i, part in enumerate(line.parts)
        ]
        self.stats["model_calls"] += 1
        self.gate.on_call(self._clock())
        try:
            found = {t.region_id: t.text for t in service.translate(parts, ctx)}
        except TranslationError as e:
            log.warning("%s: dịch từng mẩu lỗi: %s", self.label, e)
            self.gate.on_error(self._clock(), e)
            return
        if found:
            text = " ".join(found[i] for i in sorted(found))
            self._remember([Translation(line.line_id, 1, text)])
            self.line_translated.emit(line.line_id, text)
            self.stats["translated"] += 1

    def translate_step(self, service: TranslationService, stop: threading.Event) -> float:
        """Một vòng dịch. Trả về số giây nên chờ trước vòng sau (nếu không bị đánh thức)."""
        lines = self._take_pending()
        if not lines:
            return 0.5
        for ln in lines:
            if ln.line_id > self._address_seen:
                self._address_seen = ln.line_id
                self._address.heard(ln.speaker, ln.fresh, ln.heard_at)
        segments = [
            Segment(
                ln.line_id,
                1,
                ln.text,
                ContentKind.DIALOGUE,
                speaker=self._address.of(ln.speaker, ln.heard_at),
            )
            for ln in lines
        ]
        first = min(ln.line_id for ln in lines)
        oldest = min(ln.heard_at for ln in lines)
        with self._pending_lock:
            recent = list(self._recent)
            recent_vi = dict(self._recent_vi)
        before = [
            f"{t} => {recent_vi[i]}" if i in recent_vi else t
            for i, t, heard in recent
            if i < first and oldest - heard <= CONTEXT_MAX_AGE_S
        ][-4:]
        ctx = replace(self.ctx, recent_lines=before) if before else self.ctx
        said = [(i, t) for i, t, heard in recent if i < first and oldest - heard <= ANSWER_MAX_S]
        if said and said[-1][0] in recent_vi:  # "I have." đáp lại câu vừa nghe
            line_id, text = said[-1]
            segments[0] = replace(segments[0], before=(text, recent_vi[line_id]))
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
        got = {t.region_id for t in results}
        lost = {s.region_id for s in batch} - got
        for ln in lines:
            if ln.line_id in lost and ln.pieces > 1 and not stop.is_set():
                self._translate_parts(service, ln, ctx)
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
