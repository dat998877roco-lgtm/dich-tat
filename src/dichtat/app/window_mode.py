"""Chế độ dịch cả cửa sổ game: tự quét, không cần khoanh vùng.

Luồng chạy (hai luồng nền, không chặn giao diện):
- Luồng quét: mỗi `interval_ms` chụp vùng nội dung cửa sổ game -> so với khung trước
  -> chỉ OCR chỗ đổi -> gom dòng thành đoạn -> RegionTracker giữ id/version từng đoạn.
  Chỉ quét khi game đang là cửa sổ được chọn; chuyển sang cửa sổ khác thì tạm dừng
  và ẩn bản dịch.
- Luồng dịch: lấy các đoạn chưa có bản dịch, chữ đã đứng yên ít nhất `settle_s`
  (bỏ qua chữ đang chạy hiệu ứng), tra cache trước (hiện ngay, không tốn lượt), phần còn lại
  gom vào MỘT lượt gọi model. RateGate giãn nhịp gọi để không vượt giới hạn miễn phí
  của Gemini, và lùi lại khi máy chủ báo 429.

Giao diện đọc kết quả qua `snapshot()` khi nhận signal `regions_changed`.
"""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np
from PySide6.QtCore import QObject, Signal

from dichtat.app.ocr_worker import LOOK_MARGIN, recognize_adaptive
from dichtat.app.trace import WindowTrace
from dichtat.context.normalize import loose_key, strip_footnotes
from dichtat.context.profiles import default_profile
from dichtat.context.recent import RecentPairs, is_sentence
from dichtat.context.short_answer import Exchange, is_short_reply
from dichtat.context.window_topic import TopicWatcher
from dichtat.core.alignment import CENTER, column_aligns
from dichtat.core.bullets import has_mark
from dichtat.core.chunks import CHUNK_CHARS, LONG_TEXT_CHARS, split_chunks
from dichtat.core.comic import BoxReader
from dichtat.core.models import (
    OcrLine,
    Rect,
    Segment,
    TextRegion,
    Tilt,
    Translation,
    TranslationContext,
)
from dichtat.core.pipeline import ComicDetector, ScreenPipeline
from dichtat.core.rolling import Punctuate
from dichtat.core.service import TranslationService
from dichtat.core.spoken_ends import SPOKEN_ENDS
from dichtat.core.spot_language import ScreenLanguage
from dichtat.core.subtitle_roi import SubtitleLocator
from dichtat.core.tilt import shared, straight_rect, straighten
from dichtat.core.tracker import RegionTracker, overlap
from dichtat.core.word_links import Links, matching_spans
from dichtat.engines.ocr.base import OcrEngine
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.render.erase import erased_patch
from dichtat.render.plate import Plate, find_plate, keep_steady
from dichtat.render.room import spare_room, widened
from dichtat.render.serif import serif_score
from dichtat.render.style import (
    SourceInk,
    background_patch,
    border_color,
    bubble_patch,
    bubble_room,
    contrast_ratio,
    flat_fill,
    source_ink,
    text_color,
)
from dichtat.render.tint_text import TextTint
from dichtat.render.weight import bold_score
from dichtat.render.word_colors import Tint, coloured_words
from dichtat.storage.db import Database

log = logging.getLogger("dichtat.window")


# ----------------------------------------------------------------- giãn nhịp gọi model


READING_BATCH = 12  # số đoạn mỗi lượt dịch khi đọc trang (web, vùng chọn)
# Số ký tự mỗi lượt dịch khi đọc trang. Model chạy trên máy (Ollama, ~1 giây mỗi dòng trên laptop)
# dịch từng ít một để đoạn đang nhìn có bản dịch sau 2-3 giây thay vì 10-17 giây cho cả lô.
READING_BATCH_CHARS = {"ollama": 320}
READING_BATCH_CHARS_DEFAULT = 1600
# Dịch nháp từng đoạn một rồi hiện ngay (laptop 24/12: lô 8 đoạn mất 2,5-5 s, xong thì phần lớn đã
# cuộn qua; một câu chỉ ~70-80 ms). Mỗi đoạn xong lại chọn đoạn tiếp theo trong số đang hiện.
# Riêng các đoạn ngắn liền nhau (lời thoại) nháp chung một lượt, tối đa DRAFT_GROUP đoạn và
# CHUNK_CHARS ký tự, bằng một nhóm câu của đoạn dài: model Firefox en-vi dịch chung nhanh hơn từng
# đoạn một (container 25/12: 2 đoạn 109 -> 81 ms, 4 đoạn 202 -> 141 ms).
DRAFT_GROUP = 4
DRAFT_POLL_S = 0.15  # không có gì để dịch nháp: xem lại sau chừng này giây
# Game: chỉ nháp câu thoại, phụ đề, dòng nhiệm vụ. Nhãn nút một hai từ thì bộ dịch nhanh hay dịch
# sai nghĩa mà chữ lại nằm lâu trên màn hình: chờ bản dịch chính.
GAME_DRAFT_WORDS = 4
GAME_DRAFT_CJK = 6  # tiếng Trung, Nhật, Hàn không đếm được từ: tính số chữ
GAME_DRAFT_SETTLE_S = 0.2  # mẩu nền đọc nhầm thường tan ngay lượt xem ảnh kế tiếp
# Đã có bản nháp thì chỉ gọi model chính khi trang đứng yên chừng này giây: lúc đang cuộn, đa số
# bản dịch của model chính về thì đoạn đã trôi qua (laptop 24/12: dùng được 5/13), chỉ tốn CPU.
# 1,2 s không đủ: người đọc cuộn mỗi ~3 s thì giữa hai lần cuộn vẫn quá 1,2 s, Ollama vẫn bị gọi
# liên tục và lượt thứ 4-10 không dùng được gì (laptop 24/12, lượt E).
READING_IDLE_S = 2.5
# Đang cuộn đều tay (từ chừng này lần cuộn trong READING_BUSY_WINDOW_S giây, mỗi lần cách nhau quá
# SCROLL_GESTURE_GAP_S mới tính là lần mới) thì đợi lâu hơn: kịch bản cuộn mỗi 3 s vẫn để Ollama
# bị gọi 12 lượt mà không dùng được lượt nào (laptop 24/12, 7c2f631).
READING_BUSY_IDLE_S = 4.0
READING_BUSY_SCROLLS = 3
READING_BUSY_WINDOW_S = 10.0
SCROLL_GESTURE_GAP_S = 0.6
# Đang cuộn (lần cuộn cuối trong khoảng này): vùng sắp trôi ra khỏi khung (dải EXIT_BAND phía chữ
# đang đi ra) nháp sau cùng. Mô phỏng đọc web 24/12, cuộn liên tục 240 px/s: luồng nháp làm từ
# trên xuống nên dồn sức cho đoạn sắp mất, đoạn mới vào phải đợi tới khi chính nó trôi lên.
SCROLL_DRAFT_WINDOW_S = 1.0
EXIT_BAND = 0.25


@dataclass(frozen=True)
class _DraftJob:
    """Một lượt dịch nháp: các đoạn gửi bộ dịch nhanh, và (đoạn dài) nhóm câu đang nháp."""

    batch: list[Segment]
    part: tuple[_Chunked, int] | None


@dataclass
class _Chunked:
    """Đoạn văn dài (đọc trang) dịch dần từng nhóm câu: phần nào có bản dịch của model chính thì
    hiện bản đó, chưa có thì bản nháp, chưa có nháp thì chữ gốc."""

    version: int
    text: str
    parts: list[str]
    final: list[str | None]
    draft: list[str | None]

    def next_draft(self) -> int | None:
        for i, (f, d) in enumerate(zip(self.final, self.draft, strict=True)):
            if f is None and d is None:
                return i
        return None


# Câu để bộ dịch nhanh chạy thử một lượt lúc bật quét.
_WARM_UP = {
    "en": "Hello, how are you today?",
    "ja": "こんにちは、お元気ですか。",
    "ko": "안녕하세요, 잘 지내세요?",
    "zh": "你好，你今天怎么样？",
}


def warm_up(drafter: Translator, ctx: TranslationContext, lang: str) -> bool:
    """Nạp model và các bảng từ ngay khi bật quét, trong lúc màn hình còn đang được đọc lần đầu.
    Lượt nháp đầu tốn thêm chừng ấy: laptop 31/12 mất 4,8 s, phụ đề đang chạy mất mấy từ. Chưa tải
    model thì thôi, lượt nháp thật sẽ tải. True khi đã chạy thử xong."""
    ready = getattr(drafter, "is_downloaded", None)
    text = _WARM_UP.get(lang.split("-")[0].lower())
    if text is None or ready is None or not ready():
        return False
    try:
        drafter.translate([Segment(0, 0, text)], ctx)
        return True
    except Exception:  # noqa: BLE001 - lượt nháp thật sẽ báo lỗi
        log.warning("Không chạy thử được bộ dịch nhanh", exc_info=True)
        return False


def take_batch(segments: list[Segment], max_segments: int, max_chars: int) -> list[Segment]:
    """Lấy các đoạn đầu danh sách cho một lượt dịch: tối đa max_segments đoạn và max_chars ký tự,
    luôn ít nhất một đoạn (đoạn dài hơn max_chars vẫn phải được dịch)."""
    batch: list[Segment] = []
    total = 0
    for seg in segments:
        if len(batch) >= max_segments or (batch and total + len(seg.text) > max_chars):
            break
        batch.append(seg)
        total += len(seg.text)
    return batch


DAILY_QUOTA_WAIT_S = 3600.0
BAD_RESPONSE_WAIT_S = 2.0  # lượt dịch hỏng (phản hồi lỗi): đợi chút rồi dịch tiếp


class RateGate:
    """Quyết định khi nào được gọi model tiếp.

    - Hai lượt gọi cách nhau ít nhất `min_interval_s` (mặc định 4 s, tức tối đa 15 lượt/phút).
    - Máy chủ báo quá giới hạn (429): đợi theo số giây máy chủ đề nghị, không có thì lùi
      dần 15 s, 30 s, 60 s... tối đa `backoff_max_s`.
    - Máy chủ bận (503) hoặc mất mạng: lùi ngắn hơn, 3 s, 6 s, 12 s... (bộ dịch đã thử
      model dự phòng trước khi báo lỗi).
    - Hết lượt trong ngày: đợi 1 giờ rồi thử lại (bộ dịch thường đã tự chuyển model khác).
    - Lỗi cài đặt (sai/thiếu key, sai model): dừng gọi tới khi `reset()`.
    - Lỗi khác không thử lại được (phản hồi hỏng, model từ chối một đoạn): chỉ lượt đó hỏng,
      đợi ngắn rồi dịch tiếp. Trước đây loại lỗi này cũng dừng hẳn: dịch giọng nói, dịch cả
      cửa sổ chỉ dịch được một đoạn rồi thôi cho tới khi tắt bật lại.
    """

    def __init__(
        self,
        min_interval_s: float = 4.0,
        backoff_start_s: float = 15.0,
        backoff_max_s: float = 300.0,
        busy_backoff_start_s: float = 3.0,
    ) -> None:
        if min_interval_s < 0 or backoff_start_s <= 0 or backoff_max_s < backoff_start_s:
            raise ValueError("Thông số RateGate không hợp lệ")
        self.min_interval_s = min_interval_s
        self._backoff_start = backoff_start_s
        self._backoff_max = backoff_max_s
        self._busy_start = busy_backoff_start_s
        self.reset()

    def reset(self) -> None:
        self._last_call: float | None = None
        self._not_before = 0.0
        self._failures = 0
        self.blocked_reason: str | None = None

    def wait_time(self, now: float) -> float:
        """Số giây còn phải đợi; 0 là gọi được ngay; vô cực là đang bị chặn."""
        if self.blocked_reason is not None:
            return math.inf
        wait = self._not_before - now
        if self._last_call is not None:
            wait = max(wait, self._last_call + self.min_interval_s - now)
        return max(0.0, wait)

    def on_call(self, now: float) -> None:
        self._last_call = now

    def on_success(self) -> None:
        self._failures = 0

    @property
    def failures(self) -> int:
        return self._failures

    def on_error(self, now: float, error: TranslationError) -> float:
        """Ghi nhận lỗi, trả về số giây sẽ đợi trước lượt sau (vô cực nếu dừng hẳn)."""
        if error.fatal:
            self.blocked_reason = str(error)
            return math.inf
        self._failures += 1
        if error.daily_quota:
            delay = DAILY_QUOTA_WAIT_S
            self._not_before = now + delay
            return delay
        if not error.retryable:
            delay = min(self._backoff_max, BAD_RESPONSE_WAIT_S * self._failures)
            self._not_before = now + delay
            return delay
        if error.retry_after_s is not None and error.retry_after_s > 0:
            delay = min(self._backoff_max, error.retry_after_s + 1.0)
        else:
            start = self._busy_start if error.server_busy else self._backoff_start
            delay = min(self._backoff_max, start * 2 ** (self._failures - 1))
        self._not_before = now + delay
        return delay


def is_growing(region: TextRegion) -> bool:
    """Lần đọc mới nhất của vùng (đang chờ xác nhận) là chữ cũ dài thêm: chữ đang hiện dần."""
    pending = region.pending_text
    if pending is None:
        return False
    old, new = loose_key(region.source_text), loose_key(pending)
    return len(new) > len(old) and new.startswith(old)


CAPTION_SPARSE_S = 2.0  # hai lượt gọi model cách nhau từ chừng này: chỉ gửi câu phụ đề đã trọn
JUNK_LETTERS = 4  # worth_translating: chuỗi có chừng này chữ cái trở xuống mà quá nửa là ký hiệu
SPEECH_MARKS = frozenset(".…‥・·•!?！？。、，,~〜～ー-—\"'“”‘’「」『』()（）♪")


# Nhãn ngắn (tên người nói) ngay trên lời thoại chưa đứng yên: chờ lời thoại xong rồi gửi cùng,
# nhưng không chờ quá SPEAKER_HOLD_S kể từ lúc nhãn hiện (chữ bên dưới đổi mãi: đồng hồ, số đếm).
SPEAKER_HOLD_CHARS = 24
SPEAKER_HOLD_S = 4.0
# Danh sách đang cuộn, bảng đang trượt (có chữ vừa dời chỗ): dòng mới lộ ra trước đợi các dòng đang
# lộ ra tiếp để gửi cùng lô, không đợi quá chừng này giây. Gửi ngay dòng đầu thì các dòng sau phải
# đợi hết RateGate (cảnh "scroll" 25/12: 6 s thay vì 2,5 s).
MOVING_HOLD_S = 1.5
# Chữ đang di chuyển thì xem nhanh dày hơn, tới khi đứng yên MOVING_TICK_FOR_S giây.
MOVING_TICK_S = 0.1
MOVING_TICK_FOR_S = 1.0


def speaker_of(label: Rect, body: Rect) -> bool:
    """`label` nằm ngay trên khối `body`: chỗ của tên người nói trong khung thoại."""
    h = max(1, label.h)
    above = label.bottom <= body.y + body.h / 2 and body.y - label.bottom <= 3 * h
    return above and body.x - 2 * h <= label.x <= body.right


def worth_translating(text: str, min_letters: int = 2) -> bool:
    """Bỏ chữ không đáng gọi model: số máu, điểm, giờ, ký hiệu lẻ trên HUD ("LP 8000", "HP
    120/300"), tên người chơi dạng "ten@the" (Master Duel 24/12: dịch rồi vẽ lệch lên tên)."""
    letters = sum(1 for ch in text if ch.isalpha())
    if letters < min_letters:
        return False
    digits = sum(1 for ch in text if ch.isdigit())
    if letters <= 3 and digits > letters:
        return False
    # Ít chữ cái lẫn trong nhiều ký hiệu, số: mẩu OCR đọc nhầm hoa văn ("'_æy_2.E2_", Master Duel
    # 25/12: gửi riêng làm model nhỏ trên máy lặp chữ tới hết giờ chờ). Dấu câu của lời thoại
    # không tính ("...No!", "……なに！？", "..근데..": laptop đo trên 5027 đoạn của mọi vết).
    shown = sum(1 for ch in text if not ch.isspace() and ch not in SPEECH_MARKS)
    if letters <= JUNK_LETTERS and 2 * letters < shown:
        return False
    stripped = text.strip()
    return not ("@" in stripped and not any(ch.isspace() for ch in stripped))


# Dòng OCR tin cậy dưới mức này (RapidOCR cho Nhật, Trung, Hàn; Windows OCR không cho điểm) thì cắt
# riêng dòng đó, phóng 2 lần, đọc lại. Thread nghiên cứu quét game 24/12: 16/825 dòng phải đọc lại;
# chữ trên nút vàng đúng hẳn 85% -> 97%, chữ 11-14 px 89% -> 95%, font hẹp 79% -> 91%.
REREAD_CONFIDENCE = 0.9
REREAD_MAX = 8  # mỗi lần đọc tối đa chừng này dòng, để một màn nhiều chữ mờ không chậm hẳn
NO_SPACE_LANGS = ("ja", "zh", "zh-tw")


def reread_low_confidence(
    engine: OcrEngine,
    image: np.ndarray,
    lines: list[OcrLine],
    lang: str | None,
    limit: int = REREAD_MAX,
) -> list[OcrLine]:
    """Đọc lại các dòng kém tin cậy ở ảnh phóng 2 lần; giữ lần đọc có điểm x số ký tự cao hơn."""
    import cv2

    h, w = image.shape[:2]
    sep = "" if (lang or "").lower() in NO_SPACE_LANGS else " "
    out: list[OcrLine] = []
    done = 0
    for ln in lines:
        r = ln.rect
        if ln.confidence >= REREAD_CONFIDENCE or done >= limit or r.h < 4:
            out.append(ln)
            continue
        done += 1
        flat = straighten(image, r, ln.tilt, max(4, round(ln.tilt.h / 3))) if ln.tilt else None
        if flat is not None:  # chữ nghiêng: đọc lại trên ảnh đã xoay thẳng
            crop, box = flat
            middle, line_h = box.center_y, box.h
        else:
            pad = max(4, r.h // 3)
            x0, y0 = max(0, r.x - pad), max(0, r.y - pad)
            x1, y1 = min(w, r.right + pad), min(h, r.bottom + pad)
            crop = image[y0:y1, x0:x1]
            middle, line_h = r.center_y - y0, r.h
        if crop.size == 0:
            out.append(ln)
            continue
        big = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        try:
            again = engine.recognize(big, lang)
        except Exception:  # noqa: BLE001 - lần đọc thêm lỗi thì giữ lần đầu
            log.exception("OCR đọc lại dòng kém tin cậy lỗi")
            out.append(ln)
            continue
        # Chỉ lấy mẩu nằm trên đúng dòng đó (ảnh cắt có thể dính mép dòng trên, dưới).
        band = [a for a in again if abs(a.rect.center_y / 2 - middle) <= 0.5 * line_h]
        if not band:
            out.append(ln)
            continue
        band.sort(key=lambda a: a.rect.x)
        text = sep.join(a.text.strip() for a in band if a.text.strip())
        score = min(a.confidence for a in band)
        if score * len(text) > ln.confidence * len(ln.text.strip()):
            out.append(replace(ln, text=text, confidence=score))
        else:
            out.append(ln)
    return out


class AdaptiveOcr:
    """OCR có đọc lại ở ảnh 2x cho chữ nhỏ, nhưng chỉ với vùng không quá lớn.

    Vùng lớn (cả cửa sổ lúc mới bật) phóng 2x sẽ chậm và có thể vượt giới hạn
    kích thước ảnh của Windows OCR, nên đọc một lần. Dòng kém tin cậy thì đọc lại riêng.
    """

    def __init__(self, engine: OcrEngine, max_side_for_upscale: int = 1600) -> None:
        self._engine = engine
        self._max_side = max_side_for_upscale

    def recognize(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        if max(image.shape[:2]) > self._max_side:
            lines = self._engine.recognize(image, lang)
        else:
            lines, _ = recognize_adaptive(self._engine, image, lang)
        if any(ln.confidence < REREAD_CONFIDENCE for ln in lines):
            lines = reread_low_confidence(self._engine, image, lines, lang)
        return lines

    def recognize_comic(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        """Chế độ truyện tranh: dùng cách đọc riêng của bộ OCR nếu có (RapidOCR: model chữ Hàn viết
        tay). Thiếu hàm này thì pipeline không bao giờ thấy cách đọc đó (laptop 24/12: truyện Hàn
        vẫn đọc bằng model cũ, sai ~12/21 bong bóng, model viết tay sai 1/21)."""
        comic = getattr(self._engine, "recognize_comic", None)
        if comic is None:
            return self.recognize(image, lang)
        return comic(image, lang)

    def close(self) -> None:
        close = getattr(self._engine, "close", None)
        if callable(close):
            close()


# ----------------------------------------------------------------- nền tảng


class WindowApi(Protocol):
    def foreground_window(self) -> int: ...
    def is_own(self, hwnd: int) -> bool: ...
    def alive(self, hwnd: int) -> bool: ...
    def is_foreground(self, hwnd: int) -> bool: ...
    def rect(self, hwnd: int) -> Rect | None: ...
    def title(self, hwnd: int) -> str: ...
    def exe_name(self, hwnd: int) -> str: ...


class Win32WindowApi:
    """Cửa sổ thật qua Win32. Chỉ dùng trên Windows."""

    def __init__(self) -> None:
        from dichtat.platform import win32

        self._w = win32
        self._browser: dict[int, bool] = {}

    def foreground_window(self) -> int:
        return self._w.foreground_window()

    def is_own(self, hwnd: int) -> bool:
        return self._w.window_pid(hwnd) == os.getpid()

    def alive(self, hwnd: int) -> bool:
        return self._w.is_window(hwnd)

    def is_foreground(self, hwnd: int) -> bool:
        return self._w.foreground_window() == hwnd

    def rect(self, hwnd: int) -> Rect | None:
        if self._w.is_minimized(hwnd):
            return None
        r = self._w.client_rect(hwnd)
        if r.w <= 0 or r.h <= 0:
            return None
        if self._is_browser(hwnd):
            # Chỉ quét phần trang web: thanh địa chỉ, tên thẻ từng bị dịch và vẽ đè (laptop 24/12).
            try:
                page = self._w.browser_content_rect(hwnd)
            except OSError:
                page = None
            inner = r.intersection(page) if page is not None else None
            if inner is not None and inner.w * inner.h >= 0.25 * r.w * r.h:
                return inner
        return r

    def _is_browser(self, hwnd: int) -> bool:
        known = self._browser.get(hwnd)
        if known is None:
            try:
                known = self._w.window_exe_name(hwnd).lower() in BROWSER_EXES
            except OSError:
                return False
            if len(self._browser) > 64:
                self._browser.clear()
            self._browser[hwnd] = known
        return known

    def title(self, hwnd: int) -> str:
        return self._w.window_title(hwnd)

    def exe_name(self, hwnd: int) -> str:
        return self._w.window_exe_name(hwnd)

    def is_shell(self, hwnd: int) -> bool:
        """Thanh tác vụ, màn hình nền: lúc người dùng bấm qua chúng để chuyển sang game."""
        return self._w.window_class(hwnd) in SHELL_CLASSES

    def occluders(self, hwnd: int) -> list[Rect]:
        """Vị trí các cửa sổ chương trình khác đang nằm đè lên game (vd. khung chat ghim trên
        cùng). Bỏ cửa sổ của chính game (hộp thoại riêng của game vẫn được dịch) và của Dịch Tất."""
        game_pid = self._w.window_pid(hwnd)
        own_pid = os.getpid()
        out: list[Rect] = []
        for h, rect in self._w.windows_above(hwnd):
            pid = self._w.window_pid(h)
            if pid in (game_pid, own_pid) or self._w.window_class(h) in SHELL_CLASSES:
                continue
            out.append(rect)
        return out


class RegionTargetApi:
    """Cho bộ quét cả cửa sổ quét một vùng màn hình cố định (vùng chọn bằng Ctrl+Alt+D).

    Trước 24/12 vùng chọn có đường riêng: đợi cả vùng đứng yên mới đọc lại, giữ bản dịch cũ
    tới khi có bản mới, nên đọc truyện trên web là chữ cũ đè lên trang đã cuộn, trang có
    quảng cáo động thì có khi không bao giờ đọc lại. Giờ vùng chọn dùng chung bộ quét với dịch
    cả cửa sổ: từng đoạn chữ được theo dõi riêng, chữ biến mất là xoá ngay, trang cuộn thì bản
    dịch dời theo.

    `owner`: cửa sổ nằm dưới vùng lúc chọn (trình duyệt); cửa sổ khác đè lên vùng thì phần bị
    che được bỏ qua như dịch cả cửa sổ. 0 nếu không biết.
    """

    def __init__(self, base: WindowApi | None, region: Rect, owner: int = 0) -> None:
        self._base = base
        self.region = region
        self.owner = owner

    def foreground_window(self) -> int:
        return self._base.foreground_window() if self._base is not None else 0

    def is_own(self, hwnd: int) -> bool:
        return self._base is not None and self._base.is_own(hwnd)

    def alive(self, hwnd: int) -> bool:  # noqa: ARG002 - vùng màn hình luôn còn
        return True

    def is_foreground(self, hwnd: int) -> bool:  # noqa: ARG002 - quét cả khi chọn cửa sổ khác
        return True

    def rect(self, hwnd: int) -> Rect | None:  # noqa: ARG002
        return self.region

    def title(self, hwnd: int) -> str:  # noqa: ARG002
        if self._base is not None and self.owner:
            return self._base.title(self.owner)
        return ""

    def exe_name(self, hwnd: int) -> str:  # noqa: ARG002
        if self._base is not None and self.owner:
            return self._base.exe_name(self.owner)
        return ""

    def occluders(self, hwnd: int) -> list[Rect]:  # noqa: ARG002
        fn = getattr(self._base, "occluders", None)
        if fn is None or not self.owner:
            return []
        return fn(self.owner)


# Trình duyệt: dịch cả cửa sổ thì dời bản dịch theo khi cuộn trang.
BROWSER_EXES = frozenset(
    {
        "chrome.exe",
        "msedge.exe",
        "firefox.exe",
        "brave.exe",
        "opera.exe",
        "vivaldi.exe",
        "browser.exe",  # Cốc Cốc
        "coccoc.exe",
    }
)


# Cửa sổ của Windows hay được chọn thoáng qua khi chuyển cửa sổ: không phải game.
SHELL_CLASSES = frozenset(
    {"Shell_TrayWnd", "Shell_SecondaryTrayWnd", "Progman", "WorkerW", "MultitaskingViewFrame"}
)


def covered_parts(occluders: list[Rect], rect: Rect) -> list[Rect]:
    """Phần của `rect` (cửa sổ game) bị các cửa sổ khác che."""
    out = []
    for o in occluders:
        part = o.intersection(rect)
        if part is not None and part.w > 0 and part.h > 0:
            out.append(part)
    return out


def mask_covered(frame: np.ndarray, origin: Rect, covered: list[Rect]) -> None:
    """Tô đen phần bị cửa sổ khác che trong ảnh chụp, để không đọc, không dịch chữ của cửa sổ
    đó (ảnh chụp lấy cả màn hình nên có cả cửa sổ nằm đè lên game)."""
    h, w = frame.shape[:2]
    for r in covered:
        x0, y0 = max(0, r.x - origin.x), max(0, r.y - origin.y)
        x1, y1 = min(w, r.right - origin.x), min(h, r.bottom - origin.y)
        if x1 > x0 and y1 > y0:
            frame[y0:y1, x0:x1, :3] = 0


class FrameGrabber(Protocol):
    def grab(self, rect: Rect) -> tuple[np.ndarray, Rect]: ...
    def close(self) -> None: ...


class MssGrabber:
    """Chụp một vùng màn hình bằng mss. Tạo và dùng trong cùng một luồng."""

    def __init__(self) -> None:
        import mss

        self._sct = mss.MSS()

    def grab(self, rect: Rect) -> tuple[np.ndarray, Rect]:
        """Trả về (ảnh BGRA, vùng thật đã chụp). Phần cửa sổ lòi ra ngoài màn hình bị cắt."""
        m = self._sct.monitors[0]
        clip = Rect(m["left"], m["top"], m["width"], m["height"]).intersection(rect)
        if clip is None:
            raise ValueError("Cửa sổ game nằm ngoài màn hình")
        shot = self._sct.grab({"left": clip.x, "top": clip.y, "width": clip.w, "height": clip.h})
        return np.array(shot, dtype=np.uint8), clip

    def close(self) -> None:
        self._sct.close()


# ----------------------------------------------------------------- bộ quét


@dataclass(frozen=True, slots=True)
class RegionView:
    """Một đoạn đã dịch để vẽ. rect theo pixel vật lý trên màn hình."""

    region_id: int
    rect: Rect
    text: str
    bg: tuple[int, int, int]
    fg: tuple[int, int, int]
    bg_patch: np.ndarray | None = field(default=None, compare=False)
    pad: int = 0  # nới khung che ra mỗi phía bấy nhiêu pixel vật lý (bg_patch đã tính cả phần nới)
    # chỗ đặt chữ nếu hẹp hơn khung che (lòng bong bóng tròn, pixel vật lý trên màn hình)
    text_rect: Rect | None = None
    align: str | None = None  # căn chữ như chữ gốc (core/alignment.py)
    ink: SourceInk | None = None  # cỡ chữ và mép chữ gốc của nhãn một dòng; None: không đo
    # ảnh RGBA các hình phím [K1], [K2] trong `text`
    icons: tuple[np.ndarray, ...] = field(default=(), compare=False)
    weight: float | None = None  # chữ gốc: 0 như chữ thường, 1 như chữ đậm
    serif: float | None = None  # chữ gốc: dương là có chân (render/serif.py); None: không đo
    rows: tuple[Rect, ...] = ()  # khung từng hàng chữ gốc trên màn hình; rỗng: che cả khung
    tints: tuple[TextTint, ...] = ()  # cụm từ khác màu trong `text`, như chữ gốc
    tilt: Tilt | None = None  # chữ nghiêng: bg_patch là ảnh nền đã xoay cho chữ nằm ngang


CAPTION_CORNER = 3  # tấm nền phụ đề nới thêm quanh dải tối của trình phát
SAME_TEXT_OVERLAP = 0.3  # phần chung so với khung nhỏ hơn


def cover_pad(h: int) -> int:
    """Nới khung che quanh khung OCR: khung OCR ôm sát lõi nét chữ, còn viền, bóng của chữ game
    thò ra ngoài (soi ảnh Master Duel 24/12 thấy lộ 'L', 'O', 'P' cạnh chữ dịch)."""
    return min(6, max(3, round(0.12 * h)))


def _rows_on_screen(region: TextRegion, rect: Rect) -> tuple[Rect, ...]:
    """Khung từng hàng chữ gốc. Hình phím giữa câu cao hơn chữ, khung bị cắt vì chồng khung khác:
    không chắc hàng nào che gì, trả về rỗng để che cả khung."""
    if region.icons or rect != region.rect:
        return ()
    return tuple(r.offset(rect.x, rect.y) for r in region.row_rects)


def separate_stacked(rects: list[Rect], max_ratio: float = 0.5) -> list[Rect]:
    """Hai khung chồng nhau một chút theo chiều dọc (hai đoạn văn liền nhau mà OCR ôm trùng một
    dòng, laptop 24/12: chồng 18 điểm ảnh suốt 10 giây) thì cắt đáy khung trên tới đỉnh khung
    dưới, để hai bản dịch không vẽ đè lên nhau. Chồng nhiều hơn max_ratio chiều cao khung thấp
    hơn thì để drop_overlapping xét (khung nằm từ một nửa trong khung khác thì bỏ).

    0,4 trước đây để lọt một cặp hội thoại dòng ngắn trên màn hình 1920x1080 (laptop 24/12 tối):
    khung cao 56 đè 14 điểm ảnh lên dòng 34 (0,41), chồng 9,4 giây."""
    out = list(rects)
    order = sorted(range(len(out)), key=lambda i: out[i].y)
    for a_pos, i in enumerate(order):
        for j in order[a_pos + 1 :]:
            a, b = out[i], out[j]
            if b.y >= a.bottom:
                continue
            x_overlap = min(a.right, b.right) - max(a.x, b.x)
            depth = a.bottom - b.y
            if x_overlap < 0.5 * min(a.w, b.w) or b.y <= a.y:
                continue
            if depth <= max_ratio * min(a.h, b.h) and b.y - a.y >= 0.5 * a.h:
                out[i] = Rect(a.x, a.y, a.w, b.y - a.y)
    return out


def _covered(big: RegionView, small: RegionView) -> bool:
    if big.tilt or small.tilt:  # khung ôm của chữ nghiêng đè nhau dù chữ thật không chạm nhau
        return shared(big.rect, big.tilt, small.rect, small.tilt) >= 0.5
    return overlap(big.rect, small.rect) >= 0.5


def drop_overlapping(views: list[RegionView]) -> list[RegionView]:
    """Không vẽ hai bản dịch chồng lên nhau: khung nằm phần lớn (từ một nửa) trong một khung
    lớn hơn đã vẽ thì bỏ. Lưới an toàn khi OCR lúc gộp lúc tách dòng để lại hai vùng chồng nhau."""
    kept: list[RegionView] = []
    for v in sorted(views, key=lambda v: -v.rect.area):
        if any(_covered(k, v) for k in kept):
            continue
        kept.append(v)
    return sorted(kept, key=lambda v: (v.rect.y, v.rect.x))


class WindowScanner(QObject):
    regions_changed = Signal()
    active_changed = Signal(bool)  # game đang được chọn (đang quét) hay không
    # (thông báo, có nên hiện đè lên game). Lỗi tạm thời (máy chủ bận một lần) chỉ báo ở
    # cửa sổ app; chỉ hiện lên game khi dừng hẳn hoặc lỗi lặp lại nhiều lần.
    notice = Signal(str, bool)
    finished = Signal(str)  # tự dừng, kèm lý do
    topic_changed = Signal()  # cửa sổ đã sang video, trang khác: giao diện đưa ngữ cảnh mới
    language_spotted = Signal(str)  # tự nhận ra màn hình là tiếng này: bật lại với nó

    def __init__(
        self,
        ocr_factory: Callable[[str], OcrEngine],
        translator_factory: Callable[[str], Translator],
        db_factory: Callable[[], Database],
        grab_factory: Callable[[], FrameGrabber] = MssGrabber,
        window_api: WindowApi | None = None,
        interval_ms: int = 800,
        min_call_s: float = 4.0,
        quick_ms: int = 250,
        settle_s: float = 0.5,
        batch_max: int = 40,
        max_attempts: int = 2,
        clock: Callable[[], float] = time.monotonic,
        draft_factory: Callable[[str], Translator | None] | None = None,
        comic_provider: Callable[[], ComicDetector | None] | None = None,
        box_reader_provider: Callable[[str | None], BoxReader | None] | None = None,
        spotter_factory: Callable[[], Callable[[np.ndarray], str | None]] | None = None,
    ) -> None:
        """draft_factory(lang): bộ dịch nhanh cho bản nháp khi đọc trang (None: không có/tắt).
        comic_provider(): bộ dò bong bóng thoại khi đọc trang (None: tắt hoặc model đang tải).
        box_reader_provider(lang): bộ đọc cả một lời thoại khi đang dò bong bóng (truyện Nhật);
        None: đọc bằng OCR thường.
        spotter_factory(): hàm nhìn khung hình cho biết chữ là tiếng gì, khi để "Tự nhận"."""
        super().__init__()
        self._ocr_factory = ocr_factory
        self._translator_factory = translator_factory
        self._draft_factory = draft_factory
        self._comic_provider = comic_provider
        self._box_reader_provider = box_reader_provider
        self._spotter_factory = spotter_factory
        self._spotter: Callable[[np.ndarray], str | None] | None = None
        self._db_factory = db_factory
        self._grab_factory = grab_factory
        self._api_given = window_api
        self._interval = max(0.2, interval_ms / 1000)
        self._quick_s = max(0.1, quick_ms / 1000)
        self._settle_s = settle_s
        self._batch_max = batch_max
        self._max_attempts = max_attempts
        self._clock = clock
        self.gate = RateGate(min_interval_s=min_call_s)
        self.stats = {
            "scans": 0,
            "model_calls": 0,
            "model_segments": 0,
            "cache_hits": 0,
            "drafts": 0,
        }

        self._tracker = RegionTracker()
        self._lock = threading.Lock()
        self._drafting = False  # luồng nháp đang chạy và đã dịch được (đọc trang)
        self._last_scroll_t = -math.inf  # lần cuối thấy trang cuộn (đồng hồ self._clock)
        self._followed_t = -math.inf  # lần cuối bản dịch trong game dời theo chữ
        self._scroll_starts: list[float] = []  # lúc bắt đầu các lần cuộn gần đây
        self._scroll_dir = 0  # chiều chữ trôi lần cuộn cuối: -1 lên (đọc tiếp), +1 xuống
        self._frame: np.ndarray | None = None
        self._origin: Rect | None = None
        self._settle: dict[int, tuple[int, float]] = {}
        # màu nền, màu chữ, ảnh nền đã lấy cho từng vùng (chỉ luồng giao diện dùng)
        self._looks: dict[int, tuple] = {}
        self._tint_spots: dict[int, tuple] = {}  # chỗ các cụm từ có màu trong bản dịch từng vùng
        # Bộ dịch nháp đã nạp sẵn mà bản nháp cho game đang tắt: vẫn hỏi được từ ứng với từ.
        self.links_provider: Callable[[str], Links | None] | None = None
        self._links_lang = ""
        self._links: Links | None = None  # bộ dịch nháp cho biết từ dịch ứng với từ gốc nào
        # dải nền của hộp phụ đề chạy chữ: (khoá, dải, màu chữ)
        self._plate: tuple[tuple, Plate | None, tuple[int, int, int] | None] | None = None
        self._comic_on = False  # đang dò bong bóng thoại (chế độ truyện tranh)
        self.subtitle_only = False  # chỉ dịch phụ đề (core/subtitle_roi.py)
        # Câu dịch một dòng được lấn sang chỗ trống cùng khung thoại để chữ không phải co nhỏ.
        self.use_spare_room = False
        self.caption_marks: Punctuate | None = None  # thêm dấu câu cho phụ đề tiếng Anh
        self.game_draft = False  # cả game, video cũng có bản nháp (giao diện đặt trước start())
        self._attempts: dict[tuple[int, int], int] = {}
        # Đoạn nằm trong lô vừa nhận phản hồi hỏng: gửi riêng từng đoạn để tìm đúng đoạn gây lỗi,
        # các đoạn lành trong lô không bị tính lần thử oan.
        self._solo: set[tuple[int, int]] = set()
        # Đoạn dài đang dịch dần (đọc trang), theo region_id; luồng dịch và luồng nháp cùng dùng.
        self._chunks: dict[int, _Chunked] = {}
        self._chunk_lock = threading.Lock()
        self._last_covered: list[Rect] = []  # phần game bị cửa sổ khác che (luồng quét)
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._threads: list[threading.Thread] = []
        self.hwnd = 0
        self.ctx: TranslationContext | None = None
        self._topic_no = 0  # số lần đổi nội dung: câu gửi đi trước lúc đổi thì không nhớ nữa
        self.recent = RecentPairs()  # câu thoại vừa dịch, gửi kèm để giữ xưng hô (luồng dịch)
        self._exchange = Exchange(clock=self._clock)  # câu đáp cụt đáp lại câu nào (luồng dịch)
        # Ghi vết để tìm lỗi trong game thật, chỉ khi đặt DICHTAT_TRACE (xem app/trace.py)
        self.trace_factory: Callable[[], WindowTrace | None] = WindowTrace.from_env
        self.trace: WindowTrace | None = None
        # False: quét cả khi game không được chọn (bài thử --window-test chạy không cần ai bấm
        # vào game). Phần bị cửa sổ khác che vẫn bỏ qua như thường.
        self.follow_focus = True
        # Đích đang quét: cửa sổ thật, hoặc vùng chọn (RegionTargetApi). Đặt lại mỗi lần start.
        self._scan_api: WindowApi | None = None
        self.follow_scroll = False  # dời bản dịch theo khi trang cuộn (trình duyệt, vùng chọn)
        self.target_kind = "window"  # "window" | "region": chỉ để ghi nhật ký, thông báo

    # ----- điều khiển (luồng giao diện) -----
    @property
    def api(self) -> WindowApi:
        if self._api_given is None:
            self._api_given = Win32WindowApi()
        return self._api_given

    @property
    def running(self) -> bool:
        return any(t.is_alive() for t in self._threads) and not self._stop.is_set()

    def start(
        self,
        hwnd: int,
        lang: str,
        translator: str,
        ctx: TranslationContext | None = None,
        target: WindowApi | None = None,
        follow_scroll: bool = False,
        subtitles: bool = False,
        spot: bool = False,
    ) -> None:
        """ctx: ngữ cảnh hồ sơ game; None = hồ sơ mặc định với ngôn ngữ lang.

        target: quét theo đích khác cửa sổ thật (RegionTargetApi cho vùng chọn).
        follow_scroll: dời bản dịch theo chữ khi trang cuộn (đọc web).
        subtitles: chỉ dịch phụ đề, tự tìm vùng phụ đề (không dùng cùng follow_scroll).
        spot: tự nhận tiếng, lang là tiếng đoán trước ("" khi chưa biết). Thấy tiếng khác thì phát
        language_spotted và đợi được bật lại với tiếng đó."""
        self.stop()
        self.ctx = ctx or default_profile().context(lang)
        self.hwnd = hwnd
        self._scan_api = target
        self.follow_scroll = follow_scroll
        self.subtitle_only = subtitles and not follow_scroll
        self.translator_name = translator
        self.target_kind = "region" if isinstance(target, RegionTargetApi) else "window"
        self.trace = self.trace_factory()
        if self.trace is not None:
            self.trace.write({"ev": "window", "lang": lang, "translator": translator})
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._tracker.clear()
        self._links = None
        self._links_lang = lang or "en"
        self._last_covered = []
        self._drafting = False
        self._last_scroll_t = self._followed_t = -math.inf
        self._scroll_starts = []
        self._scroll_dir = 0
        self.recent.clear()
        self._exchange.clear()
        self.gate.reset()
        with self._lock:
            self._frame, self._origin = None, None
            self._settle.clear()
            self._attempts.clear()
            self._solo.clear()
        with self._chunk_lock:
            self._chunks.clear()
        stop, wake = self._stop, self._wake
        self._threads = [
            threading.Thread(
                target=self._scan_loop,
                args=(hwnd, lang, stop, wake, spot),
                name="win-scan",
                daemon=True,
            ),
            threading.Thread(
                target=self._translate_loop,
                args=(self.ctx, translator, stop, wake),
                name="win-translate",
                daemon=True,
            ),
        ]
        if (follow_scroll or self.game_draft) and self._draft_factory is not None:
            self._threads.append(
                threading.Thread(
                    target=self._draft_loop,
                    args=(self.ctx, lang, stop),
                    name="win-draft",
                    daemon=True,
                )
            )
        for t in self._threads:
            t.start()

    def stop(self, join_s: float = 2.0) -> None:
        """Dừng hai luồng. Luồng dịch đang chờ mạng là luồng nền, không giữ app khi thoát."""
        self._stop.set()
        self._wake.set()
        deadline = time.monotonic() + join_s
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(max(0.0, deadline - time.monotonic()))
        self._threads = []
        self._tracker.clear()
        if self.trace is not None:
            self.trace.write({"ev": "stop"})
            self.trace.close()
            self.trace = None

    def set_context(self, ctx: TranslationContext) -> None:
        """Đổi ngữ cảnh khi đang quét, bản dịch đang hiện giữ nguyên."""
        self.ctx = ctx

    def window_rect(self) -> Rect | None:
        with self._lock:
            return self._origin

    def latest_frame(self) -> tuple[np.ndarray | None, Rect | None]:
        """Khung hình game vừa quét (BGRA, pixel vật lý) và vị trí của nó trên màn hình."""
        with self._lock:
            return self._frame, self._origin

    def snapshot(self) -> list[RegionView]:
        """Các đoạn có chữ dịch để hiện, kèm màu nền và màu chữ của chữ gốc.

        Màu và ảnh nền lấy một lần cho mỗi (vùng, khung, version) rồi giữ nguyên: nền game
        động (hạt sáng, vệt sáng quét qua nút) làm mỗi lần lấy lại ra màu hơi khác, chữ dịch
        đổi màu liên tục nhìn như chớp.
        """
        with self._lock:
            frame, origin = self._frame, self._origin
        if frame is None or origin is None:
            return []
        out = []
        keep: dict[int, tuple] = {}
        shown = []
        regions = self._tracker.regions()
        # Xét cả vùng chưa có bản dịch, để chữ không dời ngang khi các nhãn cạnh nó dịch xong.
        aligns = dict(
            zip(
                (r.region_id for r in regions),
                column_aligns(
                    [straight_rect(r.rect, r.tilt) for r in regions], [r.align for r in regions]
                ),
                strict=True,
            )
        )
        for r in regions:
            text = r.display_text
            if not text or r.faded:  # chữ bị bảng trong mờ đè, đang mờ dần: không vẽ đè lên
                continue
            if loose_key(text) == loose_key(r.source_text):
                # Bản dịch y như chữ gốc (tên riêng, chữ cách điệu OCR đọc ra chữ vô nghĩa như
                # 'IDI-JEL' cho logo DUEL): để nguyên chữ gốc, vẽ đè chỉ làm xấu đi.
                continue
            shown.append((r, text))
        flat_rects = iter(separate_stacked([r.rect for r, _ in shown if r.tilt is None]))
        taken: list[Rect] = []  # các khung đã nới ra chỗ trống
        for r, text in shown:
            tilt = r.tilt
            rect = next(flat_rects) if tilt is None else r.rect
            if r.rolling:
                view = self._caption_view(r, rect, text, frame, origin, regions)
                if view is not None:
                    out.append(view)
                    continue
            pad = cover_pad(rect.h if tilt is None else round(tilt.h))
            key = (r.version, rect, origin, r.icons, tilt)
            cached = self._looks.get(r.region_id)
            if cached is not None and cached[0] == key:
                bg, fg, patch, room, ink, free, weight, serif, kept, colours = cached[1]
            else:
                local, look = rect.offset(-origin.x, -origin.y), frame
                turned = straighten(frame, local, tilt, pad + LOOK_MARGIN) if tilt else None
                if turned is not None:  # lấy nền, màu chữ, cỡ chữ trên ảnh đã xoay thẳng
                    look, local = turned
                fill = flat_fill(frame, local, pad) if self._comic_on and tilt is None else None
                room = None
                if fill is not None:  # lòng bong bóng thoại: nền trơn, không dựng từ viền
                    # Chỉ tô trong lòng bong bóng; viền và tranh ở góc khung giữ nguyên. Chữ đặt
                    # trong phần nằm trọn trong lòng bong bóng, không tràn lên tranh.
                    bg, patch = fill, bubble_patch(frame, local, fill, pad)
                    inner = bubble_room(frame, local, fill, pad)
                    room = None if inner is None else inner.offset(origin.x, origin.y)
                else:
                    bg = border_color(look, local)
                    # Khung chồng nhiều lên khung này là cùng một chữ OCR đọc thành hai vùng.
                    others = [
                        o.rect.offset(-origin.x, -origin.y)
                        for o in regions
                        if tilt is None and o is not r and overlap(o.rect, rect) < SAME_TEXT_OVERLAP
                    ]
                    places = [
                        i.place.offset(r.rect.x - origin.x, r.rect.y - origin.y) for i in r.icons
                    ]
                    patch = erased_patch(
                        look, local, r.rows, pad, others, places, has_mark(r.source_text)
                    )
                    if patch is None:
                        patch = background_patch(look, local, inflate=pad, avoid=others)
                under = patch if fill is None else None
                seen = look
                if r.icons and fill is None:  # đo màu, cỡ chữ mà không lẫn hình phím
                    seen = look.copy()
                    for spot in places:
                        seen[max(0, spot.y) : spot.bottom, max(0, spot.x) : spot.right, :3] = bg[
                            ::-1
                        ]
                fg = text_color(seen, local, bg, under, pad)
                # Trong bong bóng thoại chữ dịch được to hết chỗ; nhãn game thì theo cỡ chữ gốc.
                single = r.rows == 1 and not self._comic_on
                ink = source_ink(seen, local, r.source_text) if single else None
                roomy = single and self.use_spare_room and tilt is None
                free = spare_room(look, local, pad) if roomy else (0, 0)
                # Câu có hình phím: chữ gốc xen hình, không so được với chữ dựng thử.
                weight = None if r.icons else bold_score(r.source_text, ink)
                serif = None  # truyện tranh: lời thoại giữ một kiểu chữ cho cả trang
                if not self._comic_on and not r.icons:
                    serif = serif_score(seen, local, r.source_text, r.rows)
                kept = None
                colours = None
                if not self._comic_on and not r.icons and tilt is None:
                    colours = self._word_colours(r, rect, look, local, patch, pad, bg)
                if colours is not None:
                    fg = colours[0]
            # Truyện tranh: lời thoại căn giữa bong bóng, trừ khi thấy rõ chữ gốc căn kiểu khác.
            # Nhãn thẳng cột với nó vừa biến mất thì giữ kiểu căn đã biết, chữ không dời ngang.
            align = aligns[r.region_id] or kept or (CENTER if self._comic_on else None)
            keep[r.region_id] = (
                key,
                (bg, fg, patch, room, ink, free, weight, serif, align, colours),
            )
            if any(free):
                # Hai đoạn cạnh nhau không cùng nới vào một chỗ trống.
                near = [o.rect for o in regions if o is not r] + taken
                if (wide := widened(rect, free, near, align)) is not None:
                    w = wide[0]
                    taken.append(w)
                    room = Rect(w.x - pad, w.y - pad, w.w + 2 * pad, w.h + 2 * pad)
                    align = wide[1]
            pictures = tuple(i.picture for i in r.icons)
            out.append(
                RegionView(
                    r.region_id,
                    rect,
                    text,
                    bg,
                    fg,
                    patch,
                    pad,
                    room,
                    align,
                    ink,
                    icons=pictures,
                    weight=weight,
                    serif=serif,
                    tints=self._tints(r, text, colours[1]) if colours is not None else (),
                    rows=_rows_on_screen(r, rect) if room is None and tilt is None else (),
                    tilt=tilt,
                )
            )
        self._looks = keep
        self._tint_spots = {k: v for k, v in self._tint_spots.items() if k in keep}
        return drop_overlapping(out)

    def _word_colours(
        self,
        region: TextRegion,
        rect: Rect,
        frame: np.ndarray,
        local: Rect,
        patch: np.ndarray,
        pad: int,
        bg: tuple[int, int, int],
    ) -> tuple[tuple[int, int, int], tuple[Tint, ...]] | None:
        """Màu chung và các cụm từ khác màu của chữ gốc; None: cả câu một màu hoặc không chắc."""
        if rect != region.rect or (region.rows > 1 and not region.row_rects):
            return None
        rows = [r.offset(local.x, local.y) for r in region.row_rects] or [local]
        corner = (max(0, local.x - pad), max(0, local.y - pad))
        found = coloured_words(frame, rows, region.source_text, patch, corner)
        if found is None or contrast_ratio(found[0], bg) < 2.0:
            return None
        return found

    def _tints(
        self, region: TextRegion, text: str, colours: tuple[Tint, ...]
    ) -> tuple[TextTint, ...]:
        """Chỗ của các cụm từ khác màu trong bản dịch `text`."""
        if region.needs_translation:
            return ()  # đang hiện bản dịch của chữ cũ
        links = self._links
        if links is None and self.links_provider is not None:
            links = self._links = self.links_provider(self._links_lang)
        key = (region.version, text, links is not None)
        known = self._tint_spots.get(region.region_id)
        if known is None or known[0] != key:
            spans = [(t.start, t.end) for t in colours]
            try:
                spots = matching_spans(region.source_text, spans, text, links)
            except Exception:  # noqa: BLE001 - lỗi model nháp: vẽ một màu như trước
                log.exception("Không tìm được chỗ các cụm từ có màu")
                spots = [None] * len(spans)
            known = (
                key,
                tuple(
                    (*spot, t.color)
                    for spot, t in zip(spots, colours, strict=True)
                    if spot is not None
                ),
            )
            self._tint_spots[region.region_id] = known
        return known[1]

    def _caption_view(
        self,
        region: TextRegion,
        rect: Rect,
        text: str,
        frame: np.ndarray,
        origin: Rect,
        regions: Sequence[TextRegion],
    ) -> RegionView | None:
        """Phụ đề có dải nền tối của trình phát: một tấm nền trơn phủ trọn dải, chữ vẫn nằm trong
        khung chữ gốc. None khi không thấy dải, vẽ như chữ thường."""
        key = (region.region_id, region.version, rect, origin)
        if self._plate is None or self._plate[0] != key:
            before = None
            if self._plate and self._plate[0][0] == key[0]:
                old = self._plate[0][2]
                # Khung chữ rộng thêm hay dời chỗ thì mép dải đo lại từ đầu.
                if max(abs(old.w - rect.w), abs(old.h - rect.h), abs(old.y - rect.y)) <= 4:
                    before = self._plate[1]
            local = rect.offset(-origin.x, -origin.y)
            look = keep_steady(before, find_plate(frame, local, max(1, region.rows)))
            fg = None if look is None else text_color(frame, local, look.color)
            self._plate = (key, look, fg)
        _, look, fg = self._plate
        if look is None or fg is None:
            return None
        plate = look.around(rect)
        if any(
            o.rect.intersection(plate) is not None and o.rect.intersection(rect) is None
            for o in regions
            if o is not region
        ):
            return None  # phủ cả dải thì đè lên chữ khác
        pad = cover_pad(rect.h)
        inner = Rect(rect.x - pad, rect.y - pad, rect.w + 2 * pad, rect.h + 2 * pad)
        grow = CAPTION_CORNER  # góc vuông của dải nằm gọn sau góc bo của tấm nền
        return RegionView(
            region.region_id,
            plate,
            text,
            look.color,
            fg,
            np.full((plate.h + 2 * grow, plate.w + 2 * grow, 3), look.color, np.uint8),
            pad=grow,
            text_rect=inner.intersection(plate),
            align=region.align,
        )

    # ----- luồng quét -----
    def _scan_loop(
        self,
        hwnd: int,
        lang: str,
        stop: threading.Event,
        wake: threading.Event,
        spot: bool = False,
    ) -> None:
        ocr: AdaptiveOcr | None = None
        grabber: FrameGrabber | None = None
        try:
            grabber = self._grab_factory()
            language = self._screen_language(lang) if spot else None
            if language is not None and not lang:
                self._wait_language(language, grabber, hwnd, stop)
                return
            ocr = AdaptiveOcr(self._ocr_factory(lang))
            pipeline = ScreenPipeline(
                ocr,
                tracker=self._tracker,
                ocr_lang=lang or None,
                follow_scroll=self.follow_scroll,
            )
            english = self.caption_marks if (lang or "en") == "en" else None
            pipeline.rolling.punctuate = SPOKEN_ENDS.get(lang or "", english)
            pipeline.rolling.reset()
            if self.subtitle_only:
                pipeline.subtitles = SubtitleLocator()
                pipeline.clock = self._clock
            api = self._scan_api or self.api
            topic = TopicWatcher()
            active: bool | None = None
            last_rect: Rect | None = None
            last_full = -math.inf
            # Giữa hai lần quét đầy đủ (có OCR), cứ `quick_s` lại xem nhanh chữ nào đã biến mất
            # (chuyển cảnh, đóng menu) để xoá bản dịch cũ ngay và quét lại liền, không đợi hết
            # nhịp quét.
            tick = min(self._quick_s, self._interval)
            while not stop.is_set():
                t0 = self._clock()
                if not api.alive(hwnd):
                    self._finish(stop, "Cửa sổ game đã đóng, đã tắt dịch cả cửa sổ")
                    break
                focused = not self.follow_focus or api.is_foreground(hwnd)
                rect = api.rect(hwnd) if focused else None
                now_active = rect is not None
                if now_active != active:
                    active = now_active
                    self.active_changed.emit(active)
                if topic.due(t0) and topic.look(self._title(api, hwnd), t0):
                    log.info("Cửa sổ đã sang nội dung khác: bỏ các câu vừa dịch khỏi ngữ cảnh")
                    self._topic_no += 1
                    self.recent.clear()
                    self._exchange.clear()
                    self.topic_changed.emit()
                if rect is not None:
                    full = rect != last_rect or t0 - last_full >= self._interval - 0.01
                    if not full and self._quick_once(pipeline, grabber, hwnd, rect, wake):
                        full = True
                    if full:
                        if self.follow_scroll and self._comic_provider is not None:
                            pipeline.comic = self._comic_detector()
                            self._comic_on = pipeline.comic is not None
                            pipeline.box_reader = self._box_reader(lang) if self._comic_on else None
                        self._scan_once(pipeline, grabber, hwnd, rect, last_rect, wake)
                        last_full = t0
                        if language is not None and self._look_language(language):
                            return  # giao diện bật lại bộ quét với tiếng mới
                    last_rect = rect
                stop.wait(max(0.02, self._tick(tick, t0) - (self._clock() - t0)))
        except Exception as e:  # noqa: BLE001 - báo lên giao diện thay vì chết lặng
            log.exception("Luồng quét cửa sổ lỗi")
            self._finish(stop, f"Lỗi khi quét cửa sổ game: {e}")
        finally:
            for res in (ocr, grabber):
                if res is not None:
                    try:
                        res.close()
                    except Exception:  # noqa: BLE001
                        log.exception("Đóng tài nguyên quét lỗi")

    @staticmethod
    def _title(api: WindowApi, hwnd: int) -> str:
        try:
            return api.title(hwnd)
        except Exception as e:  # noqa: BLE001 - cửa sổ vừa đóng: vòng sau `alive` lo
            log.debug("Không đọc được tên cửa sổ: %s", e)
            return ""

    def _screen_language(self, lang: str) -> ScreenLanguage | None:
        if self._spotter is None and self._spotter_factory is not None:
            self._spotter = self._spotter_factory()
        return None if self._spotter is None else ScreenLanguage(self._spotter, lang)

    def _look_language(self, language: ScreenLanguage) -> bool:
        """Khung vừa quét đã sang tiếng khác chưa. True: đã báo cho giao diện."""
        with self._lock:
            frame = self._frame
        if frame is None:
            return False
        texts = [r.source_text for r in self._tracker.regions()]
        found = language.look(frame, texts, self._clock())
        if found is None:
            return False
        self.language_spotted.emit(found)
        return True

    def _wait_language(
        self, language: ScreenLanguage, grabber: FrameGrabber, hwnd: int, stop: threading.Event
    ) -> None:
        """Chưa biết màn hình là tiếng gì: chỉ nhìn, chưa đọc, tới khi nhận ra."""
        api = self._scan_api or self.api
        while not stop.is_set():
            if not api.alive(hwnd):
                self._finish(stop, "Cửa sổ game đã đóng, đã tắt dịch cả cửa sổ")
                return
            rect = api.rect(hwnd) if not self.follow_focus or api.is_foreground(hwnd) else None
            grabbed = self._grab(grabber, hwnd, rect) if rect is not None else None
            found = language.look(grabbed[0], (), self._clock()) if grabbed is not None else None
            if found is not None:
                self.language_spotted.emit(found)
                return
            stop.wait(self._quick_s)

    def _tick(self, tick: float, now: float) -> float:
        """Số giây tới lần xem kế tiếp: ngắn hơn khi chữ trong game đang di chuyển."""
        return min(tick, MOVING_TICK_S) if now - self._followed_t < MOVING_TICK_FOR_S else tick

    def _comic_detector(self) -> ComicDetector | None:
        try:
            return self._comic_provider() if self._comic_provider is not None else None
        except Exception:  # noqa: BLE001 - bộ dò lỗi thì đọc như trang thường
            log.exception("Không lấy được bộ dò bong bóng thoại")
            return None

    def _box_reader(self, lang: str | None) -> BoxReader | None:
        if self._box_reader_provider is None:
            return None
        try:
            return self._box_reader_provider(lang or None)
        except Exception:  # noqa: BLE001 - bộ đọc lỗi thì đọc bằng OCR thường
            log.exception("Không lấy được bộ đọc lời thoại truyện tranh")
            return None

    def _covered(self, hwnd: int, rect: Rect) -> list[Rect]:
        """Phần cửa sổ game đang bị cửa sổ khác che. Lỗi khi hỏi Windows thì coi như không che."""
        fn = getattr(self._scan_api or self.api, "occluders", None)
        if fn is None:
            return []
        try:
            return covered_parts(fn(hwnd), rect)
        except OSError as e:
            log.debug("Không đọc được cửa sổ che game: %s", e)
            return []

    def _grab(
        self, grabber: FrameGrabber, hwnd: int, rect: Rect
    ) -> tuple[np.ndarray, Rect, list[Rect]] | None:
        try:
            frame, origin = grabber.grab(rect)
        except (ValueError, OSError) as e:
            log.warning("Không chụp được cửa sổ game: %s", e)
            return None
        covered = self._covered(hwnd, origin)
        if covered:
            mask_covered(frame, origin, covered)
        if covered != self._last_covered:
            self._last_covered = covered
            if covered:
                log.info("Có cửa sổ khác che game, bỏ qua phần bị che: %s", covered)
            if self.trace is not None:
                self.trace.write(
                    {"ev": "covered", "rects": [[r.x, r.y, r.w, r.h] for r in covered]}
                )
        return frame, origin, covered

    def _quick_once(
        self,
        pipeline: ScreenPipeline,
        grabber: FrameGrabber,
        hwnd: int,
        rect: Rect,
        wake: threading.Event,
    ) -> bool:
        """Xem nhanh, không OCR. True nếu có chữ đã biến mất hoặc trang web vừa cuộn (nên quét
        đầy đủ ngay: đọc phần chữ mới lộ ra)."""
        if not self._tracker.regions():
            return False
        grabbed = self._grab(grabber, hwnd, rect)
        if grabbed is None:
            return False
        frame, origin, covered = grabbed
        pipeline.fade_changed = False
        removed = pipeline.quick_check(frame, origin, hidden=covered)
        moved = list(pipeline.last_moved)
        if moved or pipeline.last_dy:
            self._saw_scroll(self._clock(), pipeline.last_dy)
        if pipeline.followed:
            self._followed_t = self._clock()
            moved += pipeline.followed
        if pipeline.fade_changed and not removed and not moved:
            # Chữ vừa chìm hẳn hoặc rõ lại: chỉ vẽ lại lớp dịch, không cần quét đầy đủ ngay.
            with self._lock:
                self._frame, self._origin = frame, origin
            self.regions_changed.emit()
            return False
        if not removed and not moved:
            return False
        with self._lock:
            self._frame, self._origin = frame, origin
            for rid in removed:
                self._settle.pop(rid, None)
        if self.trace is not None:
            self.trace.write({"ev": "quick", "rm": removed, "mv": moved})
        self.regions_changed.emit()
        wake.set()
        # Chữ trong game chỉ dời chỗ thì bản dịch đã đi theo: để OCR cho nhịp quét thường.
        return bool(removed) or bool(pipeline.last_moved)

    def _scan_once(
        self,
        pipeline: ScreenPipeline,
        grabber: FrameGrabber,
        hwnd: int,
        rect: Rect,
        last_rect: Rect | None,
        wake: threading.Event,
    ) -> None:
        grabbed = self._grab(grabber, hwnd, rect)
        if grabbed is None:
            return
        frame, origin, covered = grabbed
        moved = rect != last_rect
        dropped: list[int] = []
        if moved:
            # Cửa sổ di chuyển/đổi cỡ: toạ độ cũ sai hết, đọc lại từ đầu (câu cũ có trong cache).
            dropped = pipeline.reset()
        pipeline.fade_changed = False
        res = pipeline.scan(frame, origin, hidden=covered)
        now = self._clock()
        if pipeline.last_moved or pipeline.last_dy:
            self._saw_scroll(now, pipeline.last_dy)
        if pipeline.followed:
            self._followed_t = now
        with self._lock:
            self._frame, self._origin = frame, origin
            for rid in dropped:
                self._settle.pop(rid, None)
            for seg in res.segments:
                self._settle[seg.region_id] = (seg.version, now)
            for rid in res.removed:
                self._settle.pop(rid, None)
        self.stats["scans"] += 1
        trace = self.trace
        if trace is not None:
            trace.scan(
                frame,
                origin,
                res.scanned,
                res.segments,
                [*dropped, *res.removed],
                self._tracker.regions(),
                res.timings_ms,
                moved,
            )
        if res.segments:
            log.info(
                "Cửa sổ game: %d đoạn mới/đổi, %s",
                len(res.segments),
                {k: round(v) for k, v in res.timings_ms.items()},
            )
        if res.segments or res.removed or moved or pipeline.followed:
            self.regions_changed.emit()
            wake.set()
        elif pipeline.fade_changed:
            self.regions_changed.emit()

    # ----- luồng dịch -----
    def _translate_loop(
        self,
        ctx: TranslationContext,
        translator: str,
        stop: threading.Event,
        wake: threading.Event,
    ) -> None:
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
            wake.wait(timeout)
            wake.clear()
            if stop.is_set():
                break
            try:
                timeout = self._translate_step(service, self.ctx or ctx, stop)
            except Exception as e:  # noqa: BLE001
                log.exception("Dịch cả cửa sổ lỗi")
                self.notice.emit(f"Lỗi dịch: {e}", False)
                timeout = 5.0

    def _saw_scroll(self, now: float, dy: int = 0) -> None:
        """Trang vừa cuộn (luồng quét). Một lần cuộn kéo dài vài lần quét chỉ tính một lần."""
        if dy:
            self._scroll_dir = -1 if dy < 0 else 1
        if now - self._last_scroll_t > SCROLL_GESTURE_GAP_S:
            starts = [s for s in self._scroll_starts if now - s <= READING_BUSY_WINDOW_S]
            starts.append(now)
            self._scroll_starts = starts
        self._last_scroll_t = now

    def _reading_idle_needed(self, now: float) -> float:
        """Số giây trang phải đứng yên trước khi gọi model chính (khi đã có bản nháp)."""
        recent = sum(1 for s in list(self._scroll_starts) if now - s <= READING_BUSY_WINDOW_S)
        return READING_BUSY_IDLE_S if recent >= READING_BUSY_SCROLLS else READING_IDLE_S

    def _translate_step(
        self, service: TranslationService, ctx: TranslationContext, stop: threading.Event
    ) -> float:
        """Một vòng dịch. Trả về số giây nên chờ trước vòng sau (nếu không bị đánh thức)."""
        segments, settled, next_due = self._ready_segments(self._clock())
        idle = 0.5 if next_due is None else max(0.05, min(0.5, next_due - self._clock()))
        if not segments:
            return idle
        if self._comic_on:  # chữ tượng thanh tiếng Nhật tra bảng (TranslationService.lookup)
            ctx = replace(ctx, comic=True)
        # Bộ nhớ dịch tra ngay, không đợi chữ đứng yên: quay lại màn hình đã gặp (đóng mở menu,
        # chuyển qua lại các tab) là bản dịch hiện liền. Chỉ lượt gọi model mới đợi chữ đứng yên.
        rects = {r.region_id: r.rect for r in self._tracker.regions()}
        segments = [
            replace(s, before=self._exchange.before(s.text, rects[s.region_id]))
            if s.region_id in rects and is_short_reply(s.text)
            else s
            for s in segments
        ]
        cached, misses = service.lookup(segments, ctx)
        self._note_said(segments, cached, rects)
        accepted = [t for t in cached if self._tracker.accept(t)]
        self.stats["cache_hits"] += len(accepted)
        trace = self.trace
        if trace is not None and cached:
            hit = {(t.region_id, t.version) for t in cached}
            sent = [s for s in segments if (s.region_id, s.version) in hit]
            trace.translated(sent, cached, accepted, 0.0, cached=True)
        if accepted:
            self.regions_changed.emit()
        misses = [s for s in misses if (s.region_id, s.version) in settled]
        if not misses:
            return idle
        if self.follow_scroll and self._drafting:
            now = self._clock()
            quiet = now - self._last_scroll_t
            need = self._reading_idle_needed(now)
            if quiet < need:
                # Phụ đề chạy chữ của video trong trang không đợi trang đứng yên.
                misses = [s for s in misses if self._is_caption(s)]
                if not misses:
                    return max(0.05, need - quiet)
        wait = self.gate.wait_time(self._clock())
        if wait > 0:
            return min(1.0, wait)
        # Đọc trang: lô nhỏ để đoạn trên cùng hiện sớm thay vì đợi cả trang dịch xong.
        current = [s for s in misses if self._is_current(s)]
        chunk: tuple[Segment, _Chunked, list[int]] | None = None
        if self.follow_scroll:
            chars = READING_BATCH_CHARS.get(self.translator_name, READING_BATCH_CHARS_DEFAULT)
            state = self._chunked(current[0]) if current else None
            if state is not None:
                # Đoạn văn dài nhất trên cùng: dịch vài nhóm câu kế tiếp của nó, không cả đoạn.
                head = current[0]
                picked = self._pick_parts(service, ctx, head, state, chars)
                if not picked:
                    return 0.05
                chunk = (head, state, picked)
                batch = [
                    Segment(k, head.version, state.parts[i], head.kind)
                    for k, i in enumerate(picked)
                ]
            else:
                plain: list[Segment] = []
                for seg in current:  # dừng trước đoạn dài kế tiếp: nó đi đường riêng
                    if self._chunked(seg) is not None:
                        break
                    plain.append(seg)
                batch = take_batch(plain, min(self._batch_max, READING_BATCH), chars)
        else:
            batch = current[: self._batch_max]
        if current and self.gate.min_interval_s < CAPTION_SPARSE_S and self._is_caption(current[0]):
            # Câu phụ đề đang nói đi một mình, về cho kịp. Laptop 31/12, YouTube: đi chung lô với
            # 9-10 dòng thanh bên, dịch xong thì lời đã qua, 4 lượt chỉ 1 lượt kịp hiện. Gemini
            # (4 giây một lượt) thì vẫn gửi chung để khỏi phí lượt.
            batch, chunk = current[:1], None
        if chunk is None and len(batch) > 1:
            solo = [s for s in batch if (s.region_id, s.version) in self._solo]
            if solo:
                batch = solo[:1]
        if not batch:
            return idle
        keys = (
            [(chunk[0].region_id, chunk[0].version)]
            if chunk is not None
            else [(s.region_id, s.version) for s in batch]
        )
        for key in keys:
            self._attempts[key] = self._attempts.get(key, 0) + 1
        self.gate.on_call(self._clock())
        self.stats["model_calls"] += 1
        self.stats["model_segments"] += len(batch)
        recent = self.recent.lines(exclude={s.text for s in batch})
        nearby = self.nearby_labels([chunk[0]] if chunk is not None else batch)
        call_ctx = (
            replace(ctx, recent_lines=recent, screen_lines=nearby) if recent or nearby else ctx
        )
        t0, topic_no = time.perf_counter(), self._topic_no
        try:
            results = service.translate(batch, call_ctx)
        except TranslationError as e:
            # Phản hồi hỏng (JSON hỏng, model lặp chữ tới trần token) của một đoạn gửi riêng thì
            # tính là một lần thử: đoạn gây lỗi (mẩu OCR rác) thôi không gửi lại mãi, mỗi lần chặn
            # cả hàng dịch vài giây. Lô nhiều đoạn hỏng thì lần sau gửi riêng từng đoạn.
            bad = not (e.retryable or e.daily_quota or e.fatal)
            if bad and len(keys) > 1:
                self._solo.update(keys)
            if not bad or len(keys) > 1:
                for key in keys:  # lỗi tạm thời không tính là một lần thử của đoạn
                    self._attempts[key] = max(0, self._attempts.get(key, 1) - 1)
            delay = self.gate.on_error(self._clock(), e)
            log.warning("Dịch cả cửa sổ lỗi: %s (đợi %s s)", e, delay)
            if trace is not None:
                trace.error(f"{e} (đợi {delay} s)")
            if not stop.is_set():
                serious = math.isinf(delay) or self.gate.failures >= 3
                self.notice.emit(str(e), serious)
            return 1.0
        self.gate.on_success()
        self._solo.difference_update(keys)
        src = {s.region_id: s.text for s in batch}
        for t in results:
            if t.region_id in src and topic_no == self._topic_no:
                self.recent.add(src[t.region_id], t.text)
        if topic_no == self._topic_no and chunk is None:
            self._note_said(batch, results, rects)
        if chunk is not None:
            return self._finish_chunk(chunk, batch, results, t0, misses, idle)
        ok = [t for t in results if self._tracker.accept(t)]
        ms = (time.perf_counter() - t0) * 1000
        log.info(
            "Cửa sổ game: gửi %d đoạn, nhận %d, %.0f ms (lượt gọi thứ %d)",
            len(batch),
            len(ok),
            ms,
            self.stats["model_calls"],
        )
        if trace is not None:
            trace.translated(batch, results, ok, ms, cached=False)
        if ok:
            self.regions_changed.emit()
        return 0.05 if len(misses) > len(batch) else idle

    def _note_said(
        self, segments: list[Segment], done: list[Translation], rects: dict[int, Rect]
    ) -> None:
        text = {s.region_id: s.text for s in segments}
        for t in done:
            if t.region_id in rects and (
                is_sentence(said := text[t.region_id]) or said[-1] in ".!?"
            ):
                self._exchange.note(said, t.text, rects[t.region_id])

    # ----- đoạn văn dài dịch dần từng nhóm câu (đọc trang) -----
    def _chunked(self, seg: Segment) -> _Chunked | None:
        """Trạng thái dịch dần của một đoạn văn dài khi đọc trang; None nếu đoạn không cần chia."""
        if not self.follow_scroll or len(seg.text) <= LONG_TEXT_CHARS:
            return None
        with self._chunk_lock:
            state = self._chunks.get(seg.region_id)
        if state is None or state.version != seg.version or state.text != seg.text:
            parts = split_chunks(seg.text)
            n = len(parts)
            state = _Chunked(seg.version, seg.text, parts, [None] * n, [None] * n)
            alive = {r.region_id: r.version for r in self._tracker.regions()}
            with self._chunk_lock:
                for rid in [k for k, v in self._chunks.items() if alive.get(k) != v.version]:
                    del self._chunks[rid]
                self._chunks[seg.region_id] = state
        return state if len(state.parts) > 1 else None

    def _pick_parts(
        self,
        service: TranslationService,
        ctx: TranslationContext,
        seg: Segment,
        state: _Chunked,
        max_chars: int,
    ) -> list[int]:
        """Các nhóm câu liền nhau chưa có bản dịch thật, tới max_chars ký tự (ít nhất một nhóm).
        Nhóm đã có trong bộ nhớ dịch thì điền luôn, không gửi."""
        with self._chunk_lock:
            todo = [i for i, f in enumerate(state.final) if f is None]
        hit = False
        for i in todo:
            cached, _ = service.lookup([Segment(0, seg.version, state.parts[i], seg.kind)], ctx)
            if cached:
                with self._chunk_lock:
                    state.final[i] = cached[0].text
                hit = True
        if hit:
            if self._publish_chunks(seg.region_id, state):
                self.stats["cache_hits"] += 1
                self.regions_changed.emit()
            with self._chunk_lock:
                todo = [i for i, f in enumerate(state.final) if f is None]
        picked: list[int] = []
        total = 0
        for i in todo:
            size = len(state.parts[i])
            if picked and (i != picked[-1] + 1 or total + size > max_chars):
                break
            picked.append(i)
            total += size
        return picked

    def _publish_chunks(self, region_id: int, state: _Chunked) -> bool:
        """Ghép các nhóm câu rồi đưa vào tracker: đủ bản dịch thật thì là bản dịch thật, còn thiếu
        thì là bản nháp (nhóm chưa dịch giữ chữ gốc, vì lớp phủ che mất chữ gốc bên dưới)."""
        with self._chunk_lock:  # giữ khóa tới lúc ghi: hai luồng không ghi đè bản ghép mới hơn
            if all(f is not None for f in state.final):
                text = " ".join(f.strip() for f in state.final if f is not None)
                return self._tracker.accept(Translation(region_id, state.version, text))
            shown = [
                (f if f is not None else d if d is not None else p).strip()
                for f, d, p in zip(state.final, state.draft, state.parts, strict=True)
            ]
            if all(f is None and d is None for f, d in zip(state.final, state.draft, strict=True)):
                return False
            text = Translation(region_id, state.version, " ".join(shown))
            return self._tracker.accept(text, draft=True, refine=True)

    def _finish_chunk(
        self,
        chunk: tuple[Segment, _Chunked, list[int]],
        batch: list[Segment],
        results: list[Translation],
        t0: float,
        misses: list[Segment],
        idle: float,
    ) -> float:
        head, state, picked = chunk
        got = []
        with self._chunk_lock:
            for t in results:
                if 0 <= t.region_id < len(picked) and t.text.strip():
                    state.final[picked[t.region_id]] = t.text
                    got.append(t)
        published = bool(got) and self._publish_chunks(head.region_id, state)
        if got:  # mỗi nhóm dịch được là một bước tiến: không tính là một lần thử hỏng
            self._attempts.pop((head.region_id, head.version), None)
        ms = (time.perf_counter() - t0) * 1000
        log.info(
            "Cửa sổ game: đoạn dài %d, gửi %d/%d nhóm câu, nhận %d, %.0f ms (lượt gọi thứ %d)",
            head.region_id,
            len(batch),
            len(state.parts),
            len(got),
            ms,
            self.stats["model_calls"],
        )
        trace = self.trace
        if trace is not None:
            sent = Segment(head.region_id, head.version, " ".join(s.text for s in batch), head.kind)
            res = Translation(head.region_id, head.version, " ".join(t.text for t in got))
            trace.translated([sent], [res], [res] if published else [], ms, cached=False)
        if published:
            self.regions_changed.emit()
        with self._chunk_lock:
            left = any(f is None for f in state.final)
        return 0.05 if left or len(misses) > 1 else idle

    def nearby_labels(self, batch: list[Segment], limit: int = 4, max_chars: int = 40) -> list[str]:
        """Chữ ngắn đã dịch đang hiện gần các đoạn sắp gửi, dạng "gốc => dịch".

        Khung tên người nói thường không đổi giữa hai câu thoại (hoặc lấy ngay từ bộ nhớ dịch)
        nên không nằm trong lượt gửi; thiếu nó, model không biết ai đang nói để chọn xưng hô.
        """
        ids = {s.region_id for s in batch}
        anchors = [r.rect for s in batch if (r := self._tracker.get(s.region_id)) is not None]
        if not anchors:
            return []

        def dist(rect: Rect) -> float:
            cx, cy = rect.x + rect.w / 2, rect.center_y
            return min(abs(cx - (a.x + a.w / 2)) + abs(cy - a.center_y) for a in anchors)

        found = []
        for r in self._tracker.regions():
            if r.region_id in ids or r.needs_final or not r.translated_text:
                continue
            src = strip_footnotes(r.source_text).strip()
            vi = r.translated_text.strip()
            if not src or len(src) > max_chars or not worth_translating(src):
                continue
            found.append((dist(r.rect), src if src == vi else f"{src} => {vi}"))
        found.sort(key=lambda t: t[0])
        return [line for _, line in found[:limit]]

    def _ready_segments(
        self, now: float
    ) -> tuple[list[Segment], set[tuple[int, int]], float | None]:
        """Đoạn cần dịch; trong đó các đoạn (id, version) đã đứng yên đủ lâu để gọi model;
        kèm thời điểm đoạn kế tiếp sẽ đứng yên đủ lâu."""
        out: list[Segment] = []
        order: dict[int, tuple[int, int]] = {}
        captions: set[int] = set()
        settled: set[tuple[int, int]] = set()
        fresh: list[tuple[int, int]] = []  # vừa đứng yên
        next_due: float | None = None
        with self._lock:
            settle = dict(self._settle)
        arriving: list[Rect] = []  # chữ chưa đứng yên: đang hiện dần hoặc vừa đổi
        short: list[tuple[tuple[int, int], Rect, float]] = []
        for r in self._tracker.regions():
            if not r.needs_final:
                continue
            if self._attempts.get((r.region_id, r.version), 0) >= self._max_attempts:
                continue
            text = strip_footnotes(r.source_text)
            if not worth_translating(text):
                continue
            out.append(Segment(r.region_id, r.version, text, r.kind))
            order[r.region_id] = (r.rect.y, r.rect.x)
            if r.rolling:
                captions.add(r.region_id)  # đang nói: dịch trước mọi chữ khác
                # Phụ đề chạy chữ chỉ đổi khi có thêm một phần câu đã yên. Phần câu dở đã có bản
                # nháp thì đợi hết câu mới gọi model, đỡ hai ba lượt gọi cho mỗi câu. Model chỉ
                # được gọi thưa (Gemini 4 s một lượt) cũng đợi: phí lượt cho nửa câu thì câu trọn
                # vẹn không còn lượt.
                sparse = self.gate.min_interval_s >= CAPTION_SPARSE_S
                if not (r.partial and (self._drafting or sparse)):
                    settled.add((r.region_id, r.version))
                continue
            version, since = settle.get(r.region_id, (r.version, -math.inf))
            if is_growing(r):
                # Chữ đang hiện dần (hội thoại chạy từng chữ): lần đọc sau dài hơn đang chờ xác
                # nhận. Gọi model lúc này là phí một lượt cho câu dở dang mà kết quả sẽ bị bỏ;
                # với Gemini (4 s một lượt) câu đầy đủ phải chờ thêm tới hết lượt đó và hết giờ
                # hiện câu (cảnh game giả 24/12: câu thoại hiện 3 s không lần nào có bản dịch).
                due = now + self._settle_s
                next_due = due if next_due is None else min(next_due, due)
                arriving.append(r.rect)
            elif version == r.version and now - since < self._settle_s:
                due = since + self._settle_s
                next_due = due if next_due is None else min(next_due, due)
                arriving.append(r.rect)
            else:
                settled.add((r.region_id, r.version))
                if version == r.version and now - since < MOVING_HOLD_S:
                    fresh.append((r.region_id, r.version))
                if len(text) <= SPEAKER_HOLD_CHARS and version == r.version:
                    short.append(((r.region_id, r.version), r.rect, since))
        if arriving and now - self._followed_t < MOVING_HOLD_S:
            settled.difference_update(fresh)  # next_due đã có: lúc dòng đang hiện đứng yên
        if arriving and not self.follow_scroll:
            # Tên người nói hiện trước, lời thoại còn đang chạy từng chữ: gửi riêng cái tên là phí
            # một lượt gọi model, câu thoại phải chờ lượt sau (game_sim 25/12, tách "Guide" khỏi
            # lời thoại: câu thoại hiện 5,7 s không lúc nào có bản dịch). Chờ lời thoại đứng yên
            # rồi gửi cùng lô.
            for key, rect, since in short:
                if now - since < SPEAKER_HOLD_S and any(speaker_of(rect, b) for b in arriving):
                    settled.discard(key)
                    due = min(now + self._settle_s, since + SPEAKER_HOLD_S)
                    next_due = due if next_due is None else min(next_due, due)
        if self.follow_scroll:
            # Đọc trang (web, vùng chọn): dịch từ trên xuống, như người đọc.
            out.sort(key=lambda s: (s.region_id not in captions, order[s.region_id]))
        else:
            # Game: đoạn dài (hội thoại, nhiệm vụ) trước, chữ HUD ngắn sau.
            out.sort(key=lambda s: (s.region_id not in captions, -len(s.text)))
        return out, settled, next_due

    # ----- bản nháp -----
    def _draft_loop(self, ctx: TranslationContext, lang: str, stop: threading.Event) -> None:
        """Chữ vừa hiện ra (trang vừa cuộn) có bản nháp của bộ dịch nhanh ngay, không đợi trang
        đứng yên hay lượt gọi model chính đang chạy. Model chính dịch lại sau và thay vào đúng
        khung đó (vùng có bản nháp vẫn `needs_final`). Bộ dịch nhanh lỗi thì chỉ tắt bản nháp."""
        try:
            drafter = self._draft_factory(lang) if self._draft_factory is not None else None
        except Exception:  # noqa: BLE001
            log.exception("Không tạo được bộ dịch nhanh, bỏ bản nháp")
            return
        if drafter is None:
            return
        service = TranslationService(drafter, self._db_factory(), batch_size=DRAFT_GROUP)
        warm_up(drafter, ctx, lang)
        self._links = getattr(drafter, "links", None)
        busy = False
        while not stop.wait(0.0 if busy else DRAFT_POLL_S):
            job = self.draft_pick()
            busy = job is not None
            if job is None:
                continue
            t0 = time.perf_counter()
            try:
                results = service.translate(job.batch, ctx)
            except Exception as e:  # noqa: BLE001 - lỗi model nháp không được làm hỏng dịch chính
                log.warning("Bộ dịch nhanh lỗi, tắt bản nháp lượt này: %s", e)
                self._drafting = False
                return
            self._drafting = True
            if stop.is_set():
                return
            self.draft_apply(job, results, (time.perf_counter() - t0) * 1000)

    def draft_pick(self) -> _DraftJob | None:
        """Lượt nháp kế tiếp: đoạn (hoặc nhóm câu của đoạn dài) cần nháp trước nhất, kèm các đoạn
        ngắn liền sau nó; None nếu không còn gì. Tách khỏi vòng lặp để bản mô phỏng đọc web chạy
        được với đồng hồ giả."""
        batch = self._draft_candidates()
        if not batch:
            return None
        part = self._draft_part(batch[0])
        if part is not None:  # đoạn dài: nháp từng nhóm câu, hiện dần
            state, index = part
            return _DraftJob([Segment(batch[0].region_id, state.version, state.parts[index])], part)
        return _DraftJob(self._short_run(batch), None)

    def _short_run(self, batch: list[Segment]) -> list[Segment]:
        """Đoạn đầu của `batch` và các đoạn ngắn ngay sau nó, cộng lại tới CHUNK_CHARS ký tự.
        Gặp đoạn dài (nháp theo nhóm câu) hay đoạn không còn vừa thì dừng, giữ thứ tự đọc."""
        run, total = batch[:1], len(batch[0].text)
        for seg in batch[1:]:
            total += len(seg.text)
            if total > CHUNK_CHARS or self._chunked(seg) is not None:
                break
            run.append(seg)
        return run

    def draft_apply(
        self, job: _DraftJob, results: list[Translation], ms: float
    ) -> list[Translation]:
        """Đưa bản nháp vừa dịch lên vùng (vùng đã đổi chữ thì tracker bỏ). Trả về bản được nhận."""
        if job.part is not None:
            state, index = job.part
            with self._chunk_lock:
                for t in results:
                    state.draft[index] = t.text
            ok = [t for t in results if self._publish_chunks(t.region_id, state)] if results else []
        else:
            ok = [t for t in results if self._tracker.accept(t, draft=True)]
        self.stats["drafts"] += len(ok)
        log.debug("Bản nháp: %d/%d đoạn, %.0f ms", len(ok), len(job.batch), ms)
        trace = self.trace
        if trace is not None:
            trace.write(
                {
                    "ev": "draft",
                    "ids": [s.region_id for s in job.batch],
                    "ok": [t.region_id for t in ok],
                    "ms": round(ms, 1),
                }
            )
        if ok:
            self.regions_changed.emit()
        return ok

    def _draft_part(self, seg: Segment) -> tuple[_Chunked, int] | None:
        """Đoạn dài: nhóm câu kế tiếp chưa có bản dịch nào (để dịch nháp riêng nhóm đó)."""
        state = self._chunked(seg)
        if state is None:
            return None
        with self._chunk_lock:
            index = state.next_draft()
        return None if index is None else (state, index)

    def _draft_candidates(self) -> list[Segment]:
        """Vùng chưa có bản dịch nào cho chữ hiện tại (hoặc đoạn dài còn nhóm câu chưa có), từ
        trên xuống như người đọc.

        Vùng vừa đổi chút ít (OCR đọc lệch vài ký tự) vẫn đang hiện bản dịch cũ: để sau cùng.
        Laptop 24/12, màn hình ngoài 1920x1080 tỉ lệ 100%: 19 vùng mỗi khung, có vùng đổi version
        4 lần, luồng nháp bận 82/92 s mà chữ mới lộ ra phải đợi nháp tới 11-19 s."""
        later: list[Segment] = []
        leaving: list[Segment] = []
        out: list[Segment] = []
        exit_line = self._exit_line()
        for r in self._tracker.regions():  # đã xếp theo (y, x)
            if not r.needs_final:
                continue
            text = strip_footnotes(r.source_text)
            if not worth_translating(text):
                continue
            if not self.follow_scroll and not self._game_draftable(r, text):
                continue
            seg = Segment(r.region_id, r.version, text, r.kind)
            if not r.needs_translation and self._draft_part(seg) is None:
                continue  # đã có bản nháp đủ cả đoạn
            if r.needs_translation and r.stale_text is not None and not r.rolling:
                later.append(seg)
                continue
            if r.rolling:
                out.insert(0, seg)
                continue
            if exit_line is not None and (
                r.rect.bottom <= exit_line if self._scroll_dir < 0 else r.rect.y >= exit_line
            ):
                leaving.append(seg)
                continue
            out.append(seg)
            if len(out) >= DRAFT_GROUP:
                return out
        return out or (later + leaving)[:1]

    def _game_draftable(self, region: TextRegion, text: str) -> bool:
        """Game: câu đủ dài, chữ đã hiện xong, và chưa có bản dịch cũ đang hiện thay."""
        if region.rolling:
            return True
        cjk = sum("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7a3" for ch in text)
        if len(text.split()) < GAME_DRAFT_WORDS and cjk < GAME_DRAFT_CJK:
            return False
        if region.stale_text is not None or is_growing(region):
            return False
        with self._lock:
            version, since = self._settle.get(region.region_id, (region.version, -math.inf))
        return version != region.version or self._clock() - since >= GAME_DRAFT_SETTLE_S

    def _exit_line(self) -> int | None:
        """Đang cuộn: toạ độ màn hình của mép dải sắp trôi ra (vùng nằm hẳn bên kia mép thì nháp
        sau cùng). None khi trang đứng yên hoặc không theo cuộn: nháp từ trên xuống như cũ."""
        if not self.follow_scroll or not self._scroll_dir:
            return None
        if self._clock() - self._last_scroll_t > SCROLL_DRAFT_WINDOW_S:
            return None
        with self._lock:
            frame, origin = self._frame, self._origin
        if frame is None or origin is None:
            return None
        h = frame.shape[0]
        band = round(EXIT_BAND * h)
        return origin.y + band if self._scroll_dir < 0 else origin.y + h - band

    def _is_caption(self, seg: Segment) -> bool:
        region = self._tracker.get(seg.region_id)
        return region is not None and region.rolling

    def _is_current(self, seg: Segment) -> bool:
        region = self._tracker.get(seg.region_id)
        return region is not None and region.version == seg.version

    def _finish(self, stop: threading.Event, reason: str) -> None:
        if stop.is_set():
            return
        stop.set()
        self._wake.set()
        log.info(reason)
        self.finished.emit(reason)
