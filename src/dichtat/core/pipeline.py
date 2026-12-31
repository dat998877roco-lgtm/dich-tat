"""Pipeline quét liên tục dùng chung cho "quét liên tục một vùng" và Game Translator.

Một bước gồm hai nửa, tách ra để chạy ở hai luồng khác nhau:

- `scan(frame, origin)`: frame diff -> OCR vùng thay đổi -> gom khối -> cập nhật tracker.
  Trả về các đoạn cần dịch (đã kèm version). Nhanh, chạy ở luồng quét.
- `translate(segments)`: cache/model -> chỉ nhận kết quả còn đúng version (stale guard).
  Chậm (mạng), chạy ở luồng dịch.

Cả hai không phụ thuộc Windows, nên test được bằng ảnh giả + OCR giả + Translator giả.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from dichtat.context.ui_words import ui_word_translation
from dichtat.core.comic import BoxReader, ComicBox, read_comic
from dichtat.core.follow import Look, altered, find_all, take_look, to_gray
from dichtat.core.frame_diff import changed_regions, merge_overlapping
from dichtat.core.grouping import group_lines, line_ink
from dichtat.core.inline_icons import join_icons, keep_icons, number_icons
from dichtat.core.key_hints import without_keys
from dichtat.core.models import (
    OcrLine,
    Rect,
    Segment,
    TextBlock,
    TextRegion,
    Translation,
    TranslationContext,
)
from dichtat.core.page_layout import LeadingMemory
from dichtat.core.presence import (
    InkSignature,
    ink_light,
    ink_rms,
    ink_signature,
    ink_verdict,
    worth_tracking,
)
from dichtat.core.rolling import RollingCaptions
from dichtat.core.scroll import STEP as SCROLL_STEP
from dichtat.core.scroll import estimate_scroll, gray_small
from dichtat.core.service import TranslationService
from dichtat.core.subtitle_roi import SubtitleLocator, subtitle_boxes
from dichtat.core.tracker import Presence, RegionTracker, overlap
from dichtat.engines.ocr.base import OcrEngine


@dataclass(slots=True)
class ScanResult:
    segments: list[Segment]
    removed: tuple[int, ...]
    scanned: list[Rect]  # toạ độ trong khung hình
    timings_ms: dict[str, float] = field(default_factory=dict)


# Ảnh tại chỗ vùng chữ (xám, 0-255) đổi trung bình dưới mức này: coi như không đổi; từ mức
# GONE trở lên: chữ đã biến mất. Đo trên khung hình thu nhỏ theo ô nên ít nhạy với hạt sáng lẻ.
SAME_DIFF = 8.0
GONE_DIFF = 40.0
# Tương quan (NCC) giữa ảnh thu nhỏ lúc đọc và bây giờ dưới mức này là chữ đã mất, dù nét
# còn hơi giống hay độ sáng chỉ đổi vừa: phát lại vết Master Duel 24/12, 'Not Set' mất mà sau
# lưng là tranh lá bài nhiều nét (NCC 0,16-0,21, độ sáng 55 -> 35) nằm lại 2,9 s; 'TING' mất trên
# nền vạch xiên (NCC 0,29 -> 0,05). Chữ còn mà màn tối đi thì NCC vẫn gần 1.
GONE_NCC = 0.35
NCC_MIN_STD = 6.0  # ảnh lúc đọc phẳng hơn mức này thì NCC không đáng tin, không dùng
NCC_FLAT_STD = 2.0  # bây giờ phẳng hẳn (chữ mất, còn nền trơn) thì coi như không còn tương quan
LOW_NCC_CONFIRM = 2  # kiểm tra nhanh (không OCR): cần chừng này lần thấp liền nhau mới xoá
# Nét chữ chỉ còn chừng này phần độ đậm lúc rõ nhất: chữ bị che mờ (bảng lá bài trong mờ 90% trượt
# đè lên: ~0,10) hoặc mờ dần, ẩn bản dịch. Chữ nhấp nháy (~0,4) vẫn hiện.
FADED_INK = 0.22
# Trừ khi cả nền cũng tối đi gần đúng tỉ lệ đó: màn tối lại khi game mở hộp thoại. Master Duel tối
# còn 0,19-0,27 (vết thật B 25/12: hộp 'Item Obtained', 'Deck Reset'); ẩn ở đó làm bản dịch của cả
# màn nền chớp mỗi lần mở/đóng hộp (chớp 11 -> 34). Dưới DIM_FLOOR thì chữ gần như không còn thấy:
# vẫn ẩn. Nền quá tối (dưới DIM_MIN_LIGHT mức xám) thì tỉ lệ độ sáng không tin được: theo nét.
DIM_FLOOR = 0.12
DIM_LIGHT_RATIO = 2.0  # nền tụt không ít hơn nét quá chừng này lần: coi là màn tối đi
DIM_MIN_LIGHT = 12.0
# Màn tối đi, xét cả màn: so với lần xét trước, phần lớn vùng chữ (ít nhất DIM_STEP_SHARE, tối thiểu
# DIM_STEP_MIN vùng) cùng tụt một tỉ lệ (chênh nhau trong DIM_STEP_SPREAD lần quanh trung vị) và
# tỉ lệ đó dưới DIM_STEP_DOWN. Các vùng đó nhớ hệ số tối, ngưỡng ẩn nhân theo. Cần vì độ đậm lúc
# rõ nhất của từng vùng hay bị đẩy cao (nút được chọn, vệt sáng): vết B 25/12, 'Related Cards' và
# 'Generate' tụt còn 0,08-0,09 lần lúc rõ nhất dù cả màn chỉ tối còn 0,2-0,27 so với khung trước.
DIM_STEP_MIN = 3
DIM_STEP_SHARE = 0.6
DIM_STEP_SPREAD = 1.4
DIM_STEP_DOWN = 0.75
# Nét rõ lại tới chừng này lần mức ngay trước khi tối: hết tối, bỏ hệ số. So với mức trước khi tối
# chứ không với lúc rõ nhất: nút xám chỉ rõ 0,4 lần lúc rõ nhất (vết B 25/12), còn màn tối nhẹ một
# nấc (0,7) vẫn trên 0,5 lần lúc rõ nhất mà chưa hết tối.
DIM_RECOVER = 0.8
DIM_DARK = 0.1  # tối hơn thế (màn gần đen): không còn đọc được, ẩn như thường


def _common_step(steps: list[tuple[int, float]]) -> tuple[float, list[tuple[int, float]]]:
    """Tỉ lệ đổi trung vị và các vùng đổi gần tỉ lệ đó (trong DIM_STEP_SPREAD lần); danh sách rỗng
    nếu chúng không đủ phần lớn (DIM_STEP_SHARE, tối thiểu DIM_STEP_MIN vùng)."""
    if len(steps) < DIM_STEP_MIN:
        return 1.0, []
    ratios = sorted(step for _, step in steps)
    mid = ratios[len(ratios) // 2]
    together = [
        (rid, step) for rid, step in steps if mid / DIM_STEP_SPREAD <= step <= mid * DIM_STEP_SPREAD
    ]
    if len(together) < max(DIM_STEP_MIN, DIM_STEP_SHARE * len(steps)):
        return mid, []
    return mid, together


def _dimmed(ratio: float, light: float | None, peak_light: float | None) -> bool:
    """Nét chìm còn `ratio` lần lúc rõ nhất vì cả màn tối đi (nền tụt gần đúng tỉ lệ đó), không
    phải vì chữ bị bảng trong mờ đè hay đang mờ dần (nền gần như giữ nguyên)."""
    if light is None or peak_light is None or peak_light < DIM_MIN_LIGHT or ratio < DIM_FLOOR:
        return False
    return light / peak_light <= DIM_LIGHT_RATIO * ratio


def signature_ncc(old: np.ndarray, cur: np.ndarray) -> float | None:
    """Độ lớn tương quan chuẩn hoá của hai ảnh thu nhỏ cùng cỡ (0..1), None nếu không so được.
    Lấy trị tuyệt đối: nút đổi màu ngược (nền xanh lá chữ đen -> nền xanh dương chữ trắng, laptop
    24/12 'Discovery') cho NCC -0,97 mà chữ vẫn còn."""
    if old.shape != cur.shape or old.size < 4:
        return None
    a = old - old.mean()
    sa = float(np.sqrt((a * a).mean()))
    if sa < NCC_MIN_STD:
        return None
    b = cur - cur.mean()
    sb = float(np.sqrt((b * b).mean()))
    if sb < NCC_FLAT_STD:
        return 0.0
    return abs(float((a * b).mean() / (sa * sb)))


PENDING_PAD = 8  # nới khung vùng chữ chờ xác nhận khi đọc lại
# Bản dịch của vùng vừa bị kiểm tra nhanh xoá được nhớ chừng này giây: dòng phụ đề vừa nhảy lên
# làm ảnh chỗ cũ đổi, vùng bị xoá ngay trước lần quét nhận ra phụ đề chạy chữ.
RECENT_GONE_S = 1.0
PIECES_KEPT = 64  # số mẩu chữ cạnh hình phím nhớ lại

# Chữ trong game dời chưa quá chừng này điểm ảnh, hoặc chừng này lần chiều cao khung, thì khung đứng
# yên: nút đung đưa, phồng nhẹ không làm bản dịch rung theo. Bằng mức của tracker lúc đọc lại.
STILL_PX = 4
STILL_RATIO = 0.15

# Chữ trông như đổi một phần thì đọc lại; đọc ra vẫn chữ cũ thì nghỉ, mỗi lần gấp đôi.
RECHECK_MIN_S = 1.0
RECHECK_MAX_S = 8.0


SCROLL_MARGIN = 40  # điểm ảnh: nới dải mới lộ ra sau khi cuộn để đọc trọn dòng vắt qua mép
HIDDEN_EDGE = 6  # chữ cách mép phần bị che dưới mức này coi như bị che một phần (bằng phần
# nới tối đa của khung che, để khung che không lấn sang cửa sổ khác)


def touches_hidden(rect: Rect, hidden: Sequence[Rect], edge: int = HIDDEN_EDGE) -> bool:
    """`rect` chạm (hoặc sát mép) phần bị cửa sổ khác che."""
    grown = Rect(rect.x - edge, rect.y - edge, rect.w + 2 * edge, rect.h + 2 * edge)
    return any(grown.intersection(h) is not None for h in hidden)


def _padded(rect: Rect, w: int, h: int, pad: int = PENDING_PAD) -> Rect | None:
    """`rect` (toạ độ khung hình) nới `pad` mỗi phía, cắt theo khung w x h. None nếu ra ngoài."""
    x0, y0 = max(0, rect.x - pad), max(0, rect.y - pad)
    x1, y1 = min(w, rect.right + pad), min(h, rect.bottom + pad)
    return Rect(x0, y0, x1 - x0, y1 - y0) if x1 > x0 and y1 > y0 else None


def region_signature(frame: np.ndarray, rect: Rect) -> np.ndarray | None:
    """Ảnh xám thu nhỏ của vùng chữ (mỗi ô khoảng 1/6 chiều cao chữ) để so giữa các lần quét."""
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x), max(0, rect.y)
    x1, y1 = min(w, rect.right), min(h, rect.bottom)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    patch = frame[y0:y1, x0:x1]
    gray = patch[:, :, :3].mean(axis=2) if patch.ndim == 3 else patch.astype(np.float32)
    cell = max(2, (y1 - y0) // 6)
    gh, gw = max(1, (y1 - y0) // cell), max(1, (x1 - x0) // cell)
    gray = gray[: gh * cell, : gw * cell]
    if gray.shape[0] < cell or gray.shape[1] < cell:
        return gray.mean(keepdims=True).reshape(1, 1).astype(np.float32)
    return gray.reshape(gh, cell, gw, cell).mean(axis=(1, 3)).astype(np.float32)


def default_priority(region: TextRegion) -> tuple[int, int]:
    """Ưu tiên tạm thời khi chưa có bộ phân loại nội dung (GT-D).

    Đoạn dài (thường là hội thoại, nhiệm vụ, thông báo) dịch trước HUD ngắn.
    Cùng độ dài thì vùng ở trên dịch trước.
    """
    return (-len(region.source_text), region.rect.y)


# Chế độ truyện tranh: khung hình đổi ít hơn chừng này phần diện tích (ảnh động quảng cáo, nút
# nhấp nháy) vẫn coi là trang đứng yên để đọc.
COMIC_STILL_AREA = 0.015


_VERDICT = {
    "same": Presence.SAME,
    "changed": Presence.CHANGED,
    "gone": Presence.GONE,
    "unsure": Presence.UNSURE,
}


class ComicDetector(Protocol):
    def detect(self, image: np.ndarray) -> list[ComicBox]: ...


class ScreenPipeline:
    def __init__(
        self,
        ocr: OcrEngine,
        service: TranslationService | None = None,
        tracker: RegionTracker | None = None,
        ocr_lang: str | None = None,
        diff_cell: int = 32,
        diff_threshold: float = 6.0,
        priority: Callable[[TextRegion], tuple[int, int]] = default_priority,
        follow_scroll: bool = False,
    ) -> None:
        self._ocr = ocr
        self._service = service
        self.tracker = tracker or RegionTracker()
        self._ocr_lang = ocr_lang
        self._diff_cell = diff_cell
        self._diff_threshold = diff_threshold
        self._priority = priority
        self._prev: np.ndarray | None = None
        # Ảnh thu nhỏ từng vùng chữ ở lần cuối thấy chữ đó (toạ độ trong khung hình)
        self._sigs: dict[int, np.ndarray] = {}
        # Nét chữ từng vùng ở lần cuối thấy chữ đó: xét chữ còn hay mất (core/presence.py). Ảnh thu
        # nhỏ (_sigs) chỉ còn dùng để dời vùng theo trang cuộn.
        self._inks: dict[int, InkSignature] = {}
        self._low_ncc: dict[int, int] = {}  # vùng -> số lần liền tương quan ảnh thu nhỏ thấp
        # Game: ảnh từng vùng lúc đọc, để tìm lại khi chữ dời chỗ (core/follow.py).
        self._looks: dict[int, Look] = {}
        self._recheck: dict[int, tuple[float, float]] = {}  # id -> (lúc được đọc lại, lần nghỉ)
        # Dời bản dịch theo chữ trong game: tắt, vì trên Master Duel nhãn nhảy sang chỗ khác hẳn
        # (đo trên vết thật 31/12: 1 lần xê dịch thành 35). tools/replay_trace.py --follow để thử.
        self.follow_moves = False
        self.followed: list[int] = []  # id vùng vừa dời theo chữ ở lần xem gần nhất
        # vùng -> (độ đậm nét lớn nhất từng thấy (ink rms), độ sáng nền lúc đó)
        self._peak: dict[int, tuple[float, float | None]] = {}
        self._last_ink: dict[int, float] = {}  # vùng -> độ đậm nét ở lần xét màn tối trước
        # vùng -> (hệ số màn tối đi, độ đậm so với lúc rõ nhất ngay trước khi tối); không có: sáng
        self._dim: dict[int, tuple[float, float]] = {}
        self.fade_changed = False  # có vùng vừa chìm hẳn hoặc rõ lại (cần vẽ lại lớp dịch)
        # Dời bản dịch theo khi trang cuộn (đọc web): khung xám thu nhỏ lần trước, các dải mới
        # lộ ra phải OCR ở lần quét tới, id vùng vừa dời ở lần gọi gần nhất.
        self.follow_scroll = follow_scroll
        self._leading = LeadingMemory()
        self._scroll_gray: np.ndarray | None = None
        self._scroll_origin: Rect | None = None
        self._force: list[Rect] = []
        # Chỗ có chữ đang bị cửa sổ khác che (toạ độ khung hình): hết bị che thì đọc lại.
        self._under_cover: list[Rect] = []
        # Vùng không dời theo được lúc cuộn: lần quét tới OCR lại chỗ đó, và OCR không thấy chữ
        # của vùng thì bỏ vùng, không hỏi ảnh thu nhỏ (đoạn văn nào thu nhỏ cũng na ná nhau, vùng
        # cũ được coi là "vẫn còn" rồi nằm đè lên trang đã cuộn đi: laptop 24/12, 7 giây).
        self._doubt: set[int] = set()
        self.last_moved: list[int] = []
        self.last_dy = 0  # độ cuộn thấy ở lần gọi gần nhất (0: không cuộn), kể cả khi chưa có vùng
        self.scrolls = 0
        # Chế độ truyện tranh: dò vùng lời thoại rồi gom chữ theo vùng, chỉ khi trang đứng yên.
        self.comic: ComicDetector | None = None
        # Bộ đọc cả một lời thoại (truyện Nhật: engines/ocr/manga_ocr.py), None: OCR cả màn hình.
        self.box_reader: BoxReader | None = None
        self._comic_dirty = True
        # "Chỉ dịch phụ đề" (game, video): tự tìm vùng phụ đề, chỉ theo dõi chữ trong vùng đó.
        self.subtitles: SubtitleLocator | None = None
        self.clock: Callable[[], float] = time.monotonic
        # Phụ đề chạy chữ (video có phụ đề tự tạo): cả hộp là một vùng, dịch theo câu.
        self.rolling = RollingCaptions()
        self._rolling_id: int | None = None
        self._pieces: dict[tuple, list[OcrLine]] = {}  # chữ cạnh các hình phím đã đọc
        self._whole: list[tuple[Rect, Rect]] = []  # (khung đã bỏ hình phím, khung lúc vừa đọc)
        self._recent_gone: list[tuple[float, Rect, str]] = []  # (lúc xoá, khung, bản dịch)

    def reset(self) -> list[int]:
        """Quên khung trước và mọi vùng (khi đổi cửa sổ hoặc tắt chế độ)."""
        self._prev = None
        self._sigs.clear()
        self._inks.clear()
        self._peak.clear()
        self._last_ink.clear()
        self._dim.clear()
        self._scroll_gray = None
        self._force = []
        self._under_cover = []
        self._recent_gone = []
        self._whole = []
        self._looks.clear()
        self._recheck.clear()
        self.followed = []
        self._doubt.clear()
        self._comic_dirty = True
        self._leading = LeadingMemory()
        self.last_moved = []
        self.rolling.reset()
        self._rolling_id = None
        return self.tracker.clear()

    def _follow_scroll(self, frame: np.ndarray, origin: Rect) -> list[int]:
        """Trang vừa cuộn: dời khung các vùng chữ đã cuộn theo, giữ nguyên bản dịch (id ở
        `last_moved`). Vùng đứng yên (thanh đầu trang) giữ chỗ; vùng không khớp ở đâu cả để cho
        kiểm tra thường quyết định (biến mất thì xoá). Trả về id vùng đã cuộn ra khỏi khung
        (đã xoá)."""
        self.last_moved = []
        self.last_dy = 0
        if not self.follow_scroll:
            return []
        gray = gray_small(frame)
        prev, prev_origin = self._scroll_gray, self._scroll_origin
        self._scroll_gray, self._scroll_origin = gray, origin
        if prev is None or prev_origin != origin:
            return []
        d = estimate_scroll(prev, gray)
        if not d:
            return []
        dy = -d * SCROLL_STEP  # chữ chạy lên d hàng ảnh thu nhỏ: khung đi lên d*STEP điểm ảnh
        self.last_dy = dy
        if not self.tracker.regions():
            return []
        h, w = frame.shape[:2]
        moved: list[int] = []
        out: list[int] = []
        # Vùng không dời theo được: lần quét tới phải OCR lại đúng chỗ đó. Khung so sánh bị dời
        # theo trang (bên dưới) nên chỗ đó trông "không đổi" và không bao giờ được đọc lại:
        # laptop 24/12, một đoạn văn nằm đè lên tranh minh hoạ 9 giây trong lúc trang trôi đi.
        recheck: list[Rect] = []
        doubt: set[int] = set()
        frame_rect = Rect(0, 0, w, h)
        for region in self.tracker.regions():
            if region.rolling:
                continue  # hộp phụ đề của video tự tìm lại chỗ của nó (core/rolling.py)
            old = self._sigs.get(region.region_id)
            local = region.rect.offset(-origin.x, -origin.y)
            if old is None:
                if (part := local.intersection(frame_rect)) is not None:
                    recheck.append(part)
                    doubt.add(region.region_id)
                continue
            target = local.offset(0, dy)
            if target.y < 0 or target.bottom > h:
                # Cuộn ra khỏi khung, hẳn hay một phần: bỏ vùng. Phần còn thấy được đọc lại thành
                # vùng mới (bản dịch cả đoạn không còn khớp phần chữ còn lại; laptop 24/12: đoạn
                # 1.711 ký tự vắt qua mép trên nằm đè lên đoạn mới gần 6 giây).
                out.append(region.region_id)
                if (part := target.intersection(frame_rect)) is not None:
                    recheck.append(part)
                continue
            here = region_signature(frame, target)
            stay = region_signature(frame, local)
            d_move = (
                float(np.abs(here - old).mean())
                if here is not None and here.shape == old.shape
                else math.inf
            )
            d_stay = (
                float(np.abs(stay - old).mean())
                if stay is not None and stay.shape == old.shape
                else math.inf
            )
            if d_move < SAME_DIFF * 1.5 and d_move <= d_stay:
                region.rect = region.rect.offset(0, dy)
                if region.pending_rect is not None:
                    region.pending_rect = region.pending_rect.offset(0, dy)
                self._sigs[region.region_id] = here
                self._set_ink(region.region_id, frame, target)
                moved.append(region.region_id)
            elif d_stay >= GONE_DIFF:
                out.append(region.region_id)  # chỗ cũ giờ là thứ khác hẳn: chữ đã trôi đi
            else:
                # Đứng yên thật (thanh đầu trang) hay không khớp vì ảnh thu nhỏ của đoạn văn nhiều
                # dòng trông giống dòng bên cạnh: đọc lại cho chắc, chữ đứng yên thì OCR ra y cũ.
                recheck.append(local)
                doubt.add(region.region_id)
        gone = self.tracker.remove(out)
        self._forget(gone)
        if moved:
            self.scrolls += 1
            # Khung so sánh của lần quét đầy đủ cũng dời theo: lần quét tới chỉ OCR dải mới lộ
            # ra ở mép thay vì cả trang.
            if self._prev is not None and self._prev.shape == frame.shape and abs(dy) < h:
                shifted = frame.copy()
                k = abs(dy)
                # Dải mới lộ ra, nới thêm SCROLL_MARGIN để dòng nằm vắt qua mép (trước đó chỉ
                # thấy một nửa nên chưa đọc) được đọc trọn.
                m = min(h, k + SCROLL_MARGIN)
                if dy < 0:
                    shifted[: h - k] = self._prev[k:]
                    self._force.append(Rect(0, h - m, w, m))
                else:
                    shifted[k:] = self._prev[: h - k]
                    self._force.append(Rect(0, 0, w, m))
                self._prev = shifted
        self._force.extend(recheck)
        self._doubt |= doubt - set(gone)
        self.last_moved = moved
        return gone

    def _presence(self, frame: np.ndarray, origin: Rect, confirm: int = 1):  # noqa: ANN202
        """Xét chữ của một vùng còn ở chỗ đó không, bằng nét chữ (không bằng độ sáng: màn tối đi
        lúc mở hộp thoại không phải chữ mất, chữ thay bằng chữ khác cùng màu thì là mất).

        Nét không chắc (chỉ "changed") thì xét thêm ảnh thu nhỏ: độ sáng đổi hẳn, hoặc tương quan
        thấp `confirm` lần liền (kiểm tra nhanh cần 2 để một chớp sáng không xoá nhầm; lúc quét
        đầy đủ OCR đã không thấy chữ nên một lần là đủ), thì là mất."""

        def thumb(region: TextRegion, local: Rect) -> tuple[Presence, float | None]:
            old = self._sigs.get(region.region_id)
            cur = region_signature(frame, local)
            if old is None or cur is None or old.shape != cur.shape:
                return Presence.UNSURE, None
            diff = float(np.abs(cur - old).mean())
            ncc = signature_ncc(old, cur)
            if diff < SAME_DIFF:
                return Presence.SAME, ncc
            if diff >= GONE_DIFF:
                return Presence.GONE, ncc
            return Presence.CHANGED, ncc

        def low_ncc(rid: int, ncc: float | None) -> bool:
            if ncc is None or ncc >= GONE_NCC:
                self._low_ncc.pop(rid, None)
                return False
            self._low_ncc[rid] = self._low_ncc.get(rid, 0) + 1
            return self._low_ncc[rid] >= confirm

        def check(region: TextRegion) -> Presence:
            local = region.rect.offset(-origin.x, -origin.y)
            ink = self._inks.get(region.region_id)
            verdict = None if ink is None else _VERDICT[ink_verdict(ink, frame, local)]
            if ink is not None and verdict is not Presence.GONE:
                rms = ink_rms(ink, frame, local)
                if rms is not None:
                    self._fade(region, rms, ink_light(frame, local))
            if verdict is Presence.SAME or verdict is Presence.GONE:
                self._low_ncc.pop(region.region_id, None)
                return verdict
            seen, ncc = thumb(region, local)
            if seen is Presence.GONE:
                return Presence.GONE
            # Tương quan chỉ dùng khi nét đã nói "changed": vệt sáng quét qua chữ mờ cũng làm NCC
            # tụt (0,28-0,36) nhưng nét vẫn "same" nên không tới đây.
            if verdict is Presence.CHANGED and low_ncc(region.region_id, ncc):
                return Presence.GONE
            if verdict is None:
                # Vùng không có nét để so (khối màu phẳng, chữ quá mờ): so độ sáng như trước.
                return seen
            return verdict

        return check

    def _set_ink(self, rid: int, frame: np.ndarray, local: Rect) -> None:
        sig = ink_signature(frame, local)
        if sig is None:
            self._inks.pop(rid, None)
            return
        region = self.tracker.get(rid)
        old = self._inks.get(rid)
        same_shape = old is not None and old.detail.shape == sig.detail.shape
        if region is not None:
            # Đo độ đậm ở đúng chỗ nét của lần đọc trước: nét mới của chữ đã chìm lấy 30% điểm
            # đậm nhất trong khung, dễ là nét chữ của bảng vừa trượt sát vào (cảnh game giả 24/12:
            # 'Fusion Festival' dưới bảng lá bài, nét 'Dark Magician' lấn vào mép trên khung).
            level = ink_rms(old, frame, local) if same_shape else sig.rms
            self._fade(region, sig.rms if level is None else level, ink_light(frame, local))
        if region is not None and region.faded and same_shape:
            return  # giữ nét lúc còn rõ để so: nét chìm thì mask lẫn cả nền
        self._inks[rid] = sig
        # Mốc so màn tối đo bằng nét mới trên chính khung này: màn tối dần nhiều nấc (hộp 'Deck
        # Reset' 25/12: 0,745 rồi 0,265 cách nhau 0,25 s, có lần quét đọc lại ở giữa) vẫn so được.
        self._last_ink[rid] = sig.rms

    def _fade(self, region: TextRegion, rms: float, light: float | None = None) -> None:
        """Ghi độ đậm nét hiện tại của vùng: chìm dưới FADED_INK lần lúc rõ nhất thì ẩn bản dịch,
        rõ lại thì hiện lại (bản dịch vẫn giữ, không phải dịch lại). Cả nền tối đi theo (màn tối
        khi mở hộp thoại) thì không ẩn, xem DIM_FLOOR."""
        peak, peak_light = self._peak.get(region.region_id, (0.0, None))
        if rms >= peak:
            peak, peak_light = rms, light
            self._peak[region.region_id] = (peak, peak_light)
        ratio = rms / peak if peak > 0 else 1.0
        dim, before = self._dim.get(region.region_id, (1.0, 0.0))
        if dim < 1.0 and ratio >= DIM_RECOVER * before:
            self._dim.pop(region.region_id, None)
            dim = 1.0
        limit = FADED_INK * (dim if dim >= DIM_DARK else 1.0)
        faded = ratio < limit and not _dimmed(ratio, light, peak_light)
        if faded != region.faded:
            region.faded = faded
            self.fade_changed = True

    def _screen_dim(self, frame: np.ndarray, origin: Rect) -> None:
        """Gọi một lần mỗi khung (quét, kiểm tra nhanh), trước mọi lần xét chìm: phần lớn vùng chữ
        cùng tụt một tỉ lệ so với lần trước là cả màn tối đi (game mở hộp thoại), các vùng đó
        nhớ hệ số tối (xem DIM_STEP_MIN); cùng sáng lại một tỉ lệ thì bỏ dần hệ số."""
        steps: list[tuple[int, float]] = []
        last_seen: dict[int, float] = {}
        for region in self.tracker.regions():
            rid = region.region_id
            ink = self._inks.get(rid)
            rms = (
                None
                if ink is None
                else ink_rms(ink, frame, region.rect.offset(-origin.x, -origin.y))
            )
            if rms is None:
                self._last_ink.pop(rid, None)
                continue
            last = self._last_ink.get(rid)
            self._last_ink[rid] = rms
            if last is not None and last > 1e-3:
                steps.append((rid, rms / last))
                last_seen[rid] = last
        # Sáng lại: chỉ xét các vùng đang mang hệ số tối. Lúc hộp thoại đóng, chữ của chính hộp
        # vừa biến mất vẫn còn trong tracker; tính chung thì phần sáng lại không đủ DIM_STEP_SHARE
        # (vết B 25/12: 18/31 vùng), hệ số sót lại nhân dồn ở lần mở hộp sau, dưới DIM_DARK, ẩn.
        mid, together = _common_step([(rid, step) for rid, step in steps if rid in self._dim])
        if together and mid >= 1.0 / DIM_STEP_DOWN:
            back = sorted(self._dim[rid][0] * step for rid, step in together)
            clear = back[len(back) // 2] >= 1.0 / DIM_STEP_SPREAD  # phần lớn đã sáng hẳn
            for rid, step in together:
                dim, before = self._dim[rid]
                if clear or dim * step >= 1.0 / DIM_STEP_SPREAD:
                    self._dim.pop(rid)
                else:
                    self._dim[rid] = (dim * step, before)
            return
        mid, together = _common_step(steps)
        if together and mid <= DIM_STEP_DOWN:
            for rid, step in together:
                if rid in self._dim:
                    dim, before = self._dim[rid]
                else:  # mức ngay trước nấc tối này (mốc để biết lúc hết tối)
                    peak = self._peak.get(rid, (0.0, None))[0]
                    dim, before = 1.0, min(1.0, last_seen[rid] / peak) if peak > 0 else 1.0
                self._dim[rid] = (dim * step, before)

    def _forget(self, region_ids) -> None:  # noqa: ANN001
        for rid in region_ids:
            self._sigs.pop(rid, None)
            self._inks.pop(rid, None)
            self._low_ncc.pop(rid, None)
            self._peak.pop(rid, None)
            self._last_ink.pop(rid, None)
            self._dim.pop(rid, None)
            self._looks.pop(rid, None)
            self._recheck.pop(rid, None)

    def _follow_moved(self, frame: np.ndarray, origin: Rect, gone: Sequence[int]) -> list[int]:
        """Các vùng `gone` không còn giống ảnh cũ: chữ dời đi gần đó thì dời khung theo, giữ bản
        dịch. Trả về id tìm thấy chữ; `followed` là các id có dời khung. Chỉ trong game: trang web
        đã có _follow_scroll."""
        self.followed = []
        if (
            not self.follow_moves
            or not gone
            or self.follow_scroll
            or self.comic is not None
            or self.subtitles is not None
        ):
            return []
        regions = [r for rid in gone if (r := self.tracker.get(rid)) is not None and not r.faded]
        spots = [(r.region_id, r.rect.offset(-origin.x, -origin.y)) for r in regions]
        steps = find_all(self._looks, to_gray(frame), spots) if spots else {}
        left = [r.rect for r in self.tracker.regions() if r.region_id not in gone]
        found = []
        for region in regions:
            if (step := steps.get(region.region_id)) is None:
                continue
            # Lệch vài điểm ảnh là ánh sáng, hạt nền làm nét chữ khác đi: khung đứng yên, đỡ rung.
            # Chữ trôi chậm thì độ lệch cộng dồn, tới lúc đủ xa khung vẫn theo.
            still = max(map(abs, step)) <= max(STILL_PX, STILL_RATIO * region.rect.h)
            target = region.rect if still else region.rect.offset(*step)
            if any(overlap(target, other) >= 0.3 for other in left):
                continue  # chỗ đó đang là chữ khác
            left.append(target)
            if not still:
                self.followed.append(region.region_id)
                region.rect = target
                region.pending_rect = None
            local = target.offset(-origin.x, -origin.y)
            if (sig := region_signature(frame, local)) is not None:
                self._sigs[region.region_id] = sig
            self._set_ink(region.region_id, frame, local)
            self._low_ncc.pop(region.region_id, None)
            found.append(region.region_id)
            # Lần quét tới đọc lại đúng chỗ mới: OCR không thấy chữ đó thì bỏ vùng (dời nhầm).
            if (part := _padded(local, *frame.shape[1::-1])) is not None:
                self._force.append(part)
        self._doubt.update(found)
        return found

    def _follow_lost(self, frame: np.ndarray, origin: Rect) -> None:
        """Lúc quét đầy đủ: chữ đã rời chỗ từ lần xem nhanh trước thì dời khung theo. Vùng không
        thấy ở đâu để cho lần quét này quyết định."""
        if self.follow_scroll or not self.follow_moves:
            return
        # Số lần liền tương quan thấp là của kiểm tra nhanh: xem thêm ở đây không được tính vào.
        counts = dict(self._low_ncc)
        check = self._presence(frame, origin)
        lost = [r for r in self.tracker.regions() if not r.rolling and check(r) is Presence.GONE]
        self._low_ncc = counts
        old = {r.region_id: r.rect.offset(-origin.x, -origin.y) for r in lost}
        found = self._follow_moved(frame, origin, list(old))
        h, w = frame.shape[:2]
        self._force.extend(p for rid in found if (p := _padded(old[rid], w, h)) is not None)

    def _drop_covered(self, origin: Rect, hidden: Sequence[Rect]) -> list[int]:
        """Bỏ các vùng chữ chạm phần bị cửa sổ khác che và nhớ chỗ của chúng. Trả về id đã bỏ."""
        covered = [r for r in self.tracker.regions() if touches_hidden(r.rect, hidden)]
        if not covered:
            return []
        self._remember_covered([r.rect for r in covered], origin)
        removed = self.tracker.remove([r.region_id for r in covered])
        self._forget(removed)
        return removed

    def _keep_visible(
        self, blocks: list[TextBlock], origin: Rect, hidden: Sequence[Rect]
    ) -> list[TextBlock]:
        """Bỏ các khối vừa đọc chạm phần bị che (câu có thể mất một nửa) và nhớ chỗ của chúng."""
        cut = [b.rect for b in blocks if touches_hidden(b.rect, hidden)]
        self._remember_covered(cut, origin)
        return [b for b in blocks if not touches_hidden(b.rect, hidden)]

    def _remember_covered(self, rects: Sequence[Rect], origin: Rect) -> None:
        local = [r.offset(-origin.x, -origin.y) for r in rects]
        self._under_cover = merge_overlapping([*self._under_cover, *local])

    def _take_uncovered(self, origin: Rect, hidden: Sequence[Rect]) -> list[Rect]:
        """Các chỗ có chữ không còn bị che, phải đọc lại dù ảnh trông không đổi: cửa sổ che hiện
        rồi mất giữa hai lần quét đầy đủ thì khung hình y như lần quét trước, vùng thay đổi không
        có gì; che mất một nửa dòng thì vùng thay đổi chỉ có nửa đó."""
        still, back = [], []
        for spot in self._under_cover:
            covered = touches_hidden(spot.offset(origin.x, origin.y), hidden)
            (still if covered else back).append(spot)
        self._under_cover = still
        return back

    def quick_check(
        self, frame: np.ndarray, origin: Rect, hidden: Sequence[Rect] = ()
    ) -> list[int]:
        """Kiểm tra nhanh giữa hai lần quét (không OCR): xoá ngay vùng mà ảnh chỗ đó đã đổi
        hẳn (chữ biến mất khi chuyển cảnh, đóng menu), để bản dịch cũ không nằm lại. Trả về
        id đã xoá. Chỉ so ảnh thu nhỏ của từng vùng nên chạy được vài lần mỗi giây.

        `hidden`: phần bị cửa sổ khác che (toạ độ màn hình): vùng chữ chạm vào bị xoá luôn."""
        scrolled_out = self._follow_scroll(frame, origin)
        scrolled_out += self._drop_covered(origin, hidden)
        self._screen_dim(frame, origin)
        check = self._presence(frame, origin, confirm=LOW_NCC_CONFIRM)
        gone = []
        now = self.clock()
        self._recent_gone = [g for g in self._recent_gone if now - g[0] <= RECENT_GONE_S]
        for r in self.tracker.regions():
            if not r.rolling and check(r) is Presence.GONE:
                gone.append(r.region_id)
        reread = [
            r.rect.offset(-origin.x, -origin.y)
            for r in self.tracker.regions()
            if r.region_id in gone
        ]
        found = self._follow_moved(frame, origin, gone)
        gone = [rid for rid in gone if rid not in found]
        for r in self.tracker.regions():
            if r.region_id in gone:
                if text := r.display_text:
                    self._recent_gone.append((now, r.rect, text))
        removed = self.tracker.remove(gone)
        self._forget(removed)
        # Chỗ chữ vừa mất hoặc vừa dời đi có thể đã là chữ khác (nút 'START' thành 'BACK' khi hoà
        # cảnh, dòng kế tiếp của danh sách vừa cuộn): lần quét đầy đủ tới đọc lại chỗ đó. Ảnh so
        # sánh của lần quét trước có thể đã mang chữ mới mà độ sáng từng ô gần như không đổi, nên
        # vùng thay đổi không chứa chỗ đó: chữ mới không bao giờ được đọc (cảnh game giả 24/12).
        h, w = frame.shape[:2]
        self._force.extend(p for rect in reread if (p := _padded(rect, w, h)) is not None)
        return [*scrolled_out, *removed]

    def scan(self, frame: np.ndarray, origin: Rect, hidden: Sequence[Rect] = ()) -> ScanResult:
        """`origin`: vị trí khung hình trên màn hình (pixel vật lý).

        `hidden`: phần khung hình bị cửa sổ khác che (toạ độ màn hình, đã tô đen trong `frame`).
        Chữ chạm vào phần đó bị bỏ: dòng bị che mất một nửa dịch ra sẽ sai nghĩa."""
        t0 = time.perf_counter()
        hidden_gone: list[int] = self._follow_scroll(frame, origin)
        hidden_gone += self._drop_covered(origin, hidden)
        uncovered = self._take_uncovered(origin, hidden)
        self._screen_dim(frame, origin)
        self._follow_lost(frame, origin)
        areas = changed_regions(
            self._prev, frame, cell=self._diff_cell, threshold=self._diff_threshold
        )
        self._prev = frame
        h, w = frame.shape[:2]
        if self.comic is not None:
            if uncovered:  # trang trông y như cũ nhưng còn lời thoại chưa đọc lại
                self._comic_dirty = True
            return self._scan_comic(frame, origin, hidden, hidden_gone, areas, t0)
        areas.extend(p for spot in uncovered if (p := _padded(spot, w, h)) is not None)
        if self._force:  # dải mới lộ ra sau khi cuộn
            areas.extend(self._force)
            self._force = []
        # Vùng có chữ đổi chút ít đang chờ xác nhận: đọc lại dù ảnh không đổi.
        for rect in self.tracker.pending_rects():
            if (part := _padded(rect.offset(-origin.x, -origin.y), w, h)) is not None:
                areas.append(part)
        if (spot := self.rolling.pending()) is not None:
            if (part := _padded(spot.offset(-origin.x, -origin.y), w, h)) is not None:
                areas.append(part)
        areas.extend(self._ink_changed(frame, origin, areas))
        subs = self.subtitles
        if subs is not None:  # chỉ đọc phần dưới khung hình, nơi tìm phụ đề
            zone = subs.area(w, h)
            areas = [part for a in areas if (part := a.intersection(zone)) is not None]
        t1 = time.perf_counter()
        if not areas:
            return ScanResult([], tuple(hidden_gone), [], {"diff": (t1 - t0) * 1000})

        areas = self._expand_to_known_regions(areas, origin, w, h)

        lines: list[OcrLine] = []
        read: list[Rect] = []  # khung các dòng lúc vừa đọc, chưa bỏ hình phím
        for area in areas:
            crop = frame[area.y : area.bottom, area.x : area.right]
            if crop.size == 0:
                continue
            found = self._ocr.recognize(crop, self._ocr_lang)
            dx, dy = origin.x + area.x, origin.y + area.y
            read += [ln.rect.offset(dx, dy) for ln in found]
            if not self.follow_scroll and self.subtitles is None:
                flat = [ln for ln in found if ln.tilt is None]  # hình phím chỉ dò ở chữ nằm ngang
                tilted = [ln for ln in found if ln.tilt is not None]
                found = join_icons(flat, crop, self._read_piece) + tilted
            for line in found:
                # Toạ độ OCR tính theo ảnh cắt -> đổi sang toạ độ màn hình.
                icons = tuple(icon.offset(dx, dy) for icon in line.icons)
                lines.append(replace(line, rect=line.rect.offset(dx, dy), icons=icons))
        t2 = time.perf_counter()

        screen = [a.offset(origin.x, origin.y) for a in areas]
        lines, rolled, over = self._follow_captions(lines, screen)
        hidden_gone += over
        if not self.follow_scroll and subs is None:
            lines = self._without_keys(lines, frame, origin)
            self._remember_whole(lines, read, screen)
        lines = [ln for ln in lines if worth_tracking(ln.text, self._ocr_lang)]
        lines = self._drop_faded(lines, frame, origin)
        if subs is not None:
            local = [ln.rect.offset(-origin.x, -origin.y) for ln in lines]
            subs.feed(subtitle_boxes(local, w, h), self.clock())
            lines = [ln for ln, r in zip(lines, local, strict=True) if subs.contains(r, w, h)]
        inks: dict[int, tuple[int, int, int] | None] = {}

        def ink(ln: OcrLine) -> tuple[int, int, int] | None:  # mỗi dòng đo màu một lần
            if ln.icons:  # màu của hình lẫn vào màu chữ
                return None
            if id(ln) not in inks:
                inks[id(ln)] = line_ink(frame, ln.rect.offset(-origin.x, -origin.y))
            return inks[id(ln)]

        blocks = group_lines(
            lines,
            lang=self._ocr_lang,
            reading=self.follow_scroll,
            leading=self._leading,
            ink=ink,
        )
        blocks = [number_icons(b) for b in blocks]
        if hidden:
            blocks = self._keep_visible(blocks, origin, hidden)
        screen_areas = [a.offset(origin.x, origin.y) for a in areas]
        presence = self._presence(frame, origin)
        update = self.tracker.update(
            blocks, scanned_areas=screen_areas, presence=presence, doubtful=self._take_doubt()
        )
        for region in self.tracker.regions():
            keep_icons(region, blocks, frame, origin)
        segments = rolled + self._after_update(update, frame, origin)
        t3 = time.perf_counter()
        return ScanResult(
            segments,
            (*hidden_gone, *update.removed),
            areas,
            {"diff": (t1 - t0) * 1000, "ocr": (t2 - t1) * 1000, "track": (t3 - t2) * 1000},
        )

    def _remember_whole(
        self, lines: Sequence[OcrLine], read: Sequence[Rect], areas: Sequence[Rect]
    ) -> None:
        """Nhớ khung lúc vừa đọc của các dòng đã cắt bớt hình phím.

        Laptop 31/12, Master Duel: "• Main Deck" bỏ dấu chấm thì khung bắt đầu sau chữ M 1 px, lần
        quét sau cắt ảnh theo khung đó nên đọc ra "ain Deck"."""
        self._whole = [
            (cut, whole)
            for cut, whole in self._whole
            if not any(cut.intersection(area) for area in areas)
        ]
        same = set(read)
        for line in lines:
            if line.rect in same:
                continue
            whole = line.rect
            for rect in read:
                if rect.intersection(line.rect) is not None:
                    whole = whole.union(rect)
            if whole != line.rect:
                self._whole.append((line.rect, whole))

    def _read_piece(self, crop: np.ndarray) -> list[OcrLine]:
        """Đọc mẩu chữ cạnh một hình phím. Màn hình đứng yên thì mẩu y như lần trước: dùng lại."""
        key = (crop.shape, hash(crop.tobytes()))
        if key not in self._pieces:
            while len(self._pieces) >= PIECES_KEPT:
                self._pieces.pop(next(iter(self._pieces)))
            self._pieces[key] = self._ocr.recognize(crop, self._ocr_lang)
        return self._pieces[key]

    def _follow_captions(
        self, lines: list[OcrLine], areas: Sequence[Rect]
    ) -> tuple[list[OcrLine], list[Segment], list[int]]:
        """Phụ đề chạy chữ: lấy các dòng của nó ra khỏi cách theo dõi thường, đặt câu đang nói vào
        vùng riêng. Trả về (dòng còn lại, đoạn cần dịch, id vùng đã bỏ)."""
        known = [r.rect for r in self.tracker.regions() if not r.rolling]
        found = self.rolling.scan(lines, areas, self.clock(), known)
        gone: list[int] = []
        shown: list[str] = []  # bản dịch các vùng thường vừa bỏ, hiện tạm trong hộp phụ đề
        if found.started and found.area is not None:
            spot = found.area
            inside = sorted(
                (
                    r
                    for r in self.tracker.regions()
                    if not r.rolling and r.rect.intersection(spot) is not None
                ),
                key=lambda r: (r.rect.y, r.rect.x),
            )
            gone = [r.region_id for r in inside]
            now = self.clock()
            spots = [(r.rect, text) for r in inside if (text := r.display_text)] + [
                (rect, text)
                for t, rect, text in self._recent_gone
                if now - t <= RECENT_GONE_S and rect.intersection(spot) is not None
            ]
            shown = [text for _, text in sorted(spots, key=lambda st: (st[0].y, st[0].x))]
        if found.gone and self._rolling_id is not None:
            gone.append(self._rolling_id)
            self._rolling_id = None
        removed = self.tracker.remove(gone)
        self._forget(removed)
        segments: list[Segment] = []
        if found.unit is not None and found.area is not None:
            region = self.tracker.roll(
                self._rolling_id, found.area, found.unit.text, found.unit.partial, self._ocr_lang
            )
            self._rolling_id = region.region_id
            if shown and region.display_text is None:
                # Vừa nhận ra phụ đề: giữ bản dịch các dòng vừa hiện tới khi câu có bản dịch, không
                # để hộp trống (game_sim cảnh phụ đề có nháp: chớp 0,5 s lúc chuyển). Dòng vừa
                # nhảy lên đã bị kiểm tra nhanh xoá ngay trước đó: lấy từ _recent_gone.
                region.stale_text = " ".join(dict.fromkeys(shown))
                self._recent_gone = []
            segments = [Segment(region.region_id, region.version, region.source_text, region.kind)]
        elif self._rolling_id is not None and found.area is not None:
            region = self.tracker.get(self._rolling_id)
            if region is not None:
                region.rect = found.area
        return found.rest, segments, removed

    def _ink_changed(self, frame: np.ndarray, origin: Rect, areas: Sequence[Rect]) -> list[Rect]:
        """Chỗ các vùng chữ đã biết nằm ngoài `areas` mà nét chữ đã khác hẳn: phải đọc lại.

        Chữ thay bằng chữ khác cùng cỡ, cùng màu (nút 'START' thành 'BACK' khi hoà cảnh) làm độ
        sáng trung bình từng ô gần như không đổi, nên không lọt vào vùng thay đổi: cảnh game giả
        24/12, bản dịch 'START' nằm lại 11 s trên nút 'BACK' và 'BACK' không bao giờ được dịch.
        Nét còn như cũ (kể cả màn tối đi, vệt sáng quét qua) thì không đọc lại. ~0,3 ms mỗi vùng."""
        h, w = frame.shape[:2]
        check = self._presence(frame, origin)
        gray = to_gray(frame) if self._looks else None
        now = self.clock()
        out = []
        for region in self.tracker.regions():
            local = region.rect.offset(-origin.x, -origin.y)
            if region.rolling or any(a.intersection(local) is not None for a in areas):
                continue
            if (part := _padded(local, w, h)) is None:
                continue
            if check(region) is Presence.GONE:
                out.append(part)
            elif (
                gray is not None
                and not region.faded
                and (look := self._looks.get(region.region_id)) is not None
                and now >= (wait := self._recheck.get(region.region_id, (-math.inf, 0.0)))[0]
                and altered(look, gray, local)
            ):
                # Đọc lại mà vẫn chữ cũ (nền động, con trỏ nhấp nháy) thì thưa dần.
                pause = min(RECHECK_MAX_S, max(RECHECK_MIN_S, 2 * wait[1]))
                self._recheck[region.region_id] = (now + pause, pause)
                # Chữ có thể đã dài ra ("On" thành "Off"): đọc rộng thêm về bên phải.
                longer = Rect(local.x, local.y, local.w + 3 * local.h, local.h)
                out.append(_padded(longer, w, h) or part)
        return out

    def _drop_faded(self, lines: list[OcrLine], frame: np.ndarray, origin: Rect) -> list[OcrLine]:
        """Bỏ khỏi lần gom này các dòng OCR nằm trong vùng chữ đã biết mà chữ đó đang bị che mờ
        (nét y cũ nhưng chìm hẳn, xem FADED_INK). Gom chung với chữ của bảng trong mờ nằm sát bên
        thì thành một vùng nửa nọ nửa kia mà bản dịch vẽ đè lên bảng (cảnh game giả 24/12: dòng
        'Watch a replay' dưới bảng lá bài gộp với 'ATK 2500 DEF 2100' của bảng, nằm đè 6 s). Vùng
        cũ được giữ (ẩn) nhờ xét nét, rõ lại thì hiện lại ngay."""
        faded: list[Rect] = []
        for region in self.tracker.regions():
            ink = self._inks.get(region.region_id)
            if ink is None:
                continue
            local = region.rect.offset(-origin.x, -origin.y)
            if ink_verdict(ink, frame, local) != "same":
                continue  # nét đã khác: có thể là chữ mới ở đúng chỗ đó, phải đọc
            level = ink_rms(ink, frame, local)
            if level is None:
                continue
            self._fade(region, level, ink_light(frame, local))
            if region.faded:
                faded.append(region.rect)
        if not faded:
            return lines

        def inside(rect: Rect) -> bool:
            return any(
                (part := rect.intersection(f)) is not None and part.area >= 0.6 * rect.area
                for f in faded
            )

        return [ln for ln in lines if not inside(ln.rect)]

    def _take_doubt(self) -> set[int]:
        """Vùng không dời theo được ở lần cuộn vừa rồi (tracker bỏ nếu OCR không thấy lại)."""
        doubt, self._doubt = self._doubt, set()
        return doubt

    def _after_update(self, update, frame: np.ndarray, origin: Rect) -> list[Segment]:  # noqa: ANN001
        self._forget(update.removed)
        gray = None if self.follow_scroll or not update.seen else to_gray(frame)
        for rid in update.seen:
            region = self.tracker.get(rid)
            if region is None:
                continue
            local = region.rect.offset(-origin.x, -origin.y)
            sig = region_signature(frame, local)
            if sig is None:
                self._sigs.pop(rid, None)
            else:
                self._sigs[rid] = sig
            self._set_ink(rid, frame, local)
            self._low_ncc.pop(rid, None)
            if (
                gray is not None
                and (look := take_look(gray, local, region.source_text)) is not None
            ):
                self._looks[rid] = look
        for region in update.changed:
            self._recheck.pop(region.region_id, None)
        changed = sorted(update.changed, key=self._priority)
        return [Segment(r.region_id, r.version, r.source_text, r.kind) for r in changed]

    def _scan_comic(
        self,
        frame: np.ndarray,
        origin: Rect,
        hidden: Sequence[Rect],
        hidden_gone: list[int],
        areas: list[Rect],
        t0: float,
    ) -> ScanResult:
        """Chế độ truyện tranh: lúc trang đang cuộn/đổi thì chỉ dời và xoá bản dịch cũ (đã làm ở
        _follow_scroll); trang đứng yên qua một lần quét thì dò vùng lời thoại, OCR cả khung một
        lần và gom chữ theo từng vùng (dò khoảng 0,5 s, đọc 1-2 s mỗi màn hình)."""
        h, w = frame.shape[:2]
        if self._force:
            areas = [*areas, *self._force]
            self._force = []
        moving = sum(a.area for a in areas) > COMIC_STILL_AREA * max(1, w * h)
        t1 = time.perf_counter()
        if moving or not self._comic_dirty:
            if moving:
                self._comic_dirty = True
            return ScanResult([], tuple(hidden_gone), [], {"diff": (t1 - t0) * 1000})
        self._comic_dirty = False
        detector = self.comic
        boxes = detector.detect(frame) if detector is not None else []
        t2 = time.perf_counter()
        # Bộ đọc có cách đọc riêng cho truyện (RapidOCR: chữ Hàn viết tay) thì dùng cách đó.
        read = getattr(self._ocr, "recognize_comic", None) or self._ocr.recognize
        local = read_comic(
            frame,
            boxes,
            lambda img: read(img, self._ocr_lang),
            self._ocr_lang,
            read_box=self.box_reader,
        )
        blocks = [
            TextBlock(
                tuple(
                    OcrLine(ln.text, ln.rect.offset(origin.x, origin.y), ln.confidence, ln.lang)
                    for ln in b.lines
                ),
                b.rect.offset(origin.x, origin.y),
                b.text,
                b.lang,
            )
            for b in local
        ]
        if hidden:
            blocks = self._keep_visible(blocks, origin, hidden)
        t3 = time.perf_counter()
        presence = self._presence(frame, origin)
        update = self.tracker.update(blocks, presence=presence, doubtful=self._take_doubt())
        segments = self._after_update(update, frame, origin)
        t4 = time.perf_counter()
        return ScanResult(
            segments,
            (*hidden_gone, *update.removed),
            [Rect(0, 0, w, h)],
            {
                "diff": (t1 - t0) * 1000,
                "detect": (t2 - t1) * 1000,
                "ocr": (t3 - t2) * 1000,
                "track": (t4 - t3) * 1000,
            },
        )

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> list[Translation]:
        """Dịch và chỉ trả về kết quả còn hợp lệ (version chưa bị thay)."""
        if self._service is None:
            raise RuntimeError("ScreenPipeline tạo không kèm TranslationService")
        # Bỏ đoạn đã lỗi thời ngay trước khi gửi để không tốn tiền dịch.
        fresh = [s for s in segments if self.is_current(s)]
        results = self._service.translate(fresh, ctx)
        return [r for r in results if self.tracker.accept(r)]

    def is_current(self, seg: Segment) -> bool:
        region = self.tracker.get(seg.region_id)
        return region is not None and region.version == seg.version

    def _without_keys(self, lines: list[OcrLine], frame: np.ndarray, origin: Rect) -> list[OcrLine]:
        """Nút kèm phím ("[E] Open"): chỉ giữ tên nút, để hình phím nằm nguyên trên màn hình."""
        whole = Rect(0, 0, frame.shape[1], frame.shape[0])

        def crop(rect: Rect) -> np.ndarray | None:
            r = rect.offset(-origin.x, -origin.y)
            return frame[r.y : r.bottom, r.x : r.right] if r.intersection(whole) == r else None

        def is_label(text: str) -> bool:
            return ui_word_translation(text, self._ocr_lang) is not None

        return without_keys(lines, crop, is_label)

    def _expand_to_known_regions(
        self, areas: list[Rect], origin: Rect, w: int, h: int
    ) -> list[Rect]:
        """Nới vùng thay đổi để bao trọn vùng chữ đã biết mà nó chạm vào.

        Tránh OCR nửa câu khi chỉ một phần hộp thoại thay đổi.
        """
        known = []
        for region in self.tracker.regions():
            rect = region.rect
            for cut, whole in self._whole:  # dòng đã bỏ hình phím: đọc lại cả khung lúc đầu
                if cut.intersection(region.rect) is not None:
                    rect = rect.union(whole)
            known.append(rect.offset(-origin.x, -origin.y))
        out: list[Rect] = []
        for area in areas:
            grown = area
            for rect in known:
                if grown.intersection(rect) is not None:
                    grown = grown.union(rect)
            x0, y0 = max(0, grown.x), max(0, grown.y)
            x1, y1 = min(w, grown.right), min(h, grown.bottom)
            if x1 > x0 and y1 > y0:
                out.append(Rect(x0, y0, x1 - x0, y1 - y0))
        # Hai vùng nới ra có thể chồng nhau: gộp lại để không OCR trùng.
        return merge_overlapping(out)
