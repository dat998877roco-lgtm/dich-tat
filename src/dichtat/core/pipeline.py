"""Pipeline quét liên tục dùng chung cho "quét liên tục một vùng" và Game Translator.

Một bước gồm hai nửa, tách ra để chạy ở hai luồng khác nhau:

- `scan(frame, origin)`: frame diff -> OCR vùng thay đổi -> gom khối -> cập nhật tracker.
  Trả về các đoạn cần dịch (đã kèm version). Nhanh, chạy ở luồng quét.
- `translate(segments)`: cache/model -> chỉ nhận kết quả còn đúng version (stale guard).
  Chậm (mạng), chạy ở luồng dịch.

Cả hai không phụ thuộc Windows, nên test được bằng ảnh giả + OCR giả + Translator giả.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

from dichtat.core.frame_diff import changed_regions, merge_overlapping
from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect, Segment, TextRegion, Translation, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.core.tracker import Presence, RegionTracker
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
PENDING_PAD = 8  # nới khung vùng chữ chờ xác nhận khi đọc lại


HIDDEN_EDGE = 6  # chữ cách mép phần bị che dưới mức này coi như bị che một phần (bằng phần
# nới tối đa của khung che, để khung che không lấn sang cửa sổ khác)


def touches_hidden(rect: Rect, hidden: Sequence[Rect], edge: int = HIDDEN_EDGE) -> bool:
    """`rect` chạm (hoặc sát mép) phần bị cửa sổ khác che."""
    grown = Rect(rect.x - edge, rect.y - edge, rect.w + 2 * edge, rect.h + 2 * edge)
    return any(grown.intersection(h) is not None for h in hidden)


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

    def reset(self) -> list[int]:
        """Quên khung trước và mọi vùng (khi đổi cửa sổ hoặc tắt chế độ)."""
        self._prev = None
        self._sigs.clear()
        return self.tracker.clear()

    def _presence(self, frame: np.ndarray, origin: Rect):  # noqa: ANN202
        def check(region: TextRegion) -> Presence:
            old = self._sigs.get(region.region_id)
            cur = region_signature(frame, region.rect.offset(-origin.x, -origin.y))
            if old is None or cur is None or old.shape != cur.shape:
                return Presence.UNSURE
            diff = float(np.abs(cur - old).mean())
            if diff < SAME_DIFF:
                return Presence.SAME
            if diff >= GONE_DIFF:
                return Presence.GONE
            return Presence.CHANGED

        return check

    def quick_check(
        self, frame: np.ndarray, origin: Rect, hidden: Sequence[Rect] = ()
    ) -> list[int]:
        """Kiểm tra nhanh giữa hai lần quét (không OCR): xoá ngay vùng mà ảnh chỗ đó đã đổi
        hẳn (chữ biến mất khi chuyển cảnh, đóng menu), để bản dịch cũ không nằm lại. Trả về
        id đã xoá. Chỉ so ảnh thu nhỏ của từng vùng nên chạy được vài lần mỗi giây.

        `hidden`: phần bị cửa sổ khác che (toạ độ màn hình): vùng chữ chạm vào bị xoá luôn."""
        check = self._presence(frame, origin)
        gone = [
            r.region_id
            for r in self.tracker.regions()
            if touches_hidden(r.rect, hidden) or check(r) is Presence.GONE
        ]
        removed = self.tracker.remove(gone)
        for rid in removed:
            self._sigs.pop(rid, None)
        return removed

    def scan(self, frame: np.ndarray, origin: Rect, hidden: Sequence[Rect] = ()) -> ScanResult:
        """`origin`: vị trí khung hình trên màn hình (pixel vật lý).

        `hidden`: phần khung hình bị cửa sổ khác che (toạ độ màn hình, đã tô đen trong `frame`).
        Chữ chạm vào phần đó bị bỏ: dòng bị che mất một nửa dịch ra sẽ sai nghĩa."""
        t0 = time.perf_counter()
        hidden_gone: list[int] = []
        if hidden:
            hidden_gone = self.tracker.remove(
                [r.region_id for r in self.tracker.regions() if touches_hidden(r.rect, hidden)]
            )
            for rid in hidden_gone:
                self._sigs.pop(rid, None)
        areas = changed_regions(
            self._prev, frame, cell=self._diff_cell, threshold=self._diff_threshold
        )
        self._prev = frame
        h, w = frame.shape[:2]
        # Vùng có chữ đổi chút ít đang chờ xác nhận: đọc lại dù ảnh không đổi.
        for rect in self.tracker.pending_rects():
            r = rect.offset(-origin.x, -origin.y)
            x0, y0 = max(0, r.x - PENDING_PAD), max(0, r.y - PENDING_PAD)
            x1, y1 = min(w, r.right + PENDING_PAD), min(h, r.bottom + PENDING_PAD)
            if x1 > x0 and y1 > y0:
                areas.append(Rect(x0, y0, x1 - x0, y1 - y0))
        t1 = time.perf_counter()
        if not areas:
            return ScanResult([], tuple(hidden_gone), [], {"diff": (t1 - t0) * 1000})

        areas = self._expand_to_known_regions(areas, origin, w, h)

        lines: list[OcrLine] = []
        for area in areas:
            crop = frame[area.y : area.bottom, area.x : area.right]
            if crop.size == 0:
                continue
            for line in self._ocr.recognize(crop, self._ocr_lang):
                # Toạ độ OCR tính theo ảnh cắt -> đổi sang toạ độ màn hình.
                screen_rect = line.rect.offset(origin.x + area.x, origin.y + area.y)
                lines.append(OcrLine(line.text, screen_rect, line.confidence, line.lang))
        t2 = time.perf_counter()

        blocks = group_lines(lines, lang=self._ocr_lang)
        if hidden:
            blocks = [b for b in blocks if not touches_hidden(b.rect, hidden)]
        screen_areas = [a.offset(origin.x, origin.y) for a in areas]
        update = self.tracker.update(
            blocks, scanned_areas=screen_areas, presence=self._presence(frame, origin)
        )
        for rid in update.removed:
            self._sigs.pop(rid, None)
        for rid in update.seen:
            region = self.tracker.get(rid)
            if region is None:
                continue
            sig = region_signature(frame, region.rect.offset(-origin.x, -origin.y))
            if sig is None:
                self._sigs.pop(rid, None)
            else:
                self._sigs[rid] = sig
        changed = sorted(update.changed, key=self._priority)
        segments = [Segment(r.region_id, r.version, r.source_text, r.kind) for r in changed]
        t3 = time.perf_counter()
        return ScanResult(
            segments,
            (*hidden_gone, *update.removed),
            areas,
            {"diff": (t1 - t0) * 1000, "ocr": (t2 - t1) * 1000, "track": (t3 - t2) * 1000},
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

    def _expand_to_known_regions(
        self, areas: list[Rect], origin: Rect, w: int, h: int
    ) -> list[Rect]:
        """Nới vùng thay đổi để bao trọn vùng chữ đã biết mà nó chạm vào.

        Tránh OCR nửa câu khi chỉ một phần hộp thoại thay đổi.
        """
        known = [r.rect.offset(-origin.x, -origin.y) for r in self.tracker.regions()]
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
