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
from dichtat.core.tracker import RegionTracker
from dichtat.engines.ocr.base import OcrEngine


@dataclass(slots=True)
class ScanResult:
    segments: list[Segment]
    removed: tuple[int, ...]
    scanned: list[Rect]  # toạ độ trong khung hình
    timings_ms: dict[str, float] = field(default_factory=dict)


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

    def reset(self) -> list[int]:
        """Quên khung trước và mọi vùng (khi đổi cửa sổ hoặc tắt chế độ)."""
        self._prev = None
        return self.tracker.clear()

    def scan(self, frame: np.ndarray, origin: Rect) -> ScanResult:
        """`origin`: vị trí khung hình trên màn hình (pixel vật lý)."""
        t0 = time.perf_counter()
        areas = changed_regions(
            self._prev, frame, cell=self._diff_cell, threshold=self._diff_threshold
        )
        self._prev = frame
        t1 = time.perf_counter()
        if not areas:
            return ScanResult([], (), [], {"diff": (t1 - t0) * 1000})

        h, w = frame.shape[:2]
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
        screen_areas = [a.offset(origin.x, origin.y) for a in areas]
        update = self.tracker.update(blocks, scanned_areas=screen_areas)
        changed = sorted(update.changed, key=self._priority)
        segments = [Segment(r.region_id, r.version, r.source_text, r.kind) for r in changed]
        t3 = time.perf_counter()
        return ScanResult(
            segments,
            update.removed,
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
