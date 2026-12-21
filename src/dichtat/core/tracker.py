"""Theo dõi vùng chữ qua các khung hình và chặn kết quả dịch lỗi thời (GT-B).

Mỗi khung hình, pipeline đưa danh sách TextBlock mới vào `RegionTracker.update()`.
Tracker ghép khối mới với vùng cũ theo độ chồng (IoU):
- Ghép được, chữ không đổi  -> giữ nguyên region_id và version.
- Ghép được, chữ đổi        -> giữ region_id, tăng version.
- Không ghép được           -> vùng mới.
- Vùng cũ không còn thấy    -> đếm số khung vắng mặt, quá ngưỡng thì xóa.

Kết quả dịch trả về được kiểm tra bằng `accept()`: chỉ nhận khi vùng còn tồn tại
và version khớp version hiện tại. Nhờ vậy bản dịch cũ không bao giờ đè bản mới.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from dichtat.context.normalize import normalize_text
from dichtat.core.models import Rect, TextBlock, TextRegion, Translation


@dataclass(frozen=True, slots=True)
class TrackerUpdate:
    """Kết quả một lần update: vùng cần dịch, vùng đã biến mất."""

    changed: tuple[TextRegion, ...]
    removed: tuple[int, ...]


class RegionTracker:
    def __init__(self, iou_threshold: float = 0.3, max_missed_frames: int = 2) -> None:
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold phải nằm trong (0, 1]")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames không được âm")
        self._iou_threshold = iou_threshold
        self._max_missed = max_missed_frames
        self._regions: dict[int, TextRegion] = {}
        self._next_id = 1
        self._lock = threading.Lock()

    # ----- đọc trạng thái -----
    def regions(self) -> list[TextRegion]:
        with self._lock:
            return sorted(self._regions.values(), key=lambda r: (r.rect.y, r.rect.x))

    def get(self, region_id: int) -> TextRegion | None:
        with self._lock:
            return self._regions.get(region_id)

    def clear(self) -> list[int]:
        """Xóa toàn bộ vùng (khi tắt Game Translator). Trả về id đã xóa."""
        with self._lock:
            removed = list(self._regions)
            self._regions.clear()
            return removed

    # ----- cập nhật theo khung hình -----
    def update(
        self, blocks: Iterable[TextBlock], scanned_areas: Sequence[Rect] | None = None
    ) -> TrackerUpdate:
        """Ghép khối mới với vùng cũ.

        `scanned_areas`: nếu chỉ OCR một phần màn hình (các vùng thay đổi), chỉ những vùng
        cũ chạm vào các phần đó mới bị coi là vắng mặt. Vùng ở chỗ khác giữ nguyên.
        None = đã quét toàn bộ.
        """
        with self._lock:
            changed: list[TextRegion] = []
            matched: set[int] = set()
            candidates = list(self._regions.values())

            for block in blocks:
                key = normalize_text(block.text)
                if not key:
                    continue
                region = self._best_match(block.rect, candidates, matched)
                if region is None:
                    region = TextRegion(
                        region_id=self._next_id,
                        rect=block.rect,
                        source_text=block.text,
                        lang=block.lang,
                    )
                    self._next_id += 1
                    self._regions[region.region_id] = region
                    changed.append(region)
                else:
                    region.rect = block.rect
                    region.missed_frames = 0
                    if normalize_text(region.source_text) != key:
                        region.source_text = block.text
                        region.lang = block.lang
                        region.version += 1
                        region.translated_text = None
                        changed.append(region)
                matched.add(region.region_id)

            removed: list[int] = []
            for region in candidates:
                if region.region_id in matched:
                    continue
                if scanned_areas is not None and not any(
                    area.intersection(region.rect) is not None for area in scanned_areas
                ):
                    continue
                region.missed_frames += 1
                if region.missed_frames > self._max_missed:
                    del self._regions[region.region_id]
                    removed.append(region.region_id)

            return TrackerUpdate(changed=tuple(changed), removed=tuple(removed))

    def _best_match(
        self, rect: Rect, candidates: list[TextRegion], taken: set[int]
    ) -> TextRegion | None:
        best: TextRegion | None = None
        best_iou = self._iou_threshold
        for region in candidates:
            if region.region_id in taken:
                continue
            score = region.rect.iou(rect)
            if score >= best_iou:
                best, best_iou = region, score
        return best

    # ----- stale guard -----
    def accept(self, result: Translation) -> bool:
        """Ghi bản dịch nếu còn hợp lệ. Trả về False khi kết quả đã lỗi thời."""
        with self._lock:
            region = self._regions.get(result.region_id)
            if region is None or region.version != result.version:
                return False
            region.translated_text = result.text
            region.translated_version = result.version
            return True
