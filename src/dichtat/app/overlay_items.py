"""Tính vị trí vẽ bản dịch đè lên chữ gốc, và phát hiện khi chữ trong vùng thay đổi."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from dichtat.app.ocr_worker import OcrResult
from dichtat.core.models import Rect
from dichtat.core.tilt import straight_rect
from dichtat.render.icon_text import place_icons
from dichtat.render.overlay import OverlayItem
from dichtat.render.screens import ScreenMap

PAD = 2  # nới khung để che kín chữ gốc (pixel logic)


def build_overlay_items(
    ocr: OcrResult, parts: Sequence[str], region: Rect, screen: ScreenMap
) -> list[OverlayItem]:
    """Mỗi đoạn một khung, toạ độ logic tính từ góc trên trái màn hình `screen`.

    Nếu số đoạn dịch khác số đoạn gốc (người dùng đã sửa chữ), gộp thành một khung
    phủ toàn bộ các đoạn.
    """
    rects = list(ocr.block_rects)
    if not rects or not any(p.strip() for p in parts):
        return []
    colors = list(ocr.block_colors) or [((20, 20, 20), (255, 255, 255))] * len(rects)
    patches = list(ocr.block_patches) or [None] * len(rects)
    if len(patches) != len(rects):
        patches = [None] * len(rects)
    aligns = list(ocr.block_aligns)
    if len(aligns) != len(rects):
        aligns = [None] * len(rects)
    tilts = list(ocr.block_tilts)
    if len(tilts) != len(rects):
        tilts = [None] * len(rects)
    if len(parts) != len(rects):
        union = rects[0]
        for r in rects[1:]:
            union = union.union(r)
        rects, parts = [union], ["\n".join(p for p in parts if p.strip())]
        colors = colors[:1]
        patches = [None]  # khung gộp: dùng nền màu trơn
        aligns = [None]
        tilts = [None]
    items = []
    for r, text, (bg, fg), patch, align, tilt in zip(
        rects, parts, colors, patches, aligns, tilts, strict=False
    ):
        if not text.strip():
            continue
        r = straight_rect(r, tilt)
        x0, y0 = screen.to_logical(region.x + r.x, region.y + r.y)
        x1, y1 = screen.to_logical(region.x + r.right, region.y + r.bottom)
        items.append(
            OverlayItem(
                x=x0 - screen.logical.x - PAD,
                y=y0 - screen.logical.y - PAD,
                w=(x1 - x0) + 2 * PAD,
                h=(y1 - y0) + 2 * PAD,
                text=text,
                bg=bg,
                fg=fg,
                bg_image=patch,
                align=align,
                angle=tilt.angle if tilt else 0.0,
            )
        )
    return items


def items_for_regions(regions: Sequence, screen: ScreenMap) -> list[OverlayItem]:  # noqa: ANN001
    """Đoạn đã dịch ở chế độ cả cửa sổ (RegionView, rect vật lý trên màn hình) -> khung vẽ."""
    items = []
    for r in regions:
        if not r.text.strip():
            continue
        # Vùng có `pad` (chế độ cả cửa sổ): nới theo cỡ chữ, khớp ảnh nền đã lấy; không thì PAD.
        grow = int(getattr(r, "pad", 0) or 0)
        extra = 0 if grow else PAD
        tilt = getattr(r, "tilt", None)
        rect = straight_rect(r.rect, tilt)  # chữ nghiêng: khung ngang cùng tâm, lớp vẽ xoay nó
        x0, y0 = screen.to_logical(rect.x - grow, rect.y - grow)
        x1, y1 = screen.to_logical(rect.right + grow, rect.bottom + grow)
        # Chỗ đặt chữ: lòng bong bóng, hay khung nới ra chỗ trống cạnh chữ gốc (vật lý).
        room = getattr(r, "text_rect", None)
        text_box = None
        more = (0.0, 0.0)  # chỗ đặt chữ rộng hơn khung che bao nhiêu ở mỗi bên
        if room is not None:
            tx0, ty0 = screen.to_logical(room.x, room.y)
            tx1, ty1 = screen.to_logical(room.right, room.bottom)
            text_box = (tx0 - screen.logical.x, ty0 - screen.logical.y, tx1 - tx0, ty1 - ty0)
            more = (x0 - extra - tx0, tx1 - x1 - extra)
        text, icons = place_icons(r.text, getattr(r, "icons", ()))
        ink = getattr(r, "ink", None)  # chữ gốc đo bằng pixel vật lý, đổi sang đơn vị logic
        scale = (y1 - y0) / max(1, rect.h + 2 * grow)
        rows = tuple(
            (
                (row.x - rect.x) * scale,
                (row.y - rect.y) * scale,
                (row.right - rect.x + 2 * grow) * scale + 2 * extra,
                (row.bottom - rect.y + 2 * grow) * scale + 2 * extra,
            )
            for row in getattr(r, "rows", ())
        )
        items.append(
            OverlayItem(
                x=x0 - screen.logical.x - extra,
                y=y0 - screen.logical.y - extra,
                w=(x1 - x0) + 2 * extra,
                h=(y1 - y0) + 2 * extra,
                text=text,
                icons=icons,
                rows=rows,
                tints=() if icons else getattr(r, "tints", ()),
                bg=r.bg,
                fg=r.fg,
                bg_image=getattr(r, "bg_patch", None),
                text_box=text_box,
                align=getattr(r, "align", None),
                weight=getattr(r, "weight", None),
                serif=getattr(r, "serif", None),
                angle=tilt.angle if tilt else 0.0,
                src_px=ink.px * scale if ink else None,
                insets=(
                    (
                        (ink.left + grow) * scale + extra + more[0],
                        (ink.right + grow) * scale + extra + more[1],
                    )
                    if ink
                    else None
                ),
            )
        )
    return items


def frame_signature(image: np.ndarray, step: int = 4) -> np.ndarray:
    """Ảnh xám thu nhỏ để so nhanh hai lần chụp (vài trăm micro giây với vùng thoại)."""
    small = image[::step, ::step, :3]
    return small.mean(axis=2, dtype=np.float32)


def signature_diff(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Chênh lệch độ sáng trung bình (0-255). Khác kích thước hoặc thiếu ảnh: coi là đổi hẳn."""
    if a is None or b is None or a.shape != b.shape:
        return 255.0
    return float(np.abs(a - b).mean())


class ChangeWatcher:
    """Quyết định khi nào đọc lại vùng trong chế độ theo dõi.

    Chỉ đọc khi khung hình khác lần đọc trước VÀ đã đứng yên một nhịp (tránh đọc lúc
    chữ đang hiện dần từng ký tự hoặc đang chuyển cảnh).
    """

    def __init__(self, change_threshold: float = 1.5, stable_threshold: float = 1.0) -> None:
        self.change_threshold = change_threshold
        self.stable_threshold = stable_threshold
        self._last_read: np.ndarray | None = None
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        self._last_read = None
        self._prev = None

    def mark_read(self, signature: np.ndarray) -> None:
        self._last_read = signature
        self._prev = signature

    def should_read(self, signature: np.ndarray) -> bool:
        changed = signature_diff(signature, self._last_read) > self.change_threshold
        stable = signature_diff(signature, self._prev) <= self.stable_threshold
        self._prev = signature
        return changed and stable
