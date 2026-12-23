"""Ghép toạ độ logic của Qt với pixel vật lý của từng màn hình.

Ảnh chụp (mss) và OCR dùng pixel vật lý; cửa sổ Qt dùng toạ độ logic. Mỗi màn hình
có một cặp (logical, physical). Đổi toạ độ bằng tỉ lệ tuyến tính trong màn hình đó,
nên đúng cả khi các màn hình có scale khác nhau.

Nguồn pixel vật lý, theo thứ tự tin cậy:
1. Win32 EnumDisplayMonitors, khớp theo tên thiết bị (QScreen.name() == szDevice).
2. Màn hình Win32 có cùng góc trên trái (Qt 6 giữ nguyên gốc toạ độ từng màn hình).
3. Ước lượng: gốc logic + kích thước logic x devicePixelRatio.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from dichtat.core.models import Rect


@dataclass(frozen=True, slots=True)
class ScreenMap:
    name: str
    logical: Rect
    physical: Rect
    source: str  # "name" | "origin" | "estimate": cách tìm ra pixel vật lý

    def to_physical(self, lx: float, ly: float) -> tuple[float, float]:
        """Điểm logic (toàn desktop) -> điểm vật lý."""
        sx = self.physical.w / self.logical.w
        sy = self.physical.h / self.logical.h
        return (
            self.physical.x + (lx - self.logical.x) * sx,
            self.physical.y + (ly - self.logical.y) * sy,
        )

    def to_logical(self, px: float, py: float) -> tuple[float, float]:
        sx = self.logical.w / self.physical.w
        sy = self.logical.h / self.physical.h
        return (
            self.logical.x + (px - self.physical.x) * sx,
            self.logical.y + (py - self.physical.y) * sy,
        )


@dataclass(frozen=True, slots=True)
class QtScreen:
    """Thông tin cần từ QScreen, tách ra để test không cần Qt."""

    name: str
    logical: Rect
    dpr: float


def build_screen_maps(
    qt_screens: Sequence[QtScreen], monitors: Sequence[tuple[str, Rect]] = ()
) -> list[ScreenMap]:
    by_name = {name.lower(): rect for name, rect in monitors}
    out: list[ScreenMap] = []
    for s in qt_screens:
        lg = s.logical
        rect = by_name.get(s.name.lower())
        source = "name"
        if rect is None:
            rect = next((r for _, r in monitors if (r.x, r.y) == (lg.x, lg.y)), None)
            source = "origin"
        if rect is None:
            rect = Rect(lg.x, lg.y, round(lg.w * s.dpr), round(lg.h * s.dpr))
            source = "estimate"
        out.append(ScreenMap(s.name, lg, rect, source))
    return out


def selection_to_physical(screen: ScreenMap, x0: float, y0: float, x1: float, y1: float) -> Rect:
    """Hai góc kéo chuột (toạ độ logic tính từ góc màn hình) -> Rect vật lý, cắt trong màn hình."""
    lx0, lx1 = sorted((x0, x1))
    ly0, ly1 = sorted((y0, y1))
    lg = screen.logical
    ax, ay = screen.to_physical(lg.x + lx0, lg.y + ly0)
    bx, by = screen.to_physical(lg.x + lx1, lg.y + ly1)
    ph = screen.physical
    left = max(ph.x, round(ax))
    top = max(ph.y, round(ay))
    right = min(ph.right, round(bx))
    bottom = min(ph.bottom, round(by))
    return Rect(left, top, max(0, right - left), max(0, bottom - top))


def screen_containing(maps: Sequence[ScreenMap], rect: Rect) -> ScreenMap | None:
    """Màn hình chứa tâm rect (pixel vật lý); không có thì màn giao nhiều nhất."""
    if not maps:
        return None
    cx, cy = rect.x + rect.w / 2, rect.y + rect.h / 2
    for m in maps:
        p = m.physical
        if p.x <= cx < p.right and p.y <= cy < p.bottom:
            return m

    def overlap(m: ScreenMap) -> int:
        inter = m.physical.intersection(rect)
        return inter.area if inter else 0

    best = max(maps, key=overlap)
    return best if overlap(best) > 0 else maps[0]


def physical_rect_to_logical(maps: Sequence[ScreenMap], rect: Rect) -> Rect | None:
    m = screen_containing(maps, rect)
    if m is None:
        return None
    x0, y0 = m.to_logical(rect.x, rect.y)
    x1, y1 = m.to_logical(rect.right, rect.bottom)
    return Rect(round(x0), round(y0), max(1, round(x1 - x0)), max(1, round(y1 - y0)))


def place_near(region: Rect, size: tuple[int, int], avail: Rect, gap: int = 8) -> tuple[int, int]:
    """Vị trí (logic) cho cửa sổ kết quả: dưới vùng chọn, không đủ chỗ thì trên, rồi bên phải.

    Luôn giữ cửa sổ trong `avail` (vùng làm việc của màn hình).
    """
    w, h = size
    x = region.x
    if region.bottom + gap + h <= avail.bottom:
        y = region.bottom + gap
    elif region.y - gap - h >= avail.y:
        y = region.y - gap - h
    else:
        x = region.right + gap
        y = region.y
        if x + w > avail.right:
            x = region.x - gap - w
    x = min(max(x, avail.x), max(avail.x, avail.right - w))
    y = min(max(y, avail.y), max(avail.y, avail.bottom - h))
    return x, y


def crop(shot, origin: Rect, region: Rect):  # noqa: ANN001, ANN201
    """Cắt vùng (pixel vật lý) từ ảnh chụp có góc ở `origin`. Trả None nếu không giao nhau."""
    inter = origin.intersection(region)
    if inter is None or inter.area == 0:
        return None
    x, y = inter.x - origin.x, inter.y - origin.y
    return shot[y : y + inter.h, x : x + inter.w]
