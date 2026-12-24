"""Cửa sổ overlay trong suốt vẽ bản dịch đè lên màn hình (OV-01, OV-02).

- Không viền, luôn trên cùng, không nhận chuột/bàn phím (chuột xuyên qua tới game).
- Trên Windows, gọi exclude_from_capture để overlay không lọt vào ảnh chụp,
  tránh vòng lặp OCR đọc lại chính bản dịch.
- Cập nhật nội dung bằng `set_items()` từ luồng UI; từ luồng khác dùng signal
  `items_changed` (Qt tự chuyển sang luồng UI).

SP-04 trên Windows 11 (21/12/2026): exclude_from_capture đạt (0% pixel overlay trong ảnh chụp).
Chưa xác minh: click xuyên qua bằng tay, toạ độ trên 2 màn hình khác scale.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter
from PySide6.QtWidgets import QWidget

from dichtat.render.text_style import (
    DEFAULT_FONT,
    STYLE_BOX,
    STYLE_OUTLINE,
    draw_text,
    keep_last_words,
    outline_color_for,
    tune_font,
)


class DisplayMode(StrEnum):
    REPLACE = "replace"  # che chữ gốc, vẽ tiếng Việt đúng chỗ
    BILINGUAL = "bilingual"  # giữ chữ gốc, vẽ bản dịch ngay bên dưới


@dataclass(frozen=True, slots=True)
class OverlayItem:
    """Toạ độ logic Qt, tính theo góc trên trái của cửa sổ overlay."""

    x: float
    y: float
    w: float
    h: float
    text: str
    bg: tuple[int, int, int] = (20, 20, 20)
    fg: tuple[int, int, int] = (255, 255, 255)
    # nền dựng lại từ ảnh gốc (RGB uint8, pixel vật lý), vẽ giãn vừa khung; None = màu trơn
    bg_image: np.ndarray | None = field(default=None, compare=False, repr=False)


BG_SOLID = "solid"  # nền màu trơn lấy từ viền quanh chữ
BG_BLEND = "blend"  # nền hoà theo ảnh gốc (dựng lại phần nền dưới chữ)


def patch_to_qimage(patch: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(patch[..., :3], dtype=np.uint8)
    h, w = arr.shape[:2]
    return QImage(arr.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()


_FLAGS = (
    Qt.WindowType.FramelessWindowHint
    | Qt.WindowType.WindowStaysOnTopHint
    | Qt.WindowType.Tool
    | Qt.WindowType.WindowTransparentForInput
    | Qt.WindowType.WindowDoesNotAcceptFocus
)

MIN_FONT_PX = 9.0  # cỡ nhỏ nhất cho phép đặt
DEFAULT_MIN_FONT_PX = 12.0
PADDING = 2.0


def fit_font(
    base: QFont,
    text: str,
    width: float,
    height: float,
    max_px: float = 48.0,
    min_px: float = MIN_FONT_PX,
) -> tuple[QFont, float]:
    """Cỡ chữ lớn nhất để text (tự xuống dòng) vừa khung. Trả về (font, chiều cao cần).

    Nếu ở cỡ nhỏ nhất vẫn không vừa, trả về chiều cao thật cần dùng (lớn hơn khung).
    """
    flags = int(Qt.TextFlag.TextWordWrap)
    inner_w = max(1.0, width - 2 * PADDING)
    lo = int(max(MIN_FONT_PX, min(min_px, max_px)))
    hi = max(lo, int(min(height * 0.8, max_px)))

    def measure(px: int) -> tuple[QFont, float]:
        font = QFont(base)
        font.setPixelSize(px)
        tune_font(font)
        rect = QFontMetricsF(font).boundingRect(QRectF(0, 0, inner_w, 1e6), flags, text)
        return font, rect.height() + 2 * PADDING

    # Tìm nhị phân trên cỡ nguyên: đúng tới từng px (bước nhân 0,9 trước đây bỏ qua 13 px giữa
    # 14 và 12, đúng cỡ hay gặp ở khung menu cao 22 px) và ít lần đo hơn.
    best = measure(hi)
    if best[1] <= height:
        return best
    low = measure(lo)
    if low[1] > height:
        return low  # cỡ nhỏ nhất vẫn tràn: trả chiều cao thật cần
    while hi - lo > 1:
        mid = (lo + hi) // 2
        trial = measure(mid)
        if trial[1] <= height:
            lo, low = mid, trial
        else:
            hi = mid
    return low


MAX_WIDEN = 2.5  # nới khung sang phải tối đa gấp mấy lần chiều rộng gốc


def replace_slack(h: float) -> float:
    """Chữ dịch được cao hơn khung chữ gốc bấy nhiêu px (chia đều trên dưới).

    Khung OCR ôm sát nét chữ, còn một dòng chữ Qt cao khoảng 1,33 cỡ chữ (chừa chỗ cho dấu
    tiếng Việt). Không có phần nới này, chữ dịch chỉ bằng khoảng 2/3 chữ gốc trong game (thử
    Master Duel 24/12: "nhìn lệch, không đồng bộ").
    """
    return min(0.3 * h, 12.0)


def single_line(item: OverlayItem, font: QFont) -> bool:
    """Khung gốc chỉ có một dòng chữ (nút, tiêu đề, nhãn): căn giữa bản dịch như chữ gốc."""
    return item.h < 1.6 * QFontMetricsF(font).height()


def _row_limits(item: OverlayItem, others: list[OverlayItem], area_w: float) -> tuple[float, float]:
    """Mép trái, mép phải có thể nới tới: sát khung khác cùng hàng (cách 2 px) và mép lớp phủ."""
    left, right = 0.0, area_w
    for o in others:
        if o is item or not o.text:
            continue
        if not (o.y < item.y + item.h and o.y + o.h > item.y):
            continue
        if o.x >= item.x + item.w - 1:
            right = min(right, o.x - 2)
        elif o.x + o.w <= item.x + 1:
            left = max(left, o.x + o.w + 2)
    return left, right


def _col_room(item: OverlayItem, others: list[OverlayItem], area_h: float) -> float:
    """Khoảng trống nhỏ hơn trong hai phía trên/dưới, tới khung khác cùng cột hoặc mép lớp phủ."""
    above, below = item.y, area_h - (item.y + item.h)
    for o in others:
        if o is item or not o.text:
            continue
        if not (o.x < item.x + item.w and o.x + o.w > item.x):
            continue
        if o.y + o.h <= item.y + 1:
            above = min(above, item.y - (o.y + o.h) - 1)
        elif o.y >= item.y + item.h - 1:
            below = min(below, o.y - (item.y + item.h) - 1)
    return max(0.0, min(above, below))


def widen_for_overflow(
    item: OverlayItem,
    text: str,
    base: QFont,
    max_px: float,
    min_px: float,
    others: list[OverlayItem],
    area_w: float,
    limit_h: float | None = None,
    center: bool = False,
) -> tuple[QFont, float, float, float] | None:
    """Che chữ gốc mà chữ tràn khung: thử nới khung ngang để chữ vừa chiều cao cho phép.

    Nhãn ngắn (nút, mục menu) dịch ra tiếng Việt thường dài hơn; nới xuống thì đè lên dòng dưới
    và bị khung của dòng dưới che mất. center=False: nới sang phải; center=True: nới đều hai
    bên (chữ căn giữa như nút trong game), không đủ chỗ hai bên thì nới sang phải. Chỉ nới tới
    sát khung khác cùng hàng, không quá mép lớp phủ và không quá MAX_WIDEN lần chiều rộng gốc.
    Trả về (font, x, rộng, cao cần) hoặc None nếu không có chỗ hay nới vẫn không vừa.
    """
    limit = item.h if limit_h is None else limit_h
    left, right = _row_limits(item, others, area_w)
    flags = int(Qt.TextFlag.TextWordWrap)
    extra = item.w * (MAX_WIDEN - 1)
    tries: list[tuple[float, float]] = []  # (x, rộng tối đa)
    if center:
        side = min(extra / 2, item.x - left, right - (item.x + item.w))
        if side > 0.5:
            tries.append((item.x - side, item.w + 2 * side))
    tries.append((item.x, min(right, item.x + item.w + extra) - item.x))
    for x, room in tries:
        if room <= item.w + 1:
            continue
        font, needed = fit_font(base, text, room, limit, max_px, min_px)
        if needed > limit + 0.5:
            continue
        rect = QFontMetricsF(font).boundingRect(QRectF(0, 0, room - 2 * PADDING, 1e6), flags, text)
        width = max(item.w, min(room, rect.width() + 2 * PADDING + 1))
        if center and x < item.x:
            x = item.x + item.w / 2 - width / 2  # giữ tâm khung gốc
        return font, x, width, needed
    return None


def layout_replace(
    item: OverlayItem,
    text: str,
    base: QFont,
    max_px: float,
    min_px: float,
    others: list[OverlayItem],
    area_w: float,
    area_h: float,
) -> tuple[QFont, QRectF, bool]:
    """Khung và cỡ chữ khi che chữ gốc. Trả về (font, khung, căn giữa).

    Chữ được cao hơn khung gốc một chút (replace_slack), khung nới đều trên dưới quanh chữ gốc.
    Khung một dòng thì căn giữa. Vẫn tràn thì nới ngang; hết chỗ thì nới xuống như trước.
    """
    # Nới đều trên dưới nhưng không lấn sang khung khác ngay trên/dưới (menu xếp sát nhau).
    limit = item.h + min(replace_slack(item.h), 2 * _col_room(item, others, area_h))
    font, needed = fit_font(base, text, item.w, limit, max_px, min_px)
    center = single_line(item, font)
    x, width = item.x, item.w
    if needed > limit + 0.5:
        wide = widen_for_overflow(item, text, base, max_px, min_px, others, area_w, limit, center)
        if wide is not None:
            font, x, width, needed = wide
    if needed > limit + 0.5:
        box = place_box(item, needed, DisplayMode.REPLACE, area_h)
        return font, box, center
    h = max(item.h, needed)
    y = item.y - (h - item.h) / 2
    y = min(max(0.0, y), max(0.0, area_h - h))
    x = min(max(0.0, x), max(0.0, area_w - width))
    return font, QRectF(x, y, width, h), center


def place_box(item: OverlayItem, needed: float, mode: DisplayMode, area_h: float) -> QRectF:
    """Khung vẽ bản dịch, luôn nằm trong màn hình (area_h = chiều cao lớp phủ).

    Che chữ gốc: đè đúng khung gốc; chữ dài hơn khung thì nới xuống, sát đáy thì đẩy lên.
    Song ngữ: đặt ngay dưới chữ gốc; không đủ chỗ (phụ đề sát đáy màn hình) thì đặt lên trên.
    """
    if mode is DisplayMode.REPLACE:
        h = max(item.h, needed)
        y = item.y if item.y + h <= area_h else max(0.0, area_h - h)
        return QRectF(item.x, y, item.w, h)
    y = item.y + item.h + 2
    if y + needed > area_h:
        above = item.y - needed - 2
        y = above if above >= 0 else max(0.0, area_h - needed)
    return QRectF(item.x, y, item.w, needed)


class OverlayWindow(QWidget):
    items_changed = Signal(list)

    def __init__(self, mode: DisplayMode = DisplayMode.REPLACE, opacity: float = 0.92) -> None:
        super().__init__(None, _FLAGS)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._items: list[OverlayItem] = []
        self.mode = mode
        self.opacity = max(0.1, min(1.0, opacity))
        self.max_font_px = 48.0
        # Không co nhỏ hơn cỡ này: dưới khoảng 12 px, chữ hai dấu (Ỗ, Ẫ, Ữ) dính dấu ở mọi phông
        # (soi trên laptop 24/12); thà nới khung còn hơn chữ không đọc được.
        self.min_font_px = DEFAULT_MIN_FONT_PX
        self.base_font = QFont(DEFAULT_FONT)
        self.text_style = STYLE_BOX  # kiểu chữ ở chế độ song ngữ: nền tối hoặc chữ viền
        self.bg_mode = BG_BLEND  # nền khi che chữ gốc: hoà theo ảnh gốc hoặc màu trơn
        self._images: list[QImage | None] = []
        self.items_changed.connect(self.set_items)
        self.capture_excluded: bool | None = None

    def showEvent(self, event) -> None:  # noqa: ANN001, N802
        super().showEvent(event)
        if sys.platform == "win32" and self.capture_excluded is None:
            from dichtat.platform.win32 import exclude_from_capture

            self.capture_excluded = exclude_from_capture(int(self.winId()))

    def set_font(self, family: str, bold: bool = False) -> None:
        font = QFont(family or DEFAULT_FONT)
        font.setBold(bold)
        self.base_font = tune_font(font)
        self.update()

    def set_items(self, items: list[OverlayItem]) -> None:
        self._items = list(items)
        self._images = [
            patch_to_qimage(i.bg_image) if i.bg_image is not None and i.bg_image.size else None
            for i in self._items
        ]
        self.update()

    def clear(self) -> None:
        self.set_items([])

    def paintEvent(self, event) -> None:  # noqa: ANN001, ARG002, N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        # Chữ canh giữa theo chiều dọc: bản dịch ngắn hơn khung gốc vẫn nằm đúng dòng chữ gốc.
        # TextDontClip: chữ hoa nhiều dấu (Ặ, Ỗ) ở phông có khoảng dòng hẹp không bị Qt cắt mất dấu.
        flags = (
            int(Qt.TextFlag.TextWordWrap)
            | int(Qt.AlignmentFlag.AlignLeft)
            | int(Qt.AlignmentFlag.AlignVCenter)
            | int(Qt.TextFlag.TextDontClip)
        )
        for idx, item in enumerate(self._items):
            if not item.text:
                continue
            outlined = self.mode is DisplayMode.BILINGUAL and self.text_style == STYLE_OUTLINE
            # Song ngữ (khung tự cao theo chữ): không để từ cuối ngắn như "à?”" đứng một mình.
            # Che chữ gốc thì khung chật, giữ nguyên để không phải co chữ nhỏ hơn.
            text = item.text if self.mode is DisplayMode.REPLACE else keep_last_words(item.text)
            item_flags = flags
            if self.mode is DisplayMode.REPLACE:
                font, box, center = layout_replace(
                    item,
                    text,
                    self.base_font,
                    self.max_font_px,
                    self.min_font_px,
                    self._items,
                    float(self.width()),
                    float(self.height()),
                )
                if center:
                    item_flags = (flags & ~int(Qt.AlignmentFlag.AlignLeft)) | int(
                        Qt.AlignmentFlag.AlignHCenter
                    )
            else:
                font, needed = fit_font(
                    self.base_font,
                    text,
                    item.w,
                    max(item.h, 16.0),
                    self.max_font_px,
                    self.min_font_px,
                )
                box = place_box(item, needed, self.mode, float(self.height()))
            painter.setFont(font)
            inner = box.adjusted(PADDING, PADDING, -PADDING, -PADDING)
            if outlined:
                # Không nền: chữ trắng viền đen đọc được trên mọi cảnh, không che hình game.
                fg = QColor(255, 255, 255)
                px = max(1.0, font.pixelSize() / 14)
                draw_text(painter, inner, item_flags, text, fg, outline_color_for(fg), px)
                continue
            bg = QColor(*item.bg)
            bg.setAlphaF(self.opacity)
            image = self._images[idx] if idx < len(self._images) else None
            if self.mode is DisplayMode.REPLACE and self.bg_mode == BG_BLEND and image is not None:
                # Nền dựng lại từ ảnh gốc: khớp màu chuyển của khung thoại, trông như chữ in sẵn.
                if box != QRectF(item.x, item.y, item.w, item.h):  # phần tràn dùng màu trơn
                    painter.fillRect(box, bg)
                painter.setOpacity(self.opacity)
                painter.drawImage(QRectF(item.x, item.y, item.w, item.h), image)
                painter.setOpacity(1.0)
                draw_text(painter, inner, item_flags, text, QColor(*item.fg))
                continue
            painter.fillRect(box, bg)
            draw_text(painter, inner, item_flags, text, QColor(*item.fg))
        painter.end()
