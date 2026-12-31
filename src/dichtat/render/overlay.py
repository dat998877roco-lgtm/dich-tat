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

import math
import sys
from dataclasses import dataclass, field, replace
from enum import StrEnum
from statistics import median_low

import numpy as np
from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QTextLayout,
    QTextOption,
)
from PySide6.QtWidgets import QWidget

from dichtat.core.alignment import CENTER, LEFT, RIGHT
from dichtat.render.compact import shorter
from dichtat.render.hug import Box, even_rows, hug_mask, no_bumps
from dichtat.render.icon_text import draw_icons
from dichtat.render.serif import SERIF_SCORE
from dichtat.render.style import needs_outline
from dichtat.render.text_style import (
    DEFAULT_FONT,
    STYLE_BOX,
    STYLE_OUTLINE,
    draw_text,
    keep_last_words,
    outline_color_for,
    serif_font,
    tune_font,
)
from dichtat.render.tidy_wrap import even_width, keep_compounds, plain
from dichtat.render.tint_text import TextTint, draw_tinted, moved_tints
from dichtat.render.weight import BOLD_SCORE

TALL_BOX = 56.0  # khung từ hai hàng chữ trở lên


def corner_radius(box: QRectF) -> float:
    """Bán kính bo góc khung nền: theo cạnh ngắn, khung nhỏ không tròn hẳn. Tối đa 6 px, khung
    nhiều hàng 8 px."""
    most = 8.0 if box.height() >= TALL_BOX else 6.0
    return max(0.0, min(most, min(box.width(), box.height()) * 0.25))


def fill_rounded(painter: QPainter, box: QRectF, color: QColor) -> None:
    """Tô khung nền bo góc, mép khử răng cưa (góc nhọn nhìn thô)."""
    r = corner_radius(box)
    if r < 1.0:
        painter.fillRect(box, color)
        return
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(color)
    painter.drawRoundedRect(box, r, r)
    painter.restore()


def draw_image_rounded(painter: QPainter, box: QRectF, image: QImage) -> None:
    """Vẽ nền dựng lại từ ảnh gốc trong khung bo góc, mép khử răng cưa (kiểu nền "hoà ảnh")."""
    r = corner_radius(box)
    if r < 1.0:
        painter.drawImage(box, image)
        return
    path = QPainterPath()
    path.addRoundedRect(box, r, r)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    painter.setClipPath(path)
    painter.drawImage(box, image)
    painter.restore()


def text_rows(font: QFont, text: str, rect: QRectF, flags: int) -> list[Box]:
    """Khung từng hàng chữ dịch khi draw_text vẽ nó tự xuống dòng trong `rect`."""
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WordWrap)
    layout = QTextLayout(text.replace("\n", "\u2028"), font)
    layout.setTextOption(option)
    layout.beginLayout()
    lines = []
    while (line := layout.createLine()).isValid():
        line.setLineWidth(rect.width())
        lines.append((line.naturalTextWidth(), line.height()))
    layout.endLayout()
    y = rect.top()
    spare = rect.height() - sum(h for _, h in lines)
    if flags & int(Qt.AlignmentFlag.AlignVCenter):
        y += spare / 2
    elif flags & int(Qt.AlignmentFlag.AlignBottom):
        y += spare
    rows = []
    for w, h in lines:
        x = rect.left()
        if flags & int(Qt.AlignmentFlag.AlignHCenter):
            x += (rect.width() - w) / 2
        elif flags & int(Qt.AlignmentFlag.AlignRight):
            x += rect.width() - w
        rows.append((x, y, x + w, y + h))
        y += h
    return rows


HUG_PAD = 4.0  # đệm quanh hàng chữ dịch


def hug_boxes(item: OverlayItem, lay: ReplaceLayout) -> tuple[Box, ...]:
    """Các hàng mà khung nền phải ôm, so với góc khung `item`: chữ gốc phải che và chữ dịch phải
    đỡ, không ra ngoài khung. Rỗng: dùng cả khung (một hàng, không biết khung từng hàng)."""
    if len(item.rows) < 2 or item.angle or item.icons:
        return ()
    height = median_low([b[3] - b[1] for b in item.rows])
    old = even_rows(item.rows, height)
    # Hàng đầu, hàng cuối ra tới mép khung: khung có khi cao hơn chữ (chữ nhỏ phiên âm bên trên).
    old[0] = (old[0][0], 0.0, *old[0][2:])
    old[-1] = (*old[-1][:3], item.h)
    if lay.single:
        ink = QFontMetricsF(lay.font).horizontalAdvance(lay.text)
        r = lay.text_rect
        new = [(r.left(), r.top(), r.left() + ink, r.bottom())]
    else:
        new = text_rows(lay.font, lay.text, lay.text_rect, lay.flags)
    if not new:
        return ()
    new = even_rows(new, new[0][3] - new[0][1])
    new = [
        (
            max(0.0, x0 - item.x - HUG_PAD),
            max(0.0, y0 - item.y),
            min(item.w, x1 - item.x + HUG_PAD),
            min(item.h, y1 - item.y),
        )
        for x0, y0, x1, y1 in new
    ]
    # Cắt theo mọi mép ngang rồi lấy bề rộng chung, để hai chồng hàng lệch nhau không ra răng cưa.
    cuts = sorted({v for _, y0, _, y1 in (*old, *new) for v in (y0, y1)})
    strips = []
    for y0, y1 in zip(cuts, cuts[1:], strict=False):
        hit = [b for b in (*old, *new) if b[1] < y1 - 0.01 and b[3] > y0 + 0.01]
        if hit:
            strips.append((min(b[0] for b in hit), y0, max(b[2] for b in hit), y1))
    return tuple(no_bumps(even_rows(strips, height)))


def draw_hugged(
    painter: QPainter, box: QRectF, boxes: tuple[Box, ...], fill: QImage | QColor
) -> None:
    """Vẽ nền ôm theo `boxes` (so với góc `box`), mép mịn, ở đúng độ phân giải màn hình."""
    ratio = painter.device().devicePixelRatioF()
    w, h = max(1, round(box.width() * ratio)), max(1, round(box.height() * ratio))
    radius = corner_radius(box) * ratio
    scaled = tuple(tuple(round(v * ratio, 1) for v in b) for b in boxes)
    alpha = hug_mask(w, h, scaled, round(radius, 1))
    layer = QImage(w, h, QImage.Format.Format_ARGB32_Premultiplied)
    layer.fill(fill if isinstance(fill, QColor) else 0)
    p = QPainter(layer)
    if isinstance(fill, QImage):
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.drawImage(QRectF(0, 0, w, h), fill)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
    p.drawImage(0, 0, QImage(alpha.data, w, h, w, QImage.Format.Format_Alpha8))
    p.end()
    painter.drawImage(box, layer)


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
    # (x, y, w, h) chỗ đặt chữ khi che chữ gốc nếu khác khung (lòng bong bóng tròn,
    # chỗ trống cạnh chữ gốc); None: khung
    text_box: tuple[float, float, float, float] | None = None
    src_px: float | None = None  # cỡ chữ gốc của nhãn một dòng (render/style.py); None: chưa đo
    insets: tuple[float, float] | None = None  # nét chữ gốc cách mép trái, mép phải khung
    weight: float | None = None  # chữ gốc: 0 như chữ thường, 1 như chữ đậm (render/weight.py)
    align: str | None = None  # căn như chữ gốc: "left", "center", "right"; None: chưa biết
    # Hình phím vẽ vào các chỗ chừa sẵn trong `text`, theo thứ tự (place_icons)
    icons: tuple[np.ndarray, ...] = field(default=(), compare=False, repr=False)
    serif: float | None = None  # chữ gốc: dương là có chân (render/serif.py); None: chưa đo
    # Cụm từ khác màu trong `text`: (đầu, cuối, màu), như chữ gốc (render/word_colors.py)
    tints: tuple[TextTint, ...] = ()
    # Các hàng chữ gốc đã nới đệm (trái, trên, phải, dưới, so với góc khung): khung nền ôm theo.
    rows: tuple[Box, ...] = ()
    # Chữ gốc nghiêng: khung (x, y, w, h) và nền là của chữ đã xoay cho nằm ngang, vẽ thì xoay
    # quanh tâm khung bấy nhiêu độ (dương: theo chiều kim đồng hồ).
    angle: float = 0.0


def upright(item: OverlayItem) -> OverlayItem:
    """Khung ngang ôm trọn khung nghiêng (chế độ song ngữ vẫn đặt bản dịch nằm ngang bên dưới)."""
    if not item.angle:
        return item
    c, s = abs(math.cos(math.radians(item.angle))), abs(math.sin(math.radians(item.angle)))
    w, h = item.w * c + item.h * s, item.w * s + item.h * c
    x, y = item.x + (item.w - w) / 2, item.y + (item.h - h) / 2
    return replace(item, x=x, y=y, w=w, h=h, angle=0.0)


def _flat_center(item: OverlayItem, angle: float) -> tuple[float, float]:
    """Tâm khung khi xoay cả màn hình cho chữ nghiêng `angle` độ nằm ngang."""
    x, y = item.x + item.w / 2, item.y + item.h / 2
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return x * c + y * s, y * c - x * s


def text_item(item: OverlayItem) -> OverlayItem:
    """Khung để bố cục chữ: chỗ đặt chữ riêng nếu có, không thì chính khung che."""
    if item.text_box is None:
        return item
    x, y, w, h = item.text_box
    return replace(item, x=x, y=y, w=w, h=h, text_box=None)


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

    Vừa là vừa cả hai chiều: Qt không ngắt giữa một từ, từ dài hơn bề ngang thì thò ra ngoài
    (laptop 24/12, truyện Hàn: "Komona!" cỡ 48 px trong bong bóng rộng 60 px, chỉ thấy "Komo").
    Nếu ở cỡ nhỏ nhất vẫn không vừa, trả về chiều cao thật cần dùng (lớn hơn khung); tràn ngang
    thì trả về ít nhất height + 1 để bên gọi biết là không vừa.
    """
    flags = int(Qt.TextFlag.TextWordWrap)
    inner_w = max(1.0, width - 2 * PADDING)
    lo = int(max(REPLACE_MIN_PX, min(min_px, max_px)))
    hi = max(lo, int(min(height * 0.8, max_px)))

    def measure(px: int) -> tuple[QFont, float]:
        font = QFont(base)
        font.setPixelSize(px)
        tune_font(font)
        rect = QFontMetricsF(font).boundingRect(QRectF(0, 0, inner_w, 1e6), flags, text)
        needed = rect.height() + 2 * PADDING
        if rect.width() > inner_w + 0.5:
            needed = max(needed, height + 1.0)
        return font, needed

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


# Che chữ gốc: chữ dịch luôn nằm gọn trong khung chữ gốc (thử Master Duel 24/12: "không tràn
# lan ra bên ngoài"). Thiếu chỗ thì co chữ, nhỏ nhất tới cỡ này; vẫn không vừa thì rút gọn "…".
REPLACE_MIN_PX = 8


@dataclass(frozen=True, slots=True)
class ReplaceLayout:
    """Cách vẽ một khung khi che chữ gốc."""

    font: QFont
    text: str  # chữ sẽ vẽ (đã rút gọn bằng "…" nếu cỡ nhỏ nhất vẫn không vừa)
    box: QRectF  # khung nền: đúng khung chữ gốc
    text_rect: QRectF  # vùng đưa cho draw_text
    flags: int
    single: bool  # một dòng, căn giữa theo nét chữ


_SINGLE_FLAGS = (
    int(Qt.AlignmentFlag.AlignLeft) | int(Qt.AlignmentFlag.AlignTop) | int(Qt.TextFlag.TextDontClip)
)
_H_ALIGN = {
    LEFT: int(Qt.AlignmentFlag.AlignLeft),
    CENTER: int(Qt.AlignmentFlag.AlignHCenter),
    RIGHT: int(Qt.AlignmentFlag.AlignRight),
}


def wrap_flags(align: str | None) -> int:
    """Cờ vẽ chữ tự xuống dòng, căn ngang như chữ gốc (chưa biết thì căn trái).

    TextDontClip: chữ hoa nhiều dấu (Ặ, Ỗ) ở phông có khoảng dòng hẹp không bị Qt cắt mất dấu.
    """
    return (
        int(Qt.TextFlag.TextWordWrap)
        | _H_ALIGN.get(align or LEFT, _H_ALIGN[LEFT])
        | int(Qt.AlignmentFlag.AlignVCenter)
        | int(Qt.TextFlag.TextDontClip)
    )


def _font_px(base: QFont, px: int) -> QFont:
    font = QFont(base)
    font.setPixelSize(px)
    tune_font(font)
    return font


def fit_single_line(
    base: QFont, text: str, width: float, height: float, max_px: float
) -> tuple[QFont, QRectF] | None:
    """Cỡ lớn nhất để text trên MỘT dòng có nét chữ (kể cả dấu tiếng Việt) vừa width x height.

    Đo theo nét chữ thật (tightBoundingRect), không theo chiều cao dòng của phông (khoảng
    1,33 cỡ chữ): khung OCR ôm sát nét chữ gốc, đo theo dòng thì chữ dịch chỉ bằng 2/3 chữ game.
    Trả về (font, khung nét chữ so với đường chân chữ) hoặc None nếu cỡ nhỏ nhất vẫn không vừa.
    """
    if width < 1 or height < 1 or not text.strip():
        return None

    def measure(px: int) -> tuple[QFont, QRectF, bool]:
        font = _font_px(base, px)
        fm = QFontMetricsF(font)
        ink = fm.tightBoundingRect(text)
        ok = ink.height() <= height + 0.5 and ink.width() <= width + 0.5
        return font, ink, ok

    lo = REPLACE_MIN_PX
    hi = max(lo, int(min(max_px, 1.6 * height)))
    font, ink, ok = measure(lo)
    if not ok:
        return None
    best = (font, ink)
    top = measure(hi)
    if top[2]:
        return top[0], top[1]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        trial = measure(mid)
        if trial[2]:
            lo, best = mid, (trial[0], trial[1])
        else:
            hi = mid
    return best


def _in_bubble(item: OverlayItem) -> bool:
    """Chữ đặt trong lòng bong bóng thoại: chỗ đặt chữ hẹp hơn khung che, không phải nới ra."""
    return item.text_box is not None and item.text_box[2] <= item.w


def _edge_indent(inner: QRectF, text_w: float, inset: float | None = None) -> float:
    """Lùi chữ vào từ mép khung cho trùng mép chữ gốc, nếu còn chỗ.

    `inset`: khoảng cách đã đo. Không có thì ước theo phần khung che nới ra quanh chữ gốc, 3-6 pixel
    (cover_pad trong app/window_mode.py)."""
    if inset is None:
        inset = min(max(2.0, 0.1 * inner.height()), 6.0)
    return max(0.0, min(inner.width() - text_w - 1, inset))


def _wrap_rect(font: QFont, text: str, inner: QRectF, align: str | None) -> QRectF:
    """Vùng vẽ đoạn tự xuống dòng, lùi vào ở phía chữ gốc thẳng mép."""
    if align == CENTER:
        spare = inner.width() - even_width(font, text, inner.width())
        return inner.adjusted(spare / 2, 0, -spare / 2, 0)
    if align not in (LEFT, RIGHT):
        return inner
    flags = int(Qt.TextFlag.TextWordWrap)
    space = QRectF(0, 0, inner.width(), 1e6)
    indent = _edge_indent(inner, QFontMetricsF(font).boundingRect(space, flags, text).width())
    return inner.adjusted(indent if align == LEFT else 0, 0, -indent if align == RIGHT else 0, 0)


def _single_rect(font: QFont, ink: QRectF, inner: QRectF, item: OverlayItem) -> QRectF:
    """Vùng vẽ một dòng sao cho nét chữ nằm giữa khung theo chiều dọc, còn chiều ngang thì sát
    mép mà chữ gốc thẳng theo (chưa biết thì nằm giữa).

    Căn theo nét chữ chứ không theo bề rộng chữ (advance): nét chữ nghiêng, chữ có đuôi
    thò ra ngoài advance vài pixel, căn theo advance thì lòi ra mép khung.
    """
    fm = QFontMetricsF(font)
    baseline = inner.center().y() - (ink.top() + ink.bottom()) / 2
    left, right = item.insets or (None, None)
    if item.align == LEFT:
        x0 = inner.left() + _edge_indent(inner, ink.width(), left) - ink.left()
    elif item.align == RIGHT:
        x0 = inner.right() - _edge_indent(inner, ink.width(), right) - ink.right()
    else:
        x0 = inner.center().x() - (ink.left() + ink.right()) / 2
    width = max(fm.horizontalAdvance(" ") + ink.right(), inner.right() - x0)
    return QRectF(x0, baseline - fm.ascent(), width, fm.height())


def _elide_wrapped(font: QFont, text: str, width: float, height: float) -> str:
    """Bỏ bớt từ cuối, thêm "…", tới khi chữ tự xuống dòng vừa khung (cả bề ngang: từ dài
    hơn khung không bị Qt ngắt mà thò ra ngoài)."""
    fm = QFontMetricsF(font)
    flags = int(Qt.TextFlag.TextWordWrap)

    def fits(s: str) -> bool:
        rect = fm.boundingRect(QRectF(0, 0, width, 1e6), flags, s)
        return rect.height() <= height + 0.5 and rect.width() <= width + 0.5

    if fits(text):
        return text
    words = text.split(" ")  # chỗ chừa cho hình phím là dấu cách không ngắt, giữ nguyên
    while words:
        candidate = " ".join(words) + "…"
        if fits(candidate):
            return candidate
        words.pop()
    return fm.elidedText(text, Qt.TextElideMode.ElideRight, width)


def layout_ink(lay: ReplaceLayout) -> QRectF:
    """Khung nét chữ thật sẽ vẽ (để kiểm tra chữ dịch nằm trong khung chữ gốc)."""
    fm = QFontMetricsF(lay.font)
    if lay.single:
        ink = fm.tightBoundingRect(lay.text)
        x0 = lay.text_rect.x()
        baseline = lay.text_rect.y() + fm.ascent()
        return QRectF(x0 + ink.x(), baseline + ink.y(), ink.width(), ink.height())
    return fm.boundingRect(lay.text_rect, lay.flags, lay.text)


SAME_SIZE = 0.15  # hai nhãn chênh cỡ chữ gốc không quá mức này là cùng cỡ


def _size_cap(item: OverlayItem, max_px: float) -> float:
    """Chữ dịch không to hơn chữ gốc: khung OCR rộng rãi thì chữ ngắn hay phình to."""
    if not item.src_px:
        return max_px
    return max(float(REPLACE_MIN_PX), min(max_px, round(item.src_px)))


def _same_column(a: OverlayItem, b: OverlayItem) -> bool:
    """Cùng cột (mục menu dọc) hoặc cùng hàng (các tab nằm ngang) và cao gần bằng nhau."""
    if a.src_px and b.src_px:
        if abs(a.src_px - b.src_px) > SAME_SIZE * min(a.src_px, b.src_px):
            return False
    elif abs(a.h - b.h) > 2:
        return False
    if a.angle or b.angle:
        if abs(a.angle - b.angle) > 3:
            return False
        (ax, ay), (bx, by) = _flat_center(a, a.angle), _flat_center(b, a.angle)
        left = abs((ax - a.w / 2) - (bx - b.w / 2))
        return abs(ay - by) <= 3 or left <= 8 or abs(ax - bx) <= 8
    if abs((a.y + a.h / 2) - (b.y + b.h / 2)) <= 3:
        return True
    return abs(a.x - b.x) <= 4 or abs((a.x + a.w / 2) - (b.x + b.w / 2)) <= 4


def _bases(items: list[OverlayItem], base: QFont) -> list[QFont]:
    """Phông cho từng khung: đậm khi chữ gốc đậm, có chân khi chữ gốc có chân. Các nhãn nối nhau
    theo cột hay hàng và cùng cỡ quyết chung theo số đo ở giữa, nên một menu không có mục đậm mục
    thường, không lẫn hai kiểu phông."""
    out = [base] * len(items)
    # Người dùng đã tự chọn phông hay chọn in đậm cho mọi chữ thì theo người dùng.
    family = serif_font() if base.family() == DEFAULT_FONT else None
    left = list(range(len(items)))
    while left:
        group = [left.pop()]
        for i in group:  # group dài thêm trong lúc duyệt: nhãn kề của nhãn kề cũng vào nhóm
            if not items[i].src_px:
                continue  # đoạn văn, khung thoại: tự quyết
            near = [j for j in left if items[j].src_px and _same_column(items[i], items[j])]
            group += near
            left = [j for j in left if j not in near]
        # Đoạn văn, bong bóng thoại: bề dày nét không đo được chắc.
        labels = [items[i] for i in group if items[i].src_px]
        weights = [it.weight for it in labels if it.weight is not None]
        serifs = [items[i].serif for i in group if items[i].serif is not None]
        heavy = not base.bold() and weights and median_low(weights) > BOLD_SCORE
        footed = family and serifs and median_low(serifs) > SERIF_SCORE
        if not heavy and not footed:
            continue
        font = QFont(base)
        if heavy:
            font.setBold(True)
        if footed:
            font.setFamily(family)
        for i in group:
            out[i] = font
    return out


def layout_replace_all(
    items: list[OverlayItem], base: QFont, max_px: float
) -> list[ReplaceLayout | None]:
    """Bố cục mọi khung khi che chữ gốc, cho các nhãn cùng cột cùng cỡ chữ đều nhau.

    Chữ game trong một menu cùng một cỡ; bản dịch dài ngắn khác nhau nên mỗi nhãn co một cỡ,
    nhìn lổn nhổn. Nhãn một dòng cao gần bằng nhau (chênh tối đa 2 px) và thẳng cột (cùng
    mép trái hoặc cùng tâm) hoặc thẳng hàng (các tab) được hạ về cỡ trung vị của nhóm nếu to
    hơn; nhãn nhỏ hơn giữ cỡ của nó (không phóng to để khỏi tràn).
    """
    items = [text_item(it) for it in items]  # bố cục theo chỗ đặt chữ (lòng bong bóng)
    fonts = _bases(items, base)
    lays: list[ReplaceLayout | None] = [
        layout_replace(it, it.text, font, _size_cap(it, max_px)) if it.text else None
        for it, font in zip(items, fonts, strict=True)
    ]
    for i, lay in enumerate(lays):
        if lay is not None and (tight := _shorter_layout(items[i], lay, fonts[i], max_px)):
            items[i], lays[i] = tight
    singles = [i for i, lay in enumerate(lays) if lay is not None and lay.single]

    for i in singles:
        group = [j for j in singles if _same_column(items[i], items[j])]
        if len(group) < 3:
            continue
        sizes = sorted(lays[j].font.pixelSize() for j in group)
        median = sizes[len(sizes) // 2]
        if lays[i].font.pixelSize() > median:
            lays[i] = layout_replace(items[i], items[i].text, fonts[i], median)

    # Đoạn văn trên trang web (tự xuống dòng) cùng một cột: cùng cỡ chữ gốc, nhưng mỗi bản dịch
    # dài ngắn khác nhau nên mỗi đoạn co một cỡ, đoạn 15 px cạnh đoạn 12 px nhìn lổn nhổn. Đoạn to
    # hơn trung vị dưới của cột được hạ về đó; đoạn nhỏ hơn giữ cỡ của nó (không tràn khung).
    wraps = [i for i, lay in enumerate(lays) if lay is not None and not lay.single]

    def same_page_column(a: OverlayItem, b: OverlayItem) -> bool:
        if a.angle or b.angle:
            return False
        return abs(a.x - b.x) <= 8 and abs(a.w - b.w) <= 0.15 * max(a.w, b.w)

    wanted: dict[int, int] = {}
    for i in wraps:
        group = [j for j in wraps if same_page_column(items[i], items[j])]
        if len(group) < 2:
            continue
        sizes = sorted(lays[j].font.pixelSize() for j in group)
        lower = sizes[(len(sizes) - 1) // 2]
        if lays[i].font.pixelSize() > lower:
            wanted[i] = lower
    for i, px in wanted.items():
        lays[i] = layout_replace(items[i], items[i].text, fonts[i], px)
    return lays


# Bản dịch tiếng Việt thường dài hơn chữ game; thay vì chỉ co nhỏ chữ, thử nén ngang còn 88% (ý
# tưởng nén ngang trước khi giảm cỡ của OverSub, chỉ học ý tưởng). Chỉ dùng khi cỡ chữ to hơn ít
# nhất CONDENSE_GAIN lần (và 1 px) hoặc tránh được phải rút gọn "…".
CONDENSE_STRETCH = 88
CONDENSE_GAIN = 1.08


def _elided(lay: ReplaceLayout, text: str) -> bool:
    return plain(lay.text) != plain(text)


# Chữ dịch nhỏ hơn mức này so với chữ gốc thì thử cách nói ngắn hơn (render/compact.py).
SMALL_TEXT = 0.85


def _shorter_layout(
    item: OverlayItem, lay: ReplaceLayout, base: QFont, max_px: float
) -> tuple[OverlayItem, ReplaceLayout] | None:
    """Bố cục với câu rút gọn cùng nghĩa, chỉ khi nhờ đó chữ to hơn rõ hoặc khỏi bị cắt "…"."""
    if item.icons:  # dấu cách trong câu đang giữ chỗ cho hình phím
        return None
    cut = _elided(lay, item.text)
    before = lay.font.pixelSize()
    if not cut and (not item.src_px or before >= SMALL_TEXT * item.src_px):
        return None
    text = shorter(item.text)
    if text == item.text:
        return None
    new = layout_replace(item, text, base, _size_cap(item, max_px))
    after = new.font.pixelSize()
    if (cut and not _elided(new, text)) or after >= max(before + 1, before * CONDENSE_GAIN):
        return replace(item, text=text), new
    return None


def layout_replace(item: OverlayItem, text: str, base: QFont, max_px: float) -> ReplaceLayout:
    """Như _layout_replace, thêm cách nén ngang chữ nếu nhờ đó chữ to hơn rõ hoặc khỏi rút gọn.

    Laptop 24/12, Master Duel: bản dịch dài hơn tên nút nên co còn nhỏ hơn hẳn chữ game ("phông
    chữ không đồng bộ với chữ trong game")."""
    normal = _layout_replace(item, text, base, max_px)
    if base.stretch() not in (0, 100):  # phông đã đặt độ rộng riêng: giữ nguyên
        return normal
    narrow_base = QFont(base)
    narrow_base.setStretch(CONDENSE_STRETCH)
    narrow = _layout_replace(item, text, narrow_base, max_px)
    a, b = normal.font.pixelSize(), narrow.font.pixelSize()
    if _elided(normal, text) and not _elided(narrow, text):
        return narrow
    if not _elided(narrow, text) and b >= a + 1 and b >= a * CONDENSE_GAIN:
        return narrow
    return normal


def _layout_replace(item: OverlayItem, text: str, base: QFont, max_px: float) -> ReplaceLayout:
    """Khung và cỡ chữ khi che chữ gốc: luôn trong khung chữ gốc, cỡ lớn nhất vừa khung.

    So hai cách: một dòng căn giữa (nút, tiêu đề, nhãn: cỡ đo theo nét chữ nên gần bằng chữ
    gốc) và tự xuống dòng (đoạn văn), lấy cách cho chữ to hơn. Cỡ nhỏ nhất vẫn không vừa thì
    rút gọn bằng "…" chứ không tràn ra ngoài.
    """
    box = QRectF(item.x, item.y, item.w, item.h)
    # Khung item đã nới PAD quanh khung OCR (overlay_items), nên dùng trọn khung, không chừa
    # PADDING như chế độ song ngữ: nét chữ dịch vẫn nằm trong khung che.
    inner = QRectF(box)
    # Đo theo nét chữ thì không thấy chỗ chừa cho hình phím: có hình thì đo theo dòng.
    single = (
        None if item.icons else fit_single_line(base, text, inner.width(), inner.height(), max_px)
    )
    wrap_font, needed = fit_font(
        base, text, item.w + 2 * PADDING, item.h + 2 * PADDING, max_px, REPLACE_MIN_PX
    )
    wrap_ok = needed <= item.h + 2 * PADDING + 0.5
    if single is not None and (not wrap_ok or single[0].pixelSize() >= wrap_font.pixelSize()):
        font, ink = single
        where = _single_rect(font, ink, inner, item)
        return ReplaceLayout(font, text, box, where, _SINGLE_FLAGS, True)
    flags = wrap_flags(item.align)
    if wrap_ok:
        if not item.icons:  # dấu cách không ngắt đang giữ chỗ cho hình phím
            text = keep_compounds(wrap_font, text, inner.width())
        where = _wrap_rect(wrap_font, text, inner, item.align)
        return ReplaceLayout(wrap_font, text, box, where, flags, False)
    # Cỡ nhỏ nhất vẫn không vừa: rút gọn.
    font = _font_px(base, REPLACE_MIN_PX)
    fm = QFontMetricsF(font)
    if inner.height() < 2 * fm.height():
        short = fm.elidedText(text, Qt.TextElideMode.ElideRight, inner.width())
        ink = fm.tightBoundingRect(short or "…")
        where = _single_rect(font, ink, inner, item)
        return ReplaceLayout(font, short, box, where, _SINGLE_FLAGS, True)
    short = _elide_wrapped(font, text, inner.width(), inner.height())
    where = _wrap_rect(font, short, inner, item.align)
    return ReplaceLayout(font, short, box, where, flags, False)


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
        # Song ngữ: không co nhỏ hơn cỡ này (dưới khoảng 12 px chữ hai dấu Ỗ, Ẫ, Ữ dính dấu ở mọi
        # phông, soi trên laptop 24/12), khung tự cao thêm. Che chữ gốc thì chữ luôn nằm trong
        # khung chữ gốc, co tới REPLACE_MIN_PX (anh chủ máy chọn 24/12: không tràn ra ngoài).
        self.min_font_px = DEFAULT_MIN_FONT_PX
        self.base_font = QFont(DEFAULT_FONT)
        self.text_style = STYLE_BOX  # kiểu chữ ở chế độ song ngữ: nền tối hoặc chữ viền
        self.bg_mode = BG_BLEND  # nền khi che chữ gốc: hoà theo ảnh gốc hoặc màu trơn
        self._images: list[QImage | None] = []
        self._edged: list[bool] = []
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
        # Chữ in thẳng lên tranh, cảnh game: chỗ sáng chỗ tối, thêm viền mới đọc được.
        self._edged = [
            image is not None and not _in_bubble(item) and needs_outline(item.bg_image, item.fg)
            for item, image in zip(self._items, self._images, strict=True)
        ]
        self.update()

    def clear(self) -> None:
        self.set_items([])

    def paintEvent(self, event) -> None:  # noqa: ANN001, ARG002, N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        lays = (
            layout_replace_all(self._items, self.base_font, self.max_font_px)
            if self.mode is DisplayMode.REPLACE
            else []
        )
        for idx, item in enumerate(self._items):
            if not item.text:
                continue
            outlined = self.mode is DisplayMode.BILINGUAL and self.text_style == STYLE_OUTLINE
            # Song ngữ (khung tự cao theo chữ): không để từ cuối ngắn như "à?”" đứng một mình.
            # Che chữ gốc thì khung chật, giữ nguyên để không phải co chữ nhỏ hơn.
            text = item.text if self.mode is DisplayMode.REPLACE else keep_last_words(item.text)
            # Chữ canh giữa theo chiều dọc: bản dịch ngắn hơn khung gốc vẫn nằm đúng dòng chữ gốc.
            item_flags = wrap_flags(item.align)
            if self.mode is DisplayMode.REPLACE:
                lay = lays[idx] or layout_replace(
                    text_item(item), text, self.base_font, self.max_font_px
                )
                font, box, text, item_flags = lay.font, lay.box, lay.text, lay.flags
                text_rect = lay.text_rect
            else:
                font, needed = fit_font(
                    self.base_font,
                    text,
                    upright(item).w,
                    max(upright(item).h, 16.0),
                    self.max_font_px,
                    self.min_font_px,
                )
                if not item.icons:
                    text = keep_compounds(font, text, upright(item).w - 2 * PADDING)
                box = place_box(upright(item), needed, self.mode, float(self.height()))
                text_rect = box.adjusted(PADDING, PADDING, -PADDING, -PADDING)
            painter.setFont(font)
            inner = text_rect
            tints = moved_tints(item.text, item.tints, text) if item.tints else ()
            if outlined:
                # Không nền: chữ trắng viền đen đọc được trên mọi cảnh, không che hình game.
                fg = QColor(255, 255, 255)
                px = max(1.0, font.pixelSize() / 14)
                draw_text(painter, inner, item_flags, text, fg, outline_color_for(fg), px)
                draw_icons(painter, item.icons, text, font, inner, item_flags)
                continue
            painter.save()
            if item.angle and self.mode is DisplayMode.REPLACE:
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
                center = QRectF(item.x, item.y, item.w, item.h).center()
                painter.translate(center)
                painter.rotate(item.angle)
                painter.translate(-center)
            bg = QColor(*item.bg)
            # Che chữ gốc: nền che kín. Nền hơi trong (độ đậm 92% trước đây) để lộ bóng chữ gốc
            # sau chữ dịch, chữ chồng lên nhau nhìn như lệch (soi ảnh ghép 24/12).
            if self.mode is not DisplayMode.REPLACE:
                bg.setAlphaF(self.opacity)
            image = self._images[idx] if idx < len(self._images) else None
            if self.mode is DisplayMode.REPLACE and self.bg_mode == BG_BLEND and image is not None:
                # Nền dựng lại từ ảnh gốc: khớp màu chuyển của khung thoại, trông như chữ in sẵn.
                area = QRectF(item.x, item.y, item.w, item.h)
                if boxes := hug_boxes(item, lay):
                    draw_hugged(painter, area, boxes, image)
                else:
                    draw_image_rounded(painter, area, image)
                fg = QColor(*item.fg)
                edge = outline_color_for(fg) if self._edged[idx] else None
                px = max(1.0, font.pixelSize() / 16) if edge is not None else 0.0
                draw_tinted(painter, inner, item_flags, text, fg, tints, edge, px)
            else:
                boxes = hug_boxes(item, lay) if self.mode is DisplayMode.REPLACE else ()
                if boxes:
                    draw_hugged(painter, QRectF(item.x, item.y, item.w, item.h), boxes, bg)
                else:
                    fill_rounded(painter, box, bg)
                draw_tinted(painter, inner, item_flags, text, QColor(*item.fg), tints)
            draw_icons(painter, item.icons, text, font, inner, item_flags)
            painter.restore()
        painter.end()
