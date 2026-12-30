"""Chọn màu nền và màu chữ cho chế độ thay thế chữ gốc (OV-01).

- `border_color`: nền màu trơn lấy từ viền quanh vùng chữ (trung vị).
- `background_patch`: nền "hoà theo ảnh gốc": dựng lại phần nền dưới chữ từ dải viền bốn phía
  (nội suy Coons), giữ được nền chuyển màu của khung thoại game thay vì một khối màu phẳng.
  Ý tưởng lấy từ chế độ phục hồi nền của MORT (github.com/kmonkeyhead/MORT, giấy phép MIT);
  phần code ở đây viết lại, đơn giản hơn, chỉ dùng numpy.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from typing import NamedTuple

import cv2
import numpy as np

from dichtat.core.models import Rect


def border_color(frame: np.ndarray, rect: Rect, ring: int = 3) -> tuple[int, int, int]:
    """Màu (R, G, B) trung vị của dải viền `ring` px quanh rect, toạ độ theo khung hình.

    Khung hình dạng BGRA hoặc BGR. Vùng chạm mép ảnh thì chỉ lấy phần viền có thật.
    """
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x - ring), max(0, rect.y - ring)
    x1, y1 = min(w, rect.right + ring), min(h, rect.bottom + ring)
    if x1 <= x0 or y1 <= y0:
        return (0, 0, 0)
    patch = frame[y0:y1, x0:x1, :3]
    mask = np.ones(patch.shape[:2], dtype=bool)
    ix0, iy0 = rect.x - x0, rect.y - y0
    ix1, iy1 = ix0 + rect.w, iy0 + rect.h
    mask[max(0, iy0) : max(0, iy1), max(0, ix0) : max(0, ix1)] = False
    pixels = patch[mask] if mask.any() else patch.reshape(-1, 3)
    b, g, r = np.median(pixels, axis=0)
    return int(r), int(g), int(b)


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    def ch(c: int) -> float:
        v = c / 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * ch(r) + 0.7152 * ch(g) + 0.0722 * ch(b)


def text_color_for(bg: tuple[int, int, int]) -> tuple[int, int, int]:
    """Đen hoặc trắng, chọn màu có độ tương phản cao hơn với nền."""
    lum = relative_luminance(bg)
    contrast_white = 1.05 / (lum + 0.05)
    contrast_black = (lum + 0.05) / 0.05
    return (255, 255, 255) if contrast_white >= contrast_black else (0, 0, 0)


def _smooth(v: np.ndarray, k: int = 5) -> np.ndarray:
    """Làm mượt dọc trục 0 (n, 3) bằng trung bình trượt, giữ nguyên độ dài, lặp mép."""
    if v.shape[0] < 3 or k < 2:
        return v
    k = min(k, v.shape[0])
    pad = k // 2
    padded = np.pad(v, ((pad, k - 1 - pad), (0, 0)), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / k
    return np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(3)], axis=1)


def _median_filter(v: np.ndarray, k: int = 9) -> np.ndarray:
    """Trung vị trượt dọc trục 0 cho mảng (n, 3)."""
    if v.shape[0] < 3:
        return v
    k = min(k, v.shape[0] - (1 - v.shape[0] % 2))  # cửa sổ lẻ, không dài hơn mảng
    pad = k // 2
    padded = np.pad(v, ((pad, pad), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k, axis=0)
    return np.median(windows, axis=-1)


# Mép của khung chữ khác nới thêm chừng này điểm ảnh khi tránh: viền, bóng của nét thò ra ngoài.
_AVOID_PAD = 2
# Cạnh chỉ còn chừng này phần không vướng chữ khác thì coi như không có.
_MIN_CLEAR = 0.1


def avoid_mask(shape: tuple[int, int], x: int, y: int, rects: Sequence[Rect]) -> np.ndarray:
    """Các điểm thuộc `rects` trong mảnh ảnh cỡ `shape` có góc trên trái ở (x, y)."""
    mask = np.zeros(shape, bool)
    for r in rects:
        right, bottom = r.right - x + _AVOID_PAD, r.bottom - y + _AVOID_PAD
        if right > 0 and bottom > 0:
            mask[max(0, r.y - y - _AVOID_PAD) : bottom, max(0, r.x - x - _AVOID_PAD) : right] = True
    return mask


def _edge(part: np.ndarray, taken: np.ndarray, axis: int) -> np.ndarray | None:
    """Màu dọc một cạnh: trung vị của dải viền, bỏ các điểm thuộc chữ khác (`taken`). Đoạn bị chữ
    khác lấp kín thì nối từ hai bên; gần như cả cạnh bị lấp thì None."""
    if part.size == 0:
        return None
    if not taken.any():
        return np.median(part, axis=axis)
    clear = ~taken.all(axis=axis)
    if clear.mean() < _MIN_CLEAR:
        return None
    lanes = np.moveaxis(part, axis, 0)[:, clear]
    free = ~np.moveaxis(taken, axis, 0)[:, clear]
    values = np.nanmedian(np.where(free[..., None], lanes, np.nan), axis=0)
    at, known = np.arange(len(clear)), np.flatnonzero(clear)
    return np.stack([np.interp(at, known, values[:, c]) for c in range(3)], axis=1).astype(
        np.float32
    )


def _between(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Cạnh chuyển đều từ màu `a` sang màu `b`."""
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
    return (1 - t) * a + t * b


def background_patch(
    frame: np.ndarray,
    rect: Rect,
    ring: int = 4,
    inflate: int = 3,
    avoid: Sequence[Rect] = (),
) -> np.ndarray | None:
    """Ảnh nền RGB (h, w, 3) uint8 cho vùng rect nới `inflate` px, đã xoá chữ.

    Mỗi cột/hàng lấy trung vị dải viền `ring` px ngay ngoài vùng (bên trên, dưới, trái, phải),
    rồi nội suy vào trong. Cạnh nào chạm mép ảnh thì mượn cạnh đối diện. None nếu vùng rỗng.

    avoid: khung các đoạn chữ khác. Dòng nằm sát bên thì dải viền rơi trúng chữ của nó, nét chữ kéo
    thành vệt sáng trên nền; các điểm đó không được dùng.
    """
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x - inflate), max(0, rect.y - inflate)
    x1, y1 = min(w, rect.right + inflate), min(h, rect.bottom + inflate)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    # Chỉ đụng tới vùng này và dải viền quanh nó.
    ax, ay = max(0, x0 - ring), max(0, y0 - ring)
    img = frame[ay : min(h, y1 + ring), ax : min(w, x1 + ring)]
    img = img[..., 2::-1] if frame.shape[2] >= 3 else img  # BGR(A) -> RGB
    img = img.astype(np.float32)
    x0, x1, y0, y1 = x0 - ax, x1 - ax, y0 - ay, y1 - ay
    taken = avoid_mask(img.shape[:2], ax, ay, avoid)

    def band(ys: slice, xs: slice, axis: int) -> np.ndarray | None:
        return _edge(img[ys, xs], taken[ys, xs], axis)

    top = band(slice(0, y0), slice(x0, x1), 0)
    bottom = band(slice(y1, None), slice(x0, x1), 0)
    left = band(slice(y0, y1), slice(0, x0), 1)
    right = band(slice(y0, y1), slice(x1, None), 1)
    if top is None and bottom is None and left is None and right is None:
        return None
    # Cạnh thiếu (vùng chạm mép ảnh, vướng chữ khác): mượn cạnh đối diện; thiếu cả hai thì chuyển
    # đều giữa hai cạnh còn lại.
    top = top if top is not None else bottom
    bottom = bottom if bottom is not None else top
    left = left if left is not None else right
    right = right if right is not None else left
    pw, ph = x1 - x0, y1 - y0
    if top is None:
        top = bottom = _between(np.median(left, axis=0), np.median(right, axis=0), pw)
    if left is None:
        left = right = _between(np.median(top, axis=0), np.median(bottom, axis=0), ph)
    # Lọc trung vị dọc từng cạnh trước khi làm mượt: nét chữ thò ra ngoài khung OCR (khung OCR
    # thường sát chữ) không kéo thành vệt tối trên nền.
    top, bottom, left, right = (_smooth(_median_filter(v)) for v in (top, bottom, left, right))
    u = np.linspace(0.0, 1.0, pw, dtype=np.float32)[None, :, None]
    v = np.linspace(0.0, 1.0, ph, dtype=np.float32)[:, None, None]
    t, b = top[None, :, :], bottom[None, :, :]
    lft, rgt = left[:, None, :], right[:, None, :]
    tl = (top[0] + left[0]) / 2
    tr = (top[-1] + right[0]) / 2
    bl = (bottom[0] + left[-1]) / 2
    br = (bottom[-1] + right[-1]) / 2
    patch = (
        (1 - v) * t
        + v * b
        + (1 - u) * lft
        + u * rgt
        - ((1 - u) * (1 - v) * tl + u * (1 - v) * tr + (1 - u) * v * bl + u * v * br)
    )
    return np.clip(patch, 0, 255).astype(np.uint8)


# Nét chữ so với cỡ chữ (em), giá trị chung của các phông không chân, có chân thường gặp.
_CAP, _X_HEIGHT, _DESCENT = 0.72, 0.53, 0.21
_CJK_INK = 0.88
_ASCENDERS = frozenset("bdfhklt")
_DESCENDERS = frozenset("gjpqy")


def _ink_share(text: str) -> float:
    """Nét chữ của `text` cao bằng mấy phần cỡ chữ: "menu" thấp hơn "Play" dù cùng cỡ."""
    top = bottom = 0.0
    for ch in unicodedata.normalize("NFD", text):
        if ord(ch) >= 0x2E80 and ch.isalnum() or 0x1100 <= ord(ch) <= 0x11FF:
            return _CJK_INK
        if not ch.isalnum():
            continue
        top = max(top, _CAP if ch.isupper() or ch.isdigit() or ch in _ASCENDERS else _X_HEIGHT)
        bottom = max(bottom, _DESCENT if ch in _DESCENDERS else 0.0)
    return top + bottom


class SourceInk(NamedTuple):
    """Chữ gốc của nhãn một dòng, đo trên khung hình (pixel vật lý)."""

    px: float  # cỡ chữ (em)
    left: int  # mép trái khung OCR cách nét chữ đầu tiên
    right: int  # nét chữ cuối cùng cách mép phải khung OCR
    stroke: float = 0.0  # bề dày nét chia cỡ chữ (render/weight.py dùng để biết chữ đậm)


def source_ink(frame: np.ndarray, rect: Rect, text: str) -> SourceInk | None:
    """Cỡ chữ gốc và chỗ nét chữ bắt đầu, kết thúc của nhãn một dòng.

    Khung OCR rộng hẹp tùy bộ đọc và tùy nét chữ ('Guild' với 'Multiplayer'), nên lấy chiều cao nét
    chữ thật rồi chia cho phần nét chữ chiếm. None khi chữ chìm vào nền hay không đo được.
    """
    share = _ink_share(text)
    h, w = frame.shape[:2]
    patch = frame[max(0, rect.y) : min(h, rect.bottom), max(0, rect.x) : min(w, rect.right), :3]
    if share <= 0 or patch.shape[0] < 6 or patch.shape[1] < 6:
        return None
    patch = patch.astype(np.float32)
    back = np.median(np.concatenate([patch[0], patch[-1]]), axis=0)
    far = np.abs(patch - back).sum(axis=2)
    peak = float(np.percentile(far, 98))
    if peak < 120:
        return None
    # Độ phủ của màu chữ ở từng điểm ảnh, 0-1. Viền và bóng đổ khác màu chữ nên không tính, nếu
    # không chữ có viền đo ra to hơn và đậm hơn thật.
    axis = np.median(patch[far >= 0.8 * peak], axis=0) - back
    length = float(axis @ axis)
    cover = np.clip((patch - back) @ axis / length, 0.0, 1.0)
    stray = np.linalg.norm(patch - back - cover[..., None] * axis, axis=2)
    cover[(stray > 0.35 * length**0.5) | (cover < 0.1)] = 0.0
    solid = cover >= 0.45
    rows = np.flatnonzero(solid.sum(axis=1) >= 2)
    cols = np.flatnonzero(solid.sum(axis=0) >= 2)
    if not len(rows) or not len(cols):
        return None
    height = int(rows[-1] - rows[0]) + 1
    if height < 0.35 * patch.shape[0]:
        return None  # nét chỉ chiếm một dải mỏng (vệt sáng, gạch chân): đo nhầm
    px = height / share
    edged = np.pad(cover, 1)
    border = np.hypot(np.diff(edged, axis=1)[1:, :], np.diff(edged, axis=0)[:, 1:]).sum()
    stroke = 2.0 * float(cover.sum()) / float(border) / px
    return SourceInk(px, int(cols[0]), patch.shape[1] - 1 - int(cols[-1]), stroke)


# Nền trơn của bong bóng thoại: màu trung vị trong khung, nếu ít nhất chừng này phần điểm ảnh gần
# màu đó (lòng bong bóng; nét chữ chỉ phủ 20-35% khung).
FLAT_SHARE = 0.55
FLAT_TOL = 30


def flat_fill(frame: np.ndarray, rect: Rect, inflate: int = 0) -> tuple[int, int, int] | None:
    """Màu (R, G, B) nền trơn của khung nếu khung có nền một màu (lòng bong bóng thoại), None nếu
    nền nhiều màu (chữ nằm trên tranh: để background_patch dựng lại nền).

    Khung vẽ bản dịch trong bong bóng rộng 72% bong bóng nên góc khung chạm viền đen và tranh bên
    ngoài; background_patch nội suy từ dải viền đó ra vệt nhiều màu (laptop 24/12, truyện Hàn)."""
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x - inflate), max(0, rect.y - inflate)
    x1, y1 = min(w, rect.right + inflate), min(h, rect.bottom + inflate)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    pixels = frame[y0:y1, x0:x1, :3].reshape(-1, 3).astype(np.int16)
    fill = np.median(pixels, axis=0)
    near = (np.abs(pixels - fill).max(axis=1) <= FLAT_TOL).mean()
    if near < FLAT_SHARE:
        return None
    b, g, r = (int(v) for v in fill)
    return r, g, b


# bubble_patch: nhìn rộng ra mỗi phía chừng này phần khung để thấy viền bong bóng. Khung vẽ là 72%
# bong bóng (core/comic.py BUBBLE_ROOM) nên bong bóng rộng hơn khung ~19% mỗi phía; lấy ít hơn để
# mép vùng nhìn cắt qua viền (viền chạm mép thì không bị coi là nét chữ).
BUBBLE_LOOK = 0.15
# Mảng không phải lòng bong bóng mà to chừng này phần vùng nhìn theo cả hai chiều: viền hay tranh,
# không phải nét chữ, không tô.
HOLE_MAX = 0.6


def _bubble_masks(
    frame: np.ndarray, rect: Rect, fill: tuple[int, int, int], inflate: int
) -> tuple[Rect, np.ndarray, np.ndarray] | None:
    """Khung `rect` nới `inflate` px (cắt theo khung hình), mặt nạ lòng bong bóng màu `fill`
    (R, G, B) và mặt nạ nét chữ trong khung đó.

    Nét chữ là những mảng mực (đậm hơn lòng bong bóng nền sáng, nhạt hơn lòng nền tối) không chạm
    mép vùng nhìn; viền và tranh ngoài thì chạm mép. Chỉ xét phía mực: laptop 25/12, truyện Hàn,
    bong bóng trong mờ nằm trên cửa sổ sáng, lòng bong bóng (202,235,186) có mảng sáng hơn
    (233,251,211) lệch 31 > FLAT_TOL. Gom mọi điểm khác màu lòng thì nét chữ dính vào mảng sáng,
    mảng sáng chạm mép, nên 3-17% điểm mực của lời thoại không được tô và lòi ra cạnh bản dịch."""
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x - inflate), max(0, rect.y - inflate)
    x1, y1 = min(w, rect.right + inflate), min(h, rect.bottom + inflate)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    gx, gy = round(rect.w * BUBBLE_LOOK) + inflate, round(rect.h * BUBBLE_LOOK) + inflate
    lx0, ly0 = max(0, rect.x - gx), max(0, rect.y - gy)
    lx1, ly1 = min(w, rect.right + gx), min(h, rect.bottom + gy)
    look = frame[ly0:ly1, lx0:lx1, :3].astype(np.int16)
    diff = look - np.array(fill[::-1], np.int16)
    inside = np.abs(diff).max(axis=2) <= FLAT_TOL
    light = sum(fill) >= 3 * 128
    ink = ((-diff if light else diff).max(axis=2) > FLAT_TOL).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    touching = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    lh, lw = ink.shape
    strokes = np.zeros(count, bool)
    for label in range(1, count):
        bw, bh = stats[label, cv2.CC_STAT_WIDTH], stats[label, cv2.CC_STAT_HEIGHT]
        strokes[label] = not (bw > HOLE_MAX * lw and bh > HOLE_MAX * lh)
    strokes[touching] = False
    cut = (slice(y0 - ly0, y1 - ly0), slice(x0 - lx0, x1 - lx0))
    return Rect(x0, y0, x1 - x0, y1 - y0), inside[cut], strokes[labels][cut]


def _bubble_paint(
    frame: np.ndarray, rect: Rect, fill: tuple[int, int, int], inflate: int
) -> tuple[Rect, np.ndarray] | None:
    """Khung `rect` nới `inflate` px (cắt theo khung hình) và mặt nạ các điểm trong đó thuộc lòng
    bong bóng màu `fill` (R, G, B) hoặc là nét chữ (_bubble_masks)."""
    found = _bubble_masks(frame, rect, fill, inflate)
    if found is None:
        return None
    box, inside, strokes = found
    return box, inside | strokes


def bubble_patch(
    frame: np.ndarray, rect: Rect, fill: tuple[int, int, int], inflate: int = 0
) -> np.ndarray | None:
    """Ảnh nền RGB (h, w, 3) cho khung `rect` nới `inflate` px (cùng cỡ background_patch) trong
    bong bóng thoại: lòng bong bóng tô màu trơn `fill` (R, G, B), nét chữ gốc bị xoá; viền bong
    bóng và tranh bên ngoài giữ nguyên ảnh gốc.

    Tô cả khung một màu thì góc khung lòi ra ngoài bong bóng tròn, bong bóng gai thành hình chữ
    nhật trắng (laptop 25/12, truyện Hàn). Nét chữ nằm gọn trong lòng bong bóng tô màu `fill`;
    nét chạm chỗ khác màu lòng (mảng sáng của bong bóng trong mờ) thì vá từ các điểm xung quanh
    (cv2.inpaint), không để lại bóng hình chữ màu `fill` trên mảng sáng."""
    found = _bubble_masks(frame, rect, fill, inflate)
    if found is None:
        return None
    box, inside, strokes = found
    patch = frame[box.y : box.bottom, box.x : box.right, 2::-1].copy()  # BGR(A) -> RGB
    patch[inside | strokes] = fill
    kernel = np.ones((3, 3), np.uint8)
    rim = cv2.dilate(strokes.astype(np.uint8), kernel).astype(bool) & ~strokes
    if (rim & ~inside).any():
        # Nét có điểm viền ngoài không thuộc lòng bong bóng: vá nét đó từ xung quanh. Bong bóng
        # một màu (thường gặp) không tới đây, kết quả y như tô màu trơn.
        count, labels = cv2.connectedComponents(strokes.astype(np.uint8), connectivity=8)
        grown = cv2.dilate(labels.astype(np.uint16), kernel)
        open_ = np.zeros(count, bool)
        open_[np.unique(grown[rim & ~inside])] = True
        open_[0] = False
        holes = cv2.dilate(open_[labels].astype(np.uint8), kernel).astype(bool) & ~inside
        patch = cv2.inpaint(patch, holes.astype(np.uint8), 3, cv2.INPAINT_TELEA)
    return patch


# bubble_room: chỗ đặt chữ trong lòng bong bóng nhỏ hơn khung vẽ quá mức này thì thôi, dùng khung.
ROOM_MIN = 0.35


def bubble_room(
    frame: np.ndarray, rect: Rect, fill: tuple[int, int, int], inflate: int = 0
) -> Rect | None:
    """Hình chữ nhật lớn nhất nằm trọn trong lòng bong bóng, đối xứng quanh tâm khung (toạ độ
    khung hình), để bản dịch không tràn ra ngoài bong bóng đè lên tranh. None khi tâm khung không
    nằm trong lòng bong bóng, hoặc chỗ tìm được quá nhỏ (dùng cả khung như cũ).

    Laptop 25/12, truyện Hàn: hết nền trắng hình chữ nhật thì dòng cuối của bản dịch dài nằm thẳng
    lên tranh ngoài bong bóng ('đến địa điểm / thi đấu à?' đè lên bàn tay)."""
    found = _bubble_paint(frame, rect, fill, inflate)
    if found is None:
        return None
    box, paint = found
    ph, pw = paint.shape
    cy, cx = ph // 2, pw // 2
    if not paint[cy, cx]:
        return None
    # Mỗi hàng: nửa bề ngang lớn nhất quanh cx còn nằm trọn trong lòng bong bóng.
    reach = np.zeros(ph, np.int64)
    for y in range(ph):
        row = paint[y]
        if not row[cx]:
            continue
        left = np.flatnonzero(~row[:cx])
        right = np.flatnonzero(~row[cx:])
        reach[y] = min(
            cx - (left[-1] + 1) if left.size else cx, right[0] if right.size else pw - cx
        )
    best, best_hh, best_hw = 0, 0, 0
    hw = int(reach[cy])
    for hh in range(min(cy, ph - 1 - cy) + 1):
        hw = min(hw, int(reach[cy - hh]), int(reach[cy + hh]))
        if hw <= 0:
            break
        area = (2 * hh + 1) * (2 * hw)
        if area > best:
            best, best_hh, best_hw = area, hh, hw
    if best >= ROOM_MIN * ph * pw:
        return Rect(box.x + cx - best_hw, box.y + cy - best_hh, 2 * best_hw, 2 * best_hh + 1)
    # Khung vẽ lệch khỏi bong bóng (dài quá đáy bong bóng: laptop 25/12, '당근아!' khung 4, ba phần
    # mười cuối khung chỉ còn 49-73% là lòng bong bóng): hình đối xứng quanh tâm khung quá nhỏ.
    # Lấy hình chữ nhật lớn nhất ở đâu cũng được, trong phần lòng bong bóng liền với tâm khung (phần
    # cùng màu ngoài viền, như giấy trắng quanh bong bóng, không tính).
    _, labels = cv2.connectedComponents(paint.astype(np.uint8), connectivity=4)
    x, y, w, h = _largest_rect(labels == labels[cy, cx])
    if w * h < ROOM_MIN * ph * pw:
        return None
    return Rect(box.x + x, box.y + y, w, h)


def _largest_rect(mask: np.ndarray) -> tuple[int, int, int, int]:
    """(x, y, w, h) hình chữ nhật lớn nhất toàn điểm True trong mặt nạ (chồng cột từng hàng)."""
    rows, cols = mask.shape
    heights = np.zeros(cols, np.int64)
    best = (0, 0, 0, 0)
    for y in range(rows):
        heights = np.where(mask[y], heights + 1, 0)
        stack: list[int] = []
        for x in range(cols + 1):
            h = int(heights[x]) if x < cols else 0
            while stack and int(heights[stack[-1]]) >= h:
                top = int(heights[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                if top * (x - left) > best[2] * best[3]:
                    best = (left, y - top + 1, x - left, top)
            stack.append(x)
    return best


def mean_rgb(patch: np.ndarray) -> tuple[int, int, int]:
    r, g, b = patch.reshape(-1, 3).mean(axis=0)
    return int(r), int(g), int(b)


def contrast_ratio(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    la, lb = relative_luminance(a), relative_luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def text_color(
    frame: np.ndarray,
    rect: Rect,
    bg: tuple[int, int, int],
    patch: np.ndarray | None = None,
    inflate: int = 0,
) -> tuple[int, int, int]:
    """Màu chữ thật của chữ gốc trong rect (khung hình BGR/BGRA), để bản dịch cùng màu chữ game.

    Thử Master Duel 24/12: chữ game vàng chanh, bản dịch trắng nên trông lạc. Lấy trung vị các
    điểm khác màu nền nhiều nhất (tâm nét, bỏ viền khử răng cưa). Không chắc chắn (chữ gần màu
    nền, vùng quá nhỏ, quá ít hoặc quá nhiều điểm khác nền) hoặc màu đo được không đủ tương
    phản với nền thì dùng đen/trắng như trước.

    patch: ảnh nền đã xoá chữ (nới `inflate` px). Có thì so từng điểm với nền ngay dưới nó: chữ nằm
    trên tranh mà so với một màu nền chung thì mảng tranh khác màu bị nhận nhầm là chữ.

    Độ đậm của chữ đo riêng ở render/weight.py: chỉ nhìn bề dày nét thì chữ thường và chữ đậm chồng
    lấn nhau, phải so với chính chữ đó dựng thường và đậm.
    """
    h, w = frame.shape[:2]
    x0, y0 = max(0, rect.x), max(0, rect.y)
    x1, y1 = min(w, rect.right), min(h, rect.bottom)
    ref = np.array([bg[2], bg[1], bg[0]], dtype=np.int16)
    if patch is not None and x1 - x0 >= 4 and y1 - y0 >= 6:
        dx, dy = x0 - max(0, rect.x - inflate), y0 - max(0, rect.y - inflate)
        clean = patch[dy : dy + y1 - y0, dx : dx + x1 - x0, ::-1]
        if clean.shape[:2] == (y1 - y0, x1 - x0):
            ref = clean.astype(np.int16)
            bg = mean_rgb(clean[..., ::-1])
    fallback = text_color_for(bg)
    if x1 - x0 < 4 or y1 - y0 < 6:
        return fallback
    seen = frame[y0:y1, x0:x1, :3].astype(np.int16)
    dist = np.abs(seen - ref).sum(axis=2)
    peak = float(np.percentile(dist, 98))
    if peak < 90:
        return fallback
    ink = dist > max(60.0, 0.5 * peak)
    if not 0.02 <= float(ink.mean()) <= 0.6:
        return fallback
    core = dist >= max(60.0, 0.8 * peak)
    if int(core.sum()) < 8:
        return fallback
    b, g, r = np.median(seen[core], axis=0)
    fg = (int(r), int(g), int(b))
    return fg if contrast_ratio(fg, bg) >= 2.0 else fallback


# Phần nền dưới chữ dịch có độ tương phản với màu chữ thấp hơn mức này thì chữ ở đó khó đọc.
_FAINT = 2.2
_FAINT_SHARE = 0.06
_UNEVEN = 1.5  # nền có chỗ tương phản gấp chừng này lần chỗ khác mới là nền loang lổ


def needs_outline(patch: np.ndarray, fg: tuple[int, int, int]) -> bool:
    """Chữ màu `fg` in thẳng lên nền `patch` (RGB) có chỗ chìm vào nền, cần viền.

    Nền một màu thì không: chữ xám trên nút xám là kiểu của game (nút đang khoá), giữ như vậy."""
    step = max(1, int((patch.shape[0] * patch.shape[1] / 2000) ** 0.5))
    c = patch[::step, ::step, :3].astype(np.float32) / 255.0
    linear = np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    under = linear @ np.array([0.2126, 0.7152, 0.0722], np.float32) + 0.05
    text = relative_luminance(fg) + 0.05
    contrast = np.maximum(under, text) / np.minimum(under, text)
    if float((contrast < _FAINT).mean()) < _FAINT_SHARE:
        return False
    low, high = np.percentile(contrast, (5, 95))
    return bool(high >= _UNEVEN * low)
