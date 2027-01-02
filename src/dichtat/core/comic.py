"""Đọc lời thoại truyện tranh theo các vùng chữ do bộ dò bong bóng trả về.

Cách làm theo thread nghiên cứu truyện tranh (24/12/2026, doc_truyen_tranh.py, đo trên
Pepper&Carrot CC BY 4.0): OCR cả màn hình một lần, gom dòng theo từng vùng chữ (mỗi vùng là một lời
thoại, không dính sang bong bóng bên cạnh), chỉ đọc lại ở ảnh phóng 2 lần vùng nào đáng ngờ (dòng
tin cậy thấp, hoặc chữ lấp chưa tới 60% chiều cao vùng: chữ Hàn sít dòng hay bị OCR gộp hai dòng
làm một). Chữ dọc (Nhật, Trung phồn thể) ghép cột phải trước; chữ ngang ghép hàng trên xuống.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from dichtat.core.grouping import join_vertical
from dichtat.core.models import OcrLine, Rect, TextBlock

ZOOM = 2.0
DEEPER = 1.5  # đọc lại ở ZOOM mà vẫn hụt chỗ: phóng thêm chừng này lần nữa
HOLE = 0.7  # khoảng trống dọc trong khung cao từ chừng này lần một dòng chữ: có dòng bị đọc sót
MIN_CONFIDENCE = 0.9
MARGIN = 8  # dòng có tâm nằm trong vùng nới chừng này điểm ảnh thì thuộc vùng
CROP_PAD = 10
WEAK_CONFIDENCE = 0.8  # dòng trong khung `weak` phải đọc chắc chừng này mới giữ
# Đo 25/12/2026 trên Pepper&Carrot: tiếng Trung thêm 8 khối đều đọc đúng (190 thành 200 khối).
# Tiếng Hàn không thêm được gì; tiếng Nhật, Anh nhặt mẩu chữ vụn nhiều hơn chữ đúng: không dùng.
WEAK_LANGS = ("zh",)
NO_SPACE_LANGS = ("zh", "ja")

# Bộ đọc cả một lời thoại: (ảnh, vùng) -> (chữ đúng thứ tự, các dòng theo toạ độ ảnh), None khi
# không đọc được (engines/ocr/manga_ocr.py read_box cho truyện Nhật).
BoxReader = Callable[[np.ndarray, Rect], tuple[str, Sequence[OcrLine]] | None]


@dataclass(frozen=True, slots=True)
class ComicBox:
    """Một vùng chữ (một lời thoại) theo toạ độ ảnh."""

    rect: Rect
    score: float
    in_bubble: bool
    bubble: Rect | None = None  # khung bong bóng chứa lời thoại (nếu bộ dò thấy)
    weak: bool = False  # bộ dò không chắc: chỉ giữ dòng OCR đã đọc chắc nằm trong khung


# Phần trong bong bóng thoại dùng để vẽ bản dịch: hình chữ nhật lớn nhất nằm trong một hình elip
# rộng 1/căn 2 (~71%) mỗi chiều; lấy 72% quanh tâm bong bóng. Tiếng Việt dài hơn chữ Trung, Hàn
# nhiều (10 chữ Hán thành 30-40 ký tự): chỉ dùng khung chữ gốc thì phải co chữ rồi cắt "…" (thử
# laptop 24/12: 'Komon', '...nhưng').
BUBBLE_ROOM = 0.72


def drawing_room(box: ComicBox, lines: Sequence[OcrLine] = ()) -> Rect:
    """Khung để đặt bản dịch của một lời thoại: phần trong bong bóng (luôn ôm trọn chữ gốc để che
    hết), hoặc chính khung chữ khi không có bong bóng. Luôn ôm trọn các dòng OCR `lines` đã đọc
    vào lời thoại này: khung chữ của bộ dò có khi hẹp hơn dòng chữ thật (dòng được nhận khi tâm
    nằm trong khung nới MARGIN), phần chữ ngoài khung không được che sẽ lòi ra cạnh bản dịch."""
    parts = [box.rect, *(ln.rect for ln in lines)]
    bubble = box.bubble
    if bubble is not None:
        w, h = round(bubble.w * BUBBLE_ROOM), round(bubble.h * BUBBLE_ROOM)
        parts.append(Rect(bubble.x + (bubble.w - w) // 2, bubble.y + (bubble.h - h) // 2, w, h))
    x0, y0 = min(r.x for r in parts), min(r.y for r in parts)
    x1, y1 = max(r.right for r in parts), max(r.bottom for r in parts)
    return Rect(x0, y0, x1 - x0, y1 - y0)


# Chữ cuối dòng kết thúc bằng một gạch nối ("--" là câu bị ngắt lời, không tính).
_CUT_WORD = re.compile(r"(?<![^\W\d_])([^\W\d_]+)-$")
# Nửa đầu của từ ghép vốn viết có gạch nối: giữ gạch.
_HYPHENATED = frozenset(
    "all cross ex full good half high ill long low non old one self short so two well "
    "twenty thirty forty fifty sixty seventy eighty ninety".split()
)


def join_horizontal(lines: Sequence[OcrLine], sep: str = " ") -> str:
    """Ghép các dòng ngang của MỘT lời thoại: mẩu cùng hàng trái sang phải, hàng trên xuống."""
    rows: list[tuple[float, float, list[OcrLine]]] = []  # tâm, chiều cao, các mẩu
    items = sorted((ln for ln in lines if ln.text.strip()), key=lambda ln: ln.rect.center_y)
    for ln in items:
        cy, h = ln.rect.center_y, ln.rect.h
        if rows and abs(cy - rows[-1][0]) < 0.5 * min(h, rows[-1][1]):
            rows[-1][2].append(ln)
        else:
            rows.append((cy, h, [ln]))
    texts = [
        sep.join(ln.text.strip() for ln in sorted(r, key=lambda ln: ln.rect.x)) for *_, r in rows
    ]
    out = texts[0] if texts else ""
    for text in texts[1:]:
        if sep and (cut := _CUT_WORD.search(out)) and text[:1].isalpha():
            # Chữ truyện hay ngắt từ cuối dòng: "HAPPEN-/ING". Để nguyên thì dịch ra vô nghĩa.
            keep = len(cut[1]) == 1 or cut[1].lower() in _HYPHENATED  # "W-WHAT", "WELL-KNOWN"
            out = (out if keep else out[:-1]) + text
        else:
            out = f"{out}{sep}{text}"
    return out


def is_vertical(lines: Sequence[OcrLine]) -> bool:
    """Phần lớn chữ nằm trong các cột dọc (truyện Nhật, một số truyện Trung phồn thể)."""
    long = [ln for ln in lines if len(ln.text.strip()) >= 2]
    total = sum(len(ln.text) for ln in long)
    tall = sum(len(ln.text) for ln in long if ln.rect.h > 1.3 * ln.rect.w)
    return total > 0 and tall > 0.5 * total


def _strength(lines: Sequence[OcrLine]) -> float:
    return sum(ln.confidence * len(ln.text.strip()) for ln in lines)


def _has_hole(rect: Rect, lines: Sequence[OcrLine]) -> bool:
    """Trên, dưới hoặc giữa các dòng ngang còn chỗ trống đủ cho một dòng nữa. Chữ Hàn sít dòng hay
    bị bước tìm chữ bỏ hẳn vài dòng, những dòng còn lại vẫn đọc rất chắc."""
    heights = sorted(ln.rect.h for ln in lines)
    covered = rect.y
    gaps = []
    for ln in sorted(lines, key=lambda ln: ln.rect.y):
        gaps.append(ln.rect.y - covered)
        covered = max(covered, ln.rect.bottom)
    gaps.append(rect.bottom - covered)
    return max(gaps) > HOLE * heights[(len(heights) - 1) // 2]


def _doubtful(rect: Rect, lines: Sequence[OcrLine], min_confidence: float) -> bool:
    if not lines or min(ln.confidence for ln in lines) < min_confidence:
        return True
    if is_vertical(lines):
        return False
    return sum(ln.rect.h for ln in lines) < 0.6 * rect.h or _has_hole(rect, lines)


def _zoom(image: np.ndarray, factor: float) -> np.ndarray:
    try:
        import cv2

        return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    except ImportError:  # không có opencv: phóng bằng lặp điểm ảnh (kém nét hơn chút)
        k = max(1, round(factor))
        return np.repeat(np.repeat(image, k, axis=0), k, axis=1)


def _inside(line: OcrLine, rect: Rect, margin: int) -> bool:
    cx, cy = line.rect.x + line.rect.w / 2, line.rect.center_y
    return (
        rect.x - margin <= cx <= rect.right + margin
        and rect.y - margin <= cy <= rect.bottom + margin
    )


def _sure(line: OcrLine, rect: Rect) -> bool:
    """Dòng OCR đủ chắc để giữ dù bộ dò không chắc: tin cậy cao, nằm phần lớn trong khung, và có
    chữ Hán (bỏ số trang, tên trang web chữ Latin)."""
    both = line.rect.intersection(rect)
    if line.confidence < WEAK_CONFIDENCE or both is None or both.area <= 0.5 * line.rect.area:
        return False
    return any(ord(ch) > 0x2E80 and ch.isalpha() for ch in line.text)


def _reread(
    crop: np.ndarray,
    left: int,
    top: int,
    recognize: Callable[[np.ndarray], Sequence[OcrLine]],
    zoom: float,
) -> list[OcrLine]:
    """Đọc lại một vùng ở ảnh phóng to, trả các dòng theo toạ độ ảnh gốc."""
    if not crop.size:
        return []
    out = []
    for ln in recognize(_zoom(crop, zoom)):
        r = ln.rect
        rect = Rect(
            int(r.x / zoom) + left,
            int(r.y / zoom) + top,
            max(1, round(r.w / zoom)),
            max(1, round(r.h / zoom)),
        )
        out.append(OcrLine(ln.text, rect, ln.confidence, ln.lang))
    return out


def read_comic(
    image: np.ndarray,
    boxes: Sequence[ComicBox],
    recognize: Callable[[np.ndarray], Sequence[OcrLine]],
    lang: str | None,
    zoom: float = ZOOM,
    min_confidence: float = MIN_CONFIDENCE,
    read_box: BoxReader | None = None,
) -> list[TextBlock]:
    """Đọc các lời thoại trên `image` (toạ độ ảnh). `recognize(ảnh)` trả các dòng theo toạ độ
    của ảnh đưa vào. Chữ nằm ngoài mọi vùng (thanh trang web, menu) không có trong kết quả. Vùng
    `weak` không được đọc riêng, chỉ giữ dòng OCR đọc chắc nằm trong nó (chữ tượng thanh).

    `read_box(ảnh, vùng)`: bộ đọc thẳng cả một lời thoại (engines/ocr/manga_ocr.py cho truyện
    Nhật), trả chữ đã đúng thứ tự và các dòng theo toạ độ `image`, None khi không đọc được. Có bộ
    này thì không OCR cả màn hình nữa: `recognize` chỉ đọc lại những vùng nó trả None."""
    use_weak = (lang or "").split("-")[0].lower() in WEAK_LANGS
    weak = [b for b in boxes if b.weak and use_weak]
    boxes = [b for b in boxes if not b.weak]
    if not boxes:
        return []
    h, w = image.shape[:2]
    everything = [] if read_box is not None else list(recognize(image))
    taken: set[int] = set()
    sep = "" if (lang or "").split("-")[0].lower() in NO_SPACE_LANGS else " "
    out: list[TextBlock] = []
    # Vùng nhỏ trước: dòng nằm ở chỗ hai vùng chồng nhau thuộc về vùng sát nó hơn.
    for box in sorted(boxes, key=lambda b: b.rect.area):
        rect = box.rect
        whole = read_box(image, rect) if read_box is not None else None
        if whole is not None and whole[0].strip() and whole[1]:
            text, lines = whole
            out.append(TextBlock(tuple(lines), drawing_room(box, lines), text, lines[0].lang))
            continue
        mine = []
        for i, ln in enumerate(everything):
            if i not in taken and _inside(ln, rect, MARGIN):
                taken.add(i)
                mine.append(ln)
        if _doubtful(rect, mine, min_confidence):
            left, top = max(0, rect.x - CROP_PAD), max(0, rect.y - CROP_PAD)
            crop = image[top : min(h, rect.bottom + CROP_PAD), left : min(w, rect.right + CROP_PAD)]
            again = _reread(crop, left, top, recognize, zoom)
            if crop.size and (not again or _doubtful(rect, again, min_confidence)):
                deeper = _reread(crop, left, top, recognize, zoom * DEEPER)
                again = max(again, deeper, key=_strength)
            if again and _strength(again) >= 0.95 * _strength(mine):
                mine = again
        if not mine:
            continue
        text = join_vertical(mine) if is_vertical(mine) else join_horizontal(mine, sep)
        if text.strip():
            out.append(TextBlock(tuple(mine), drawing_room(box, mine), text, mine[0].lang))
    # Chữ tượng thanh ngoài bong bóng: lượt OCR cả màn hình ở trên đã đọc rồi, chỉ cần giữ lại.
    for box in weak:
        mine = []
        for i, ln in enumerate(everything):
            if i not in taken and _sure(ln, box.rect):
                taken.add(i)
                mine.append(ln)
        if mine:
            text = join_vertical(mine) if is_vertical(mine) else join_horizontal(mine, sep)
            out.append(TextBlock(tuple(mine), drawing_room(box, mine), text, mine[0].lang))
    out.sort(key=lambda b: (b.rect.y, b.rect.x))
    return out
