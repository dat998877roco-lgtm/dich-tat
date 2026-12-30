"""Furigana: hàng kana nhỏ ghi cách đọc, nằm sát ngay trên chữ Hán của một dòng Nhật ngang.

Bộ dò chữ thấy nó như một dòng riêng, nên mỗi cụm kana ("せんせんふこく" trên "宣戦布告") thành
một ô dịch đè lên câu thật, có khi chen giữa hai dòng và xé câu làm đôi. Nó không nói gì thêm
ngoài dòng bên dưới: bỏ khỏi chữ đem dịch, chỉ giữ khung để bản dịch che kín.

Cách nhận theo HorizontalRubyLines của Hon-Lu/OverTranslate (MIT): chỉ hiragana, thấp hơn hẳn
dòng dưới, khung chạm vào dòng dưới, nằm gọn trong bề ngang của nó. Thêm một điều kiện đo được ở
đây: ngay dưới nó phải là chữ Hán. Tên người nói viết nhỏ trên câu thoại thường không như thế.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import replace

from dichtat.core.models import OcrLine, Rect, TextBlock

_READING = re.compile(r"[ぁ-ゖー・゛゜ゝゞ\s]+")
_KANA = re.compile(r"[ぁ-ゖー]")
_KANJI = re.compile(r"[一-鿿々〆ヶ]")
_SMALLER = 0.75  # cao tối đa so với dòng nó ghi cách đọc
# Chữ nhỏ dễ đọc lẫn vài ký tự lạ ("ち0", "フよ", "のうりょく。"): nhận khi còn nhỏ hơn nữa.
_SMALLER_NOISY = 0.66
_SMALLER_BESIDE = 0.9  # trên dòng đã có furigana khác
_APART = 0.08  # chữ nhỏ hẳn thì khung được hở dòng dưới chừng này chiều cao của dòng đó
_REACH = 0.45  # khung lấn xuống dòng dưới tối đa bấy nhiêu chiều cao của dòng đó
_INSIDE = 0.85  # phần bề ngang phải nằm trong dòng dưới
# Phần chữ Hán ngay dưới chữ nhỏ: furigana thật 98% trên 0.42 (giữa 0.75), tên người nói giữa là 0.
_OVER_KANJI = 0.45


def _largest(text: str) -> float:
    """Dòng chữ này cao tối đa bao nhiêu so với dòng dưới thì còn là furigana; 0: không phải."""
    if _READING.fullmatch(text):
        return _SMALLER
    chars = [ch for ch in text if not ch.isspace()]
    if _KANJI.search(text) or 2 * len(_KANA.findall(text)) < len(chars):
        return 0.0
    return _SMALLER_NOISY


def _reads(small: Rect, main: Rect, largest: float) -> bool:
    if small.h > largest * main.h or small.w <= 0:
        return False
    lowest = -_APART * main.h if small.h <= _SMALLER_NOISY * main.h else 0
    if not lowest <= small.bottom - main.y <= _REACH * main.h or small.y >= main.y:
        return False
    return min(small.right, main.right) - max(small.x, main.x) >= _INSIDE * small.w


def _kanji_under(small: Rect, main: OcrLine) -> float:
    """Phần chữ của `main` nằm ngay dưới `small` là chữ Hán, 0 đến 1 (chia đều theo bề rộng chữ)."""
    widths = [1.0 if unicodedata.east_asian_width(ch) in "WF" else 0.5 for ch in main.text]
    unit = main.rect.w / max(sum(widths), 1.0)
    x, under, kanji = float(main.rect.x), 0.0, 0.0
    for ch, width in zip(main.text, widths, strict=True):
        part = max(0.0, min(small.right, x + width * unit) - max(small.x, x))
        under += part
        kanji += part if _KANJI.match(ch) else 0.0
        x += width * unit
    return kanji / under if under else 0.0


def split_furigana(lines: Sequence[OcrLine]) -> tuple[list[OcrLine], list[tuple[Rect, Rect]]]:
    """Trả về (các dòng còn lại, danh sách (khung furigana, khung dòng của nó))."""
    mains = [ln for ln in lines if _KANJI.search(ln.text)]
    if not mains:
        return list(lines), []

    def owner(line: OcrLine, largest: float, among: Sequence[OcrLine]) -> Rect | None:
        under = [
            m.rect
            for m in among
            if _reads(line.rect, m.rect, largest) and _kanji_under(line.rect, m) >= _OVER_KANJI
        ]
        return min(under, key=lambda m: m.y, default=None)

    found: dict[int, Rect] = {}
    small = [ln for ln in lines if ln.lang in (None, "ja") and _largest(ln.text)]
    for line in small:
        if (main := owner(line, _largest(line.text), mains)) is not None:
            found[id(line)] = main
    # Dòng đã có furigana thì chữ nhỏ còn lại trên nó cũng vậy, dù khung dò hơi cao.
    known = [m for m in mains if m.rect in found.values()]
    for line in small if known else ():
        if id(line) not in found and (main := owner(line, _SMALLER_BESIDE, known)) is not None:
            found[id(line)] = main
    kept = [ln for ln in lines if id(ln) not in found]
    return kept, [(ln.rect, found[id(ln)]) for ln in lines if id(ln) in found]


def reading_between(above: Rect, below: Rect, readings: Sequence[tuple[Rect, Rect]]) -> Rect | None:
    """Khung furigana của dòng `below` nằm giữa nó và dòng `above`; không có thì None."""
    found = [r for r, main in readings if below.intersection(main) == main and r.y > above.y]
    return min(found, key=lambda r: r.y, default=None)


def cover_furigana(
    blocks: Sequence[TextBlock], readings: Sequence[tuple[Rect, Rect]]
) -> list[TextBlock]:
    """Nới khung khối ra trùm furigana của nó. Khung từng dòng giữ nguyên: cỡ chữ, khoảng cách
    dòng đo trên đó."""
    out = list(blocks)
    for small, main in readings:
        for i, block in enumerate(out):
            if block.tilt is None and block.rect.intersection(main) == main:
                out[i] = replace(block, rect=block.rect.union(small))
                break
    return out
