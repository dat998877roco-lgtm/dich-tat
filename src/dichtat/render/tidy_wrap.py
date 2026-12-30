"""Xuống dòng gọn cho bản dịch tiếng Việt: không cắt đôi từ ghép, chữ căn giữa thì các dòng dài đều.

Tiếng Việt đặt dấu cách giữa mọi âm tiết nên Qt hay cắt "thành | phố", "khủng | khiếp". Ở đây các
dấu cách trong từ ghép đổi thành dấu cách không ngắt, miễn là vẫn đúng cỡ chữ và số dòng cũ. Ý tưởng
giữ từ ghép tiếng Việt trên một dòng là của koharu (MIT hoặc Apache-2.0); mã và danh sách từ làm
riêng (tu_ghep.NGUON.txt).
"""

from __future__ import annotations

import gzip
import re
from functools import cache, lru_cache
from pathlib import Path

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QFont, QFontMetricsF, QTextLayout, QTextOption

NBSP = "\u00a0"
MAX_SYLLABLES = 4
MAX_NAME = 3  # tên riêng: các chữ viết hoa đầu đứng liền nhau
_WORD = re.compile(r"[^\W\d_]+")
_WRAP = int(Qt.TextFlag.TextWordWrap)


@cache
def compounds() -> frozenset[str]:
    path = Path(__file__).with_name("tu_ghep.txt.gz")
    return frozenset(gzip.decompress(path.read_bytes()).decode("utf-8").split("\n"))


def plain(text: str) -> str:
    return text.replace(NBSP, " ")


@lru_cache(maxsize=512)
def compound_spans(text: str) -> tuple[tuple[int, int], ...]:
    """(đầu, cuối) của các từ ghép và tên riêng trong câu, tìm từ trái sang, từ dài trước."""
    words = [(m.start(), m.end(), m.group()) for m in _WORD.finditer(text)]
    known = compounds()
    out = []
    i = 0
    while i < len(words):
        size = 1
        for n in range(MAX_SYLLABLES, 1, -1):
            part = words[i : i + n]
            if len(part) < n:
                continue
            name = n <= MAX_NAME and all(w.istitle() for *_, w in part)
            if name or " ".join(w for *_, w in part).lower() in known:
                gaps = (text[a[1] : b[0]] for a, b in zip(part, part[1:], strict=False))
                if all(gap in (" ", NBSP) for gap in gaps):
                    out.append((part[0][0], part[-1][1]))
                    size = n
                    break
        i += size
    return tuple(out)


def _bind(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        for i in range(start, end):
            if chars[i] == " ":
                chars[i] = NBSP
    return "".join(chars)


def _size(font: QFont, text: str, width: float) -> QRectF:
    return QFontMetricsF(font).boundingRect(QRectF(0, 0, width, 1e6), _WRAP, text)


def line_starts(font: QFont, text: str, width: float) -> list[int]:
    """Vị trí ký tự đầu của từng dòng khi Qt tự xuống dòng."""
    out = []
    base = 0
    for part in text.split("\n"):
        layout = QTextLayout(part, font)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapMode.WordWrap)
        layout.setTextOption(option)
        layout.beginLayout()
        while (line := layout.createLine()).isValid():
            line.setLineWidth(width)
            out.append(base + line.textStart())
        layout.endLayout()
        base += len(part) + 1
    return out


def keep_compounds(font: QFont, text: str, width: float) -> str:
    """`text` với các từ ghép không bị xuống dòng cắt đôi. Chỗ nào giữ từ làm chữ thêm dòng hay
    tràn ngang thì để nguyên chỗ đó."""
    spans = list(compound_spans(text))
    if not spans:
        return text
    before = _size(font, text, width)

    def fits(trial: str) -> bool:
        size = _size(font, trial, width)
        return size.height() <= before.height() + 0.5 and size.width() <= width + 0.5

    whole = _bind(text, spans)
    if whole == text or fits(whole):
        return whole
    out, refused = text, set()
    while True:
        starts = line_starts(font, out, width)
        cut = [s for s in spans if s not in refused and any(s[0] < at < s[1] for at in starts)]
        if not cut:
            return out
        trial = _bind(out, cut[:1])
        if trial != out and fits(trial):
            out = trial
        else:
            refused.add(cut[0])


def even_width(font: QFont, text: str, width: float) -> float:
    """Bề ngang hẹp nhất mà chữ vẫn đủ số dòng như ở `width`: các dòng dài gần bằng nhau."""
    whole = _size(font, text, width)
    if whole.height() < 1.5 * QFontMetricsF(font).height() or whole.width() > width + 0.5:
        return width
    low, high = whole.width() / 2, width
    while high - low > 2:
        mid = (low + high) / 2
        size = _size(font, text, mid)
        if size.height() <= whole.height() + 0.5 and size.width() <= mid + 0.5:
            high = mid
        else:
            low = mid
    return high
