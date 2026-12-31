"""Tìm trong bản dịch chỗ ứng với một cụm từ của câu gốc (để tô đúng màu, render/word_colors.py).

Số và tên giữ nguyên thì tìm thẳng. Cụm được dịch thì nhờ model dịch nháp Anh-Việt đọc lại bản dịch
và xem nó nhìn vào từ gốc nào khi viết từng từ, như cách Firefox giữ thẻ định dạng khi dịch trang.
Đo 31/12 trên 200 câu game có sẵn bản dịch của người: 2% cụm chỉ nhầm chỗ, 2% không tìm ra.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np

Span = tuple[int, int]
Links = Callable[[Sequence[str], Sequence[str]], "np.ndarray | None"]

MIN_LINK = 0.4  # từ dịch thuộc cụm khi model nhìn vào cụm từ mức này
MIN_MEAN = 0.5  # cả đoạn tìm được phải chắc từ mức này, không thì để một màu
_LOOSE = frozenset(("của", "lên", "và", "thêm", "các", "bị", "được"))  # không tô khi nằm ở mép cụm
_WORD = re.compile(r"\S+")
_EDGE = re.compile(r"^[\W_]+|[^\w%]+$")


def _found(phrase: str, text: str) -> Span | None:
    """Chỗ duy nhất của `phrase` trong `text`, trọn từ, không phân biệt hoa thường."""
    core = _EDGE.sub("", phrase)
    if not core:
        return None
    hits = list(re.finditer(rf"(?<!\w){re.escape(core)}(?!\w)", text, re.IGNORECASE))
    return hits[0].span() if len(hits) == 1 else None


def _best_run(scores: np.ndarray) -> tuple[int, int] | None:
    """Đoạn từ liền nhau thuộc về cụm nhiều nhất."""
    best, total, first, where = 0.0, 0.0, 0, None
    for i, score in enumerate(scores):
        if total <= 0:
            total, first = 0.0, i
        total += float(score) - MIN_LINK
        if total > best:
            best, where = total, (first, i)
    if where is None or float(scores[where[0] : where[1] + 1].mean()) < MIN_MEAN:
        return None
    return where


def matching_spans(
    source: str, phrases: Sequence[Span], target: str, links: Links | None
) -> list[Span | None]:
    """Với mỗi cụm (đầu, cuối) của `source`: chỗ của nó trong `target`, None khi không chắc."""
    out = [_found(source[a:b], target) for a, b in phrases]
    if all(out) or links is None:
        return _apart(out)
    words, made = (list(_WORD.finditer(text)) for text in (source, target))
    if not made:
        return _apart(out)
    table = links([w[0] for w in words], [w[0] for w in made])
    if table is None:
        return _apart(out)
    for n, (a, b) in enumerate(phrases):
        if out[n] is not None:
            continue
        inside = [i for i, w in enumerate(words) if w.start() < b and w.end() > a]
        run = _best_run(table[:, inside].sum(axis=1))
        if run is None:
            continue
        first, last = run
        while first <= last and made[last][0].lower() in _LOOSE:
            last -= 1
        while first <= last and made[first][0].lower() in _LOOSE - {"các"}:
            first += 1
        if first > last:
            continue
        start, end = made[first].start(), made[last].end()
        if not source[a:b].rstrip().endswith((".", ",", ";", ":", "!", "?")):
            end = start + len(target[start:end].rstrip(".,;:!?…"))
        if start < end:
            out[n] = (start, end)
    return _apart(out)


def _apart(spans: list[Span | None]) -> list[Span | None]:
    """Hai cụm không cùng chiếm một chỗ: chồng nhau thì bỏ cụm sau."""
    taken: list[Span] = []
    out: list[Span | None] = []
    for span in spans:
        if span is not None and any(span[0] < e and span[1] > s for s, e in taken):
            span = None
        if span is not None:
            taken.append(span)
        out.append(span)
    return out
