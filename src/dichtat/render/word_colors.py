"""Cụm từ có màu riêng trong chữ gốc: tên đồ, tên chiêu, con số game tô vàng, xanh giữa câu trắng.

Chia các hàng chữ trên hình thành từng từ theo khoảng trống, ghép một đối một với các từ OCR đọc
được, rồi so màu từng từ với màu của phần lớn câu. Không ghép được chắc thì coi như câu một màu.

Ý tưởng tô bản dịch theo màu cụm từ gốc lấy từ YumeMiru (github.com/Aashay-Git/yumemiru, MIT); cách
nhận màu và cách tìm cụm từ trong bản dịch (core/word_links.py) viết riêng cho app.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import cv2
import numpy as np

from dichtat.core.models import Rect

MIN_WORDS = 3  # câu ngắn hơn thì màu lẫn nhau là chuyện của nhãn, nút
MAX_SHARE = 0.6  # quá nửa câu khác màu thì không còn "màu chung" để so
MIN_CHROMA = 20.0  # hai màu khác nhau từ mức này trong Lab (chỉ tính sắc, không tính sáng tối)
SAME_CHROMA = 14.0  # hai từ cạnh nhau gần màu hơn mức này là một cụm
_LEVELS = (0.3, 0.45, 0.6, 0.75)
_MIN_INK = 8  # số điểm nét ít nhất để tin màu một từ
_WIDTH_FIT = 0.9  # bề rộng từ đo được phải đi theo độ dài chữ (hệ số tương quan)
_NARROW, _WIDE = frozenset("iljtfrI.,;:!'|()[]1"), frozenset("mwMW@%")

RGB = tuple[int, int, int]


class Tint(NamedTuple):
    """Cụm từ khác màu: vị trí trong chữ gốc và màu của nó."""

    start: int
    end: int
    color: RGB


def _spans(text: str) -> list[tuple[int, int]]:
    out, at = [], 0
    for word in text.split():
        start = text.index(word, at)
        at = start + len(word)
        out.append((start, at))
    return out


def _length(word: str) -> float:
    return sum(0.5 if c in _NARROW else 1.5 if c in _WIDE else 1.0 for c in word)


def _pieces(columns: np.ndarray) -> list[tuple[int, int]]:
    """Các đoạn cột có nét liền nhau."""
    edge = np.diff(np.concatenate([[0], columns.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1), strict=True))


def _split(rows: list[list[tuple[int, int]]], count: int) -> list[tuple[int, int, int]] | None:
    """Gộp các mẩu nét thành đúng `count` từ (hàng, trái, phải): cắt ở những khoảng trống rộng nhất.
    None khi khoảng trống giữa từ không rộng hơn hẳn khoảng trống giữa chữ cái."""
    if not all(rows):
        return None
    cuts = count - len(rows)
    gaps = sorted(
        ((b[0] - a[1], n, i) for n, row in enumerate(rows) for i, (a, b) in enumerate(_pairs(row))),
        reverse=True,
    )
    if cuts < 0 or len(gaps) < cuts:
        return None
    if 0 < cuts < len(gaps) and gaps[cuts - 1][0] < 1.15 * gaps[cuts][0] + 0.5:
        return None
    chosen = {(n, i) for _, n, i in gaps[:cuts]}
    words = []
    for n, row in enumerate(rows):
        left = row[0][0]
        for i, piece in enumerate(row):
            if (n, i) in chosen or i == len(row) - 1:
                words.append((n, left, piece[1]))
                left = row[i + 1][0] if i + 1 < len(row) else 0
    return words


def _fits(words: list[tuple[int, int, int]], rows: Sequence[Rect], lengths: np.ndarray) -> bool:
    """Từ dài trong chữ thì cũng rộng trên hình: không thì đã cắt nhầm chỗ."""
    widths = np.array([(right - left) / rows[n].h for n, left, right in words])
    if len(words) <= 3 or not widths.std() or not lengths.std():
        return True
    return float(np.corrcoef(widths, lengths)[0, 1]) >= _WIDTH_FIT


def _pairs(row: list[tuple[int, int]]) -> zip:
    return zip(row, row[1:], strict=False)


def _lab(color: np.ndarray) -> np.ndarray:
    pixel = np.float32(color).reshape(1, 1, 3) / 255.0
    return cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0]


def coloured_words(
    frame: np.ndarray, rows: Sequence[Rect], text: str, clean: np.ndarray, corner: tuple[int, int]
) -> tuple[RGB, tuple[Tint, ...]] | None:
    """Màu của phần lớn câu và các cụm từ khác màu đó; None khi cả câu một màu hoặc không chắc.

    rows: khung từng hàng trong `frame` (BGR). clean: nền đã xoá chữ (RGB), góc trên trái ở `corner`
    trong `frame`."""
    spans = _spans(text)
    if len(spans) < MIN_WORDS or not rows:
        return None
    inks = []
    for row in rows:
        x, y = row.x - corner[0], row.y - corner[1]
        if row.x < 0 or row.y < 0 or x < 0 or y < 0 or row.w < 8 or row.h < 8:
            return None
        under = clean[y : y + row.h, x : x + row.w, ::-1].astype(np.int16)
        seen = frame[row.y : row.bottom, row.x : row.right, :3].astype(np.int16)
        if under.shape != seen.shape:
            return None
        inks.append((seen, under))
    # Chữ sáng hơn nền hay tối hơn nền: chỉ tính các điểm cùng chiều, bỏ viền và bóng của chữ.
    change = np.concatenate([(seen - under).reshape(-1, 3) for seen, under in inks]).sum(axis=1)
    strong = np.abs(change) > 0.6 * np.abs(change).max()
    light = float(np.median(change[strong])) > 0
    fills = []
    for seen, under in inks:
        lift = (seen - under).max(axis=2) if light else (under - seen).max(axis=2)
        fills.append(np.where(lift > 0, lift, 0))
    peak = float(np.percentile(np.concatenate([f.ravel() for f in fills]), 98))
    lengths = np.array([_length(text[a:b]) for a, b in spans])
    # Nền loang lổ để lại vệt nối các từ: nâng ngưỡng dần tới khi tách đúng số từ.
    for share in _LEVELS:
        level = max(30.0, share * peak)
        words = _split([_pieces((fill > level).any(axis=0)) for fill in fills], len(spans))
        if words is not None and _fits(words, rows, lengths):
            break
    else:
        return None
    colors = []
    for n, left, right in words:
        fill = fills[n][:, left:right]
        core = fill >= max(level, 0.75 * float(np.percentile(fill, 98)))
        if int(core.sum()) < _MIN_INK:
            return None
        colors.append(np.median(inks[n][0][:, left:right][core], axis=0))
    labs = np.array([_lab(c) for c in colors])
    apart = np.linalg.norm(labs[:, None, 1:] - labs[None, :, 1:], axis=2)
    # Màu chung: từ có nhiều chữ cùng màu với nó nhất.
    main = int(((apart < SAME_CHROMA) * lengths).sum(axis=1).argmax())
    other = apart[main] >= MIN_CHROMA
    if not other.any() or float(lengths[other].sum()) > MAX_SHARE * float(lengths.sum()):
        return None

    def rgb(group: np.ndarray | list[int]) -> RGB:
        b, g, r = np.median(np.array(colors)[group], axis=0)
        return int(r), int(g), int(b)

    out: list[Tint] = []
    i = 0
    while i < len(spans):
        if not other[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(spans) and other[j + 1] and apart[i, j + 1] < SAME_CHROMA:
            j += 1
        phrase = text[spans[i][0] : spans[j][1]].rstrip(".,;:!?")  # dấu câu theo màu câu
        if phrase:
            start = spans[i][0]
            out.append(Tint(start, start + len(phrase), rgb(list(range(i, j + 1)))))
        i = j + 1
    return (rgb(~other), tuple(out)) if out else None
