"""Gom các dòng OCR thành khối chữ có thứ tự đọc (hạng mục CP-03).

Hai dòng thuộc cùng khối khi:
- khoảng cách dọc giữa chúng nhỏ hơn `max_gap_ratio` lần chiều cao dòng, và
- chúng chồng nhau theo chiều ngang hoặc thẳng lề trái.

Thuật toán: sắp các dòng theo (y, x), rồi nối dòng vào khối gần nhất phía trên
nếu thỏa điều kiện. Độ phức tạp O(n * k) với k là số khối đang mở, đủ nhanh cho
vài trăm dòng mỗi khung hình.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from dichtat.core.models import OcrLine, Rect, TextBlock

# Ngôn ngữ viết liền không có dấu cách giữa các dòng.
_NO_SPACE_LANGS = ("zh", "ja")


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF  # Hiragana, Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility
        or 0xFF00 <= code <= 0xFFEF  # Halfwidth/Fullwidth
    )


def join_lines(lines: Sequence[str], lang: str | None = None) -> str:
    """Nối các dòng thành một đoạn. Tiếng Trung/Nhật nối liền, còn lại nối bằng dấu cách."""
    parts = [line.strip() for line in lines if line and line.strip()]
    if not parts:
        return ""
    no_space = lang is not None and lang.split("-")[0].lower() in _NO_SPACE_LANGS
    out = parts[0]
    for part in parts[1:]:
        if no_space or (_is_cjk_char(out[-1]) and _is_cjk_char(part[0])):
            out += part
        elif out.endswith("-") and not out.endswith(" -"):
            # Dòng kết thúc bằng gạch nối: nối liền và GIỮ gạch nối. Trình duyệt và game
            # hầu như không tự ngắt từ, nên gạch cuối dòng thường là từ ghép thật
            # ("real-" + "time" -> "real-time"); ngắt âm tiết hiếm gặp thì model vẫn hiểu.
            out = out + part
        else:
            out += " " + part
    return out


@dataclass(slots=True)
class _OpenBlock:
    lines: list[OcrLine]
    rect: Rect

    @property
    def last(self) -> OcrLine:
        return self.lines[-1]


def _belongs(block: _OpenBlock, line: OcrLine, max_gap_ratio: float, left_tol_ratio: float) -> bool:
    prev = block.last.rect
    cur = line.rect
    ref_h = max(1, min(prev.h, cur.h))
    gap = cur.y - prev.bottom
    if gap > max_gap_ratio * ref_h or gap < -ref_h:
        return False
    # Chiều cao chữ chênh quá 2 lần thường là tiêu đề với nội dung: tách khối.
    if max(prev.h, cur.h) > 2.0 * ref_h:
        return False
    overlap = min(prev.right, cur.right) - max(prev.x, cur.x)
    if overlap > 0:
        return True
    return abs(cur.x - block.rect.x) <= left_tol_ratio * ref_h


def group_lines(
    lines: Iterable[OcrLine],
    max_gap_ratio: float = 0.8,
    left_tol_ratio: float = 1.0,
    lang: str | None = None,
) -> list[TextBlock]:
    """Gom dòng thành khối, trả về theo thứ tự đọc (trên xuống, trái sang phải)."""
    sorted_lines = sorted(
        (ln for ln in lines if ln.text.strip()),
        key=lambda ln: (ln.rect.y, ln.rect.x),
    )
    blocks: list[_OpenBlock] = []
    for line in sorted_lines:
        target: _OpenBlock | None = None
        best_gap: int | None = None
        for block in blocks:
            if _belongs(block, line, max_gap_ratio, left_tol_ratio):
                gap = line.rect.y - block.last.rect.bottom
                if best_gap is None or gap < best_gap:
                    target, best_gap = block, gap
        if target is None:
            blocks.append(_OpenBlock(lines=[line], rect=line.rect))
        else:
            target.lines.append(line)
            target.rect = target.rect.union(line.rect)

    blocks.sort(key=lambda b: (b.rect.y, b.rect.x))
    result: list[TextBlock] = []
    for block in blocks:
        block_lang = lang or next((ln.lang for ln in block.lines if ln.lang), None)
        text = join_lines([ln.text for ln in block.lines], block_lang)
        result.append(
            TextBlock(lines=tuple(block.lines), rect=block.rect, text=text, lang=block_lang)
        )
    return result
