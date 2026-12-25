"""Phụ đề hai thứ tiếng: cùng một câu viết hai lần, chữ Trung trên chữ Anh, chữ Trung trên chữ Nhật.

Gom chung thì câu đem dịch có hai nửa trùng ý, bộ dịch nháp dịch cả hai; tách rời thì màn hình có
hai bản dịch của một câu. Ở đây hai dòng thành một đoạn: chỉ nửa thuộc tiếng đang đọc được đem
dịch, bản dịch che cả hai.

Ý tưởng tách theo loại chữ: liuzhongze7/hardsub-extractor và mosaic-roll/bilingual-filter-for-
mpvacious (đều MIT); mã viết riêng. Hai dòng khác chữ chưa chắc là một câu (tên món đồ bằng chữ
Trung, tên ứng dụng bằng chữ Anh) nên còn phải canh thẳng nhau và dài tương xứng.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from dichtat.core.models import OcrLine, Rect

_KANA = re.compile(r"[\u3041-\u3096\u30a1-\u30fa]")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_HANGUL = re.compile(r"[\uac00-\ud7a3]")
_LATIN = re.compile(r"[A-Za-z\u00c0-\u024f\u1e00-\u1eff]")
_NUMBER = re.compile(r"\d+")

_NATIVE = {"zh": ("han",), "ja": ("kana", "han"), "ko": ("hangul",)}
_MIN_WORDS = 3  # nửa viết bằng chữ Latin
_MIN_CHARS = 4  # nửa viết bằng chữ Hán, kana, hangul
# Một câu tiếng Anh dài gấp chừng này lần câu Trung, Nhật, Hàn cùng nghĩa, đếm theo chữ cái và chữ.
_LATIN_RATIO = (1.0, 8.0)
_NATIVE_RATIO = (0.35, 3.0)  # hai câu cùng viết bằng chữ Á Đông
_ALIGN = 1.0  # lề trái hay tâm lệch nhau tối đa chừng này lần chiều cao dòng
_GAP = 1.2
_SIZE = 2.0  # dòng phụ nhỏ hơn hay lớn hơn tối đa chừng này lần


def script_of(text: str) -> str | None:
    """Loại chữ của một dòng: "kana", "han", "hangul", "latin"; None khi không có chữ cái nào."""
    kana, han, hangul = (len(p.findall(text)) for p in (_KANA, _HAN, _HANGUL))
    latin = len(_LATIN.findall(text))
    # Câu Trung, Nhật, Hàn hay xen từ tiếng Anh ("打开 Windows"), chiều ngược lại thì hiếm.
    if 3 * (kana + han + hangul) < 0.3 * latin or kana + han + hangul == 0:
        return "latin" if latin else None
    if hangul > kana + han:
        return "hangul"
    return "kana" if kana >= max(1, (kana + han) / 8) else "han"


def _foreign(text: str, lang: str) -> bool | None:
    """Dòng không viết bằng tiếng đang đọc; None khi không biết (chỉ có số, dấu câu)."""
    script = script_of(text)
    if script is None:
        return None
    if script == "han" and lang == "ja":
        # Dòng Nhật toàn chữ Hán vẫn có ("東京都立図書館前"). Chữ giản thể thì tiếng Nhật không có.
        han = _HAN.findall(text)
        return len(han) > _MIN_CHARS and any(not _in_japanese(ch) for ch in han)
    return script not in _NATIVE.get(lang.split("-")[0], ("latin",))


def _in_japanese(char: str) -> bool:
    try:
        char.encode("shift_jis")
    except UnicodeEncodeError:
        return False
    return True


def _size(text: str) -> tuple[int, bool]:
    """(số chữ, có phải chữ Latin không)."""
    if script_of(text) == "latin":
        return len(_LATIN.findall(text)), True
    return sum(len(p.findall(text)) for p in (_KANA, _HAN, _HANGUL)), False


def _same_length(own: str, other: str) -> bool:
    (a, a_latin), (b, b_latin) = _size(own), _size(other)
    for size, latin, text in ((a, a_latin, own), (b, b_latin, other)):
        if size < _MIN_CHARS or (latin and len(text.split()) < _MIN_WORDS):
            return False
    if a_latin == b_latin:
        return _NATIVE_RATIO[0] <= a / b <= _NATIVE_RATIO[1]
    latin, native = (a, b) if a_latin else (b, a)
    return _LATIN_RATIO[0] <= latin / native <= _LATIN_RATIO[1]


def _union(lines: Sequence[OcrLine]) -> Rect:
    rect = lines[0].rect
    for ln in lines[1:]:
        rect = rect.union(ln.rect)
    return rect


def own_half(lines: Sequence[OcrLine], lang: str) -> list[OcrLine] | None:
    """Các dòng đem dịch khi `lines` (trên xuống dưới) là một câu viết bằng hai thứ tiếng; None nếu
    không phải."""
    marks = [_foreign(ln.text, lang) for ln in lines]
    known = [m for m in marks if m is not None]
    if not (True in known and False in known):
        return None
    # Mỗi thứ tiếng một cụm liền nhau. Dòng chỉ có số, dấu câu theo dòng ngay trên.
    filled: list[bool] = []
    for mark in marks:
        filled.append(mark if mark is not None else filled[-1] if filled else known[0])
    if sum(a != b for a, b in zip(filled, filled[1:], strict=False)) != 1:
        return None
    own = [ln for ln, foreign in zip(lines, filled, strict=True) if not foreign]
    other = [ln for ln, foreign in zip(lines, filled, strict=True) if foreign]
    a, b = " ".join(ln.text for ln in own), " ".join(ln.text for ln in other)
    if not _same_length(a, b):
        return None
    na, nb = set(_NUMBER.findall(a)), set(_NUMBER.findall(b))
    if na and nb and not na & nb:
        return None  # "攻击力 24" với "Level 20 required"
    above, below = (own, other) if lines[0] is own[0] else (other, own)
    ha, hb = (min(ln.rect.h for ln in part) for part in (above, below))
    if max(ha, hb) > _SIZE * min(ha, hb):
        return None
    ra, rb, h = _union(above), _union(below), max(ha, hb)
    if rb.y - ra.bottom > _GAP * h:
        return None
    centre = abs((ra.x + ra.right) - (rb.x + rb.right)) / 2
    return own if min(abs(ra.x - rb.x), centre) <= _ALIGN * h else None
