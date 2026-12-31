"""Đưa dòng tiếng Anh VIẾT HOA HẾT, Viết Hoa Từng Chữ về cách viết thường trước khi dịch.

Game hay viết nút, tên nhiệm vụ, có khi cả lời thoại kiểu này. Model dịch nháp học từ câu viết
thường, nên gặp "Select an Armor" thì tưởng Armor là tên riêng và chép nguyên ("Chọn một Armor"),
gặp "MAX SQUAD SIZE" thì đoán sai từ. Dòng gốc viết hoa hết thì bản dịch cũng viết hoa hết.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path

_NAMES_FILE = Path(__file__).with_name("ten_rieng_en.txt")  # nguồn: ten_rieng_en.NGUON.txt
_WORD = re.compile(r"[A-Za-z][A-Za-z'’]*")
_TITLE_WORD = re.compile(r"[A-Z][a-z'’]+")
# Từ nhỏ mà tiêu đề tiếng Anh vẫn để chữ thường.
_SMALL = frozenset(
    "a an the of and or to in on at by for from with as vs per into over under via nor but is"
    " your my".split()
)
# Chữ viết tắt giữ nguyên khi đổi dòng viết hoa hết. Không có US, IT, vì trùng "us", "it".
_ACRONYMS = frozenset(
    "HP MP SP AP XP EXP NPC NPCS AI UI PVP PVE DLC FPS RPG MMO HUD CPU GPU VR PC TV USB ID USA UK"
    " DPS AOE AFK GG MVP CEO FBI CIA NASA DNA UFO SOS ATM II III IV VI VII VIII IX XI XII".split()
)
_DOTTED = re.compile(r"[A-Z]\.(?:[A-Z]\.|(?<=\.[A-Z]\.))")  # "M.E.", "U.S."
_STARTS = re.compile(r"(^[^A-Za-z]*|(?<!\.[A-Z])[.!?…]+[\"')]*\s+[\"'(]*)([a-z])")
_AFTER_STOP = re.compile(r"[.!?…:][\"')]*\s+[\"'(]*$")

Pieces = Callable[[str], int]  # số mảnh mà bộ tách từ của model cắt một từ thành


@lru_cache(maxsize=1)
def _names() -> frozenset[str]:
    return frozenset(_NAMES_FILE.read_text(encoding="utf-8").split())


def is_shouted(text: str) -> bool:
    """Viết hoa hết, từ hai từ trở lên hoặc một từ dài (không phải chữ viết tắt)."""
    words = _WORD.findall(text)
    letters = [c for w in words for c in w if c.isalpha()]
    if not letters or any(c.islower() for c in text if c.isalpha()):
        return False
    long = [w for w in words if len(w) >= 3 and w not in _ACRONYMS]
    return bool(long) and (len(words) >= 2 or len(letters) >= 5)


def is_title(text: str) -> bool:
    """Viết Hoa Từng Chữ: mọi từ đều mở đầu bằng chữ hoa, trừ các từ nhỏ như of, the."""
    if _ROMAN_ONE.search(text):
        return False
    words = _WORD.findall(text)
    main = [w for w in words if w.lower() not in _SMALL]
    return (
        len(words) >= 2
        and any(_TITLE_WORD.fullmatch(w) for w in main)
        and all(w[0].isupper() for w in main)
    )


# "Category/Block Select": dính gạch chéo thì model chép nguyên cả cụm.
_SLASH = re.compile(r"(?<=[A-Za-z]{4})/(?=[A-Za-z]{4})")
_ROMAN_ONE = re.compile(r"\bI$")  # "Aerial Targeting I": đổi về chữ thường thì I thành "tôi"


def _is_name(word: str) -> bool:
    return re.split(r"['’]", word.lower())[0] in _names()


def _calm_shout(text: str) -> str:
    def lower(m: re.Match[str]) -> str:
        word = m[0]
        if word in _ACRONYMS or (len(word) == 1 and _DOTTED.match(text, m.start())):
            return word
        if word == "I" or word[:2] in ("I'", "I’") or _is_name(word):
            return word[0] + word[1:].lower()
        return word.lower()

    return _STARTS.sub(lambda m: m[1] + m[2].upper(), _WORD.sub(lower, text))


def _calm_title(text: str, pieces: Pieces) -> str:
    seen = False

    def lower(m: re.Match[str]) -> str:
        nonlocal seen
        word = m[0]
        first = not seen or _AFTER_STOP.search(m.string[: m.start()])
        seen = True
        if first or word[:2] in ("I'", "I’") or _is_name(word):
            return word
        if word == "A":
            return "a"
        if not _TITLE_WORD.fullmatch(word):  # "ID", "PvP", phím "Y"
            return word
        # Từ model không quen ở dạng viết thường thường là tên riêng ("Roe", "Yendor").
        small = word.lower()
        return small if pieces(small) <= pieces(word) else word

    return _WORD.sub(lower, _SLASH.sub(" / ", text))


def _is_person(text: str, pieces: Pieces) -> bool:
    """Tên người trong ô tên nhân vật: "Elena Frost", "Erik the Red". Họ hay trùng từ thường."""
    words = _WORD.findall(text)
    first = words[0]
    return len(words) <= 3 and (
        _is_name(first)
        or (_TITLE_WORD.fullmatch(first) and pieces(first) < pieces(first[0].lower() + first[1:]))
    )


def calm_shout(text: str, names: Iterable[str] = ()) -> str:
    """Chỉ đổi dòng VIẾT HOA HẾT, không cần bộ tách từ của model dịch nháp."""
    return calm(text, lambda _word: 1, names) if is_shouted(text) else text


def shout_back(source: str, out: str) -> str:
    """Dòng gốc viết hoa hết thì bản dịch viết hoa hết, như các nhãn trong bảng từ giao diện."""
    return out.upper() if is_shouted(source) else out


def calm(text: str, pieces: Pieces, names: Iterable[str] = ()) -> str:
    """`text` viết như câu thường. Tên trong `names` giữ đúng cách viết của bảng."""
    if is_shouted(text):
        out = _calm_shout(text)
        titled = _WORD.sub(lambda m: m[0][0] + m[0][1:].lower(), text)
        if _is_person(titled, pieces):
            out = titled
    elif is_title(text) and not _is_person(text, pieces):
        out = _calm_title(text, pieces)
    else:
        return text
    low = out.lower()
    for name in sorted(names, key=len, reverse=True):
        if name.lower() in low:
            out = re.sub(
                rf"(?<![0-9A-Za-z]){re.escape(name)}(?![0-9A-Za-z])",
                lambda _m, name=name: name,
                out,
                flags=re.IGNORECASE,
            )
    return out
