"""Cắt đoạn lặp vô tận.

Model dịch nhỏ (gemma) và Whisper đôi khi rơi vào vòng lặp: một cụm từ lặp lại hàng chục lần
liền ("Tôi không biết, tôi không biết, tôi không biết, ..."). Ý tưởng chặn lặp lấy từ
TA-LiveSub (MIT, `translator.py` `trim_repetition`); mã ở đây viết lại từ đầu.

So theo từ (bỏ hoa thường, bỏ dấu câu dính vào từ). Chữ không có dấu cách (Nhật, Trung) thì so
theo ký tự.
"""

from __future__ import annotations

import re
import unicodedata

MAX_UNIT_WORDS = 8  # cụm lặp dài nhất xét được, tính theo từ
MAX_UNIT_CHARS = 24  # như trên, cho chữ không có dấu cách
_END_PUNCT = ".!?…。！？"
_SOFT_PUNCT = ",;:、，；："


def _key(token: str) -> str:
    t = unicodedata.normalize("NFKC", token).casefold()
    return "".join(ch for ch in t if ch.isalnum())


def _spaced(text: str) -> bool:
    """Chữ có tách từ bằng dấu cách không (tiếng Việt, Anh: có; Nhật, Trung: không)."""
    letters = sum(ch.isalnum() for ch in text)
    return letters == 0 or text.count(" ") * 12 >= letters


def _units(text: str) -> tuple[list[str], list[str], int]:
    """(mảnh chữ, khóa so sánh, cụm dài nhất). Mảnh theo từ giữ luôn khoảng trắng sau nó, nên
    nối các mảnh lại là ra đúng chữ cũ (cả xuống dòng)."""
    if _spaced(text):
        tokens = re.findall(r"\s*\S+\s*", text) if text.strip() else []
        return tokens, [_key(t) for t in tokens], MAX_UNIT_WORDS
    chars = list(text)
    return chars, [_key(c) for c in chars], MAX_UNIT_CHARS


def _run_at(keys: list[str], i: int, size: int) -> int:
    """Số lần cụm keys[i:i+size] lặp liền nhau tính từ i."""
    unit = keys[i : i + size]
    if len(unit) < size or not any(unit):
        return 0
    runs = 1
    j = i + size
    while keys[j : j + size] == unit:
        runs += 1
        j += size
    return runs


def _best_run(keys: list[str], i: int, max_unit: int) -> tuple[int, int]:
    """(độ dài cụm, số lần lặp) phủ được nhiều nhất tại i. Cụm ngắn thắng khi phủ bằng nhau."""
    best = (1, 1)
    for size in range(1, max_unit + 1):
        if i + 2 * size > len(keys):
            break
        runs = _run_at(keys, i, size)
        if runs >= 2 and runs * size > best[0] * best[1]:
            best = (size, runs)
    return best


def longest_run(text: str) -> int:
    """Số lần lặp liền nhau nhiều nhất của một cụm trong chữ (1 nếu không lặp)."""
    _, keys, max_unit = _units(text)
    best = 1
    i = 0
    while i < len(keys):
        size, runs = _best_run(keys, i, max_unit)
        best = max(best, runs)
        i += size * runs if runs > 1 else 1
    return best


def _swap_end(kept: str, last: str) -> str:
    """Mảnh cuối của cụm giữ lại mang dấu kết và khoảng trắng của lần lặp cuối:
    "biết, " + "... biết.\n" -> "biết.\n"."""
    word = kept.rstrip()
    last_word = last.rstrip()
    tail = last[len(last_word) :]
    end = ""
    while last_word and last_word[-1] in _END_PUNCT:
        end = last_word[-1] + end
        last_word = last_word[:-1]
    if end:
        word = word.rstrip(_SOFT_PUNCT + _END_PUNCT) + end
    return word + tail


def collapse_repeats(text: str, min_run: int = 4, keep: int = 1) -> str:
    """Cụm nào lặp liền nhau từ `min_run` lần trở lên thì chỉ giữ `keep` lần.

    Phần còn lại giữ nguyên từng ký tự (hoa thường, dấu câu, xuống dòng).
    """
    if min_run < 2 or keep < 1 or keep >= min_run:
        raise ValueError("cần 1 <= keep < min_run và min_run >= 2")
    tokens, keys, max_unit = _units(text)
    out: list[str] = []
    i = 0
    changed = False
    while i < len(tokens):
        size, runs = _best_run(keys, i, max_unit)
        if runs >= min_run:
            kept = tokens[i : i + size * keep]
            last = tokens[i + size * runs - 1]
            kept[-1] = _swap_end(kept[-1], last)
            out.extend(kept)
            i += size * runs
            changed = True
        elif runs > 1:
            out.extend(tokens[i : i + size * runs])
            i += size * runs
        else:
            out.append(tokens[i])
            i += 1
    if not changed:
        return text
    return "".join(out).strip()


def trim_repetition(source: str, text: str, min_run: int = 4) -> str:
    """Bản dịch lặp nhiều hơn chữ gốc thì cắt bớt về đúng mức lặp của chữ gốc.

    Chữ gốc "ha ha ha" (3 lần) mà model trả 10 lần "ha" thì giữ 3; chữ gốc lặp 5 lần thì bản
    dịch lặp 5 lần vẫn giữ nguyên.
    """
    if not text:
        return text
    src_run = longest_run(source) if source else 1
    threshold = max(min_run, src_run + 1)
    return collapse_repeats(text, min_run=threshold, keep=max(1, src_run))
