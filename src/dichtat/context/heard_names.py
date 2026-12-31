"""Sửa tên riêng tiếng Anh mà bộ nhận giọng nghe sai, theo từ điển của hồ sơ.

Bộ nhận giọng không biết tên trong phim, trong game nên viết theo âm: "Vinson Massif" thành
"vincent massive", "Ogarzynska" thành "ogar sinka" (182 câu FLEURS tiếng Anh, SenseVoice: 66 trên
179 tên không đúng chữ). Từ điển của người dùng so theo chữ nên lúc đó không khớp. Ở đây so theo âm:
đoạn nào trong câu nghe gần giống một tên trong từ điển thì viết lại đúng tên đó, trước khi dịch.

Chỉ dùng tên người dùng ghi trong hồ sơ. Tên app tự nhớ khi dịch có thể đã học từ một câu nghe sai.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

MAX_DISTANCE = 0.16  # khác nhau nhiều nhất chừng này phần âm
COMMON_DISTANCE = 0.13  # đoạn chỉ gồm từ thường ("lock a sing"): phải giống hơn, tên từ hai chữ
MIN_KEY = 5  # tên ngắn hơn thì từ nào cũng na ná
MAX_NAMES = 400
_COMMON_FILE = Path(__file__).with_name("tu_thuong_en.txt")  # nguồn: tu_thuong_en.NGUON.txt

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")
_GROUPS = (
    ("tch", "C"), ("sch", "S"), ("ch", "C"), ("sh", "S"), ("th", "0"), ("ph", "f"), ("gh", "g"),
    ("ck", "k"), ("qu", "kw"), ("x", "ks"), ("wh", "w"), ("kn", "n"), ("wr", "r"), ("dg", "j"),
    ("tz", "ts"), ("cz", "C"), ("sz", "S"),
)  # fmt: skip
_VOWELS = "aeiouy"
_SOFT = _VOWELS + "h"  # âm hay bị nghe thêm, nghe thiếu
_NEAR = ("bp", "dt0", "gkj", "sS", "SCj", "fvw", "mn", "lr", "sj")
_SOFT_COST = 0.6


@lru_cache(maxsize=1)
def common_words() -> frozenset[str]:
    """6.000 từ tiếng Anh hay gặp nhất, viết thường."""
    return frozenset(_COMMON_FILE.read_text(encoding="utf-8").split())


def _letters(text: str) -> str:
    flat = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in flat if "a" <= c <= "z")


@lru_cache(maxsize=4096)
def sound_key(text: str) -> str:
    """Cách đọc thô của một chữ, bỏ khoảng trắng: "Vinson Massif" -> "vinsonmasif"."""
    s = _letters(text)
    for group, sound in _GROUPS:
        s = s.replace(group, sound)
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k").replace("q", "k").replace("z", "s")
    s = re.sub(r"y(?=[^aeiou]|$)", "i", s)
    s = re.sub(r"(.)\1+", r"\1", s)
    return re.sub(r"(?<=[aeiou])h(?![aeiou])", "", s)


def _swap(a: str, b: str) -> float:
    if a == b:
        return 0.0
    if a in _VOWELS and b in _VOWELS:
        return 0.35
    return 0.5 if any(a in g and b in g for g in _NEAR) else 1.0


def _drop(c: str) -> float:
    return _SOFT_COST if c in _SOFT else 1.0


@lru_cache(maxsize=4096)
def _bag(key: str) -> Counter[str]:
    return Counter(c for c in key if c not in _SOFT)


def distance(a: str, b: str, limit: float = 1.0) -> float:
    """Phần âm khác nhau của hai khoá, 0 là đọc như nhau. Chắc chắn quá `limit` thì trả 1."""
    longest = max(len(a), len(b), 1)
    room = limit * longest
    if abs(len(a) - len(b)) * _SOFT_COST > room:
        return 1.0
    x, y = _bag(a), _bag(b)
    if max((x - y).total(), (y - x).total()) * 0.5 > room:
        return 1.0
    row = [0.0]
    for c in b:
        row.append(row[-1] + _drop(c))
    for c in a:
        new = [row[0] + _drop(c)]
        for j, d in enumerate(b):
            new.append(min(row[j] + _swap(c, d), row[j + 1] + _drop(c), new[j] + _drop(d)))
        row = new
        if min(row) > room:
            return 1.0
    return row[-1] / longest


class HeardNames:
    """Các tên của một hồ sơ, đã đổi ra cách đọc."""

    def __init__(self, names: Iterable[str]) -> None:
        self._names: list[tuple[str, str, int]] = []  # tên, khoá, số chữ
        for name in names:
            words = _WORD.findall(name)
            key = sound_key(name)
            latin = len(_letters(name)) >= 0.8 * sum(c.isalpha() for c in name)
            if words and latin and len(key) >= MIN_KEY and name[:1].isupper():
                self._names.append((name, key, len(words)))
            if len(self._names) >= MAX_NAMES:
                break

    def fix(self, text: str) -> str:
        """`text` với các tên nghe sai đã viết lại đúng."""
        if not self._names:
            return text
        words = list(_WORD.finditer(text))
        found: list[tuple[float, int, int, int, str]] = []
        most = max(n for _, _, n in self._names) + 2
        for i in range(len(words)):
            for j in range(i, min(len(words), i + most)):
                if j > i and text[words[j - 1].end() : words[j].start()].strip() not in ("", "-"):
                    break  # qua dấu câu
                piece = text[words[i].start() : words[j].end()]
                bare = re.sub(r"['’]s$", "", piece)
                key, size = sound_key(bare), j - i + 1
                common = all(self._is_common(w) for w in _WORD.findall(bare))
                for name, wanted, n in self._names:
                    if not n - 1 <= size <= n + 2:
                        continue
                    if common and n < 2:
                        limit = 0.0
                    else:
                        limit = COMMON_DISTANCE if common else MAX_DISTANCE
                    d = distance(key, wanted, limit)
                    if d <= limit:
                        found.append((d, -size, i, j, name + piece[len(bare) :]))
        taken: set[int] = set()
        spots: list[tuple[int, int, str]] = []
        for _, _, i, j, name in sorted(found):
            if taken.isdisjoint(range(i, j + 1)):
                taken.update(range(i, j + 1))
                spots.append((words[i].start(), words[j].end(), name))
        for start, end, name in sorted(spots, reverse=True):
            text = text[:start] + name + text[end:]
        return text

    @staticmethod
    def _is_common(word: str) -> bool:
        w = word.lower()
        common = common_words()
        return w in common or (w.endswith("s") and w[:-1] in common) or "'" in w or "’" in w
