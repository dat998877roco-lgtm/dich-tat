"""Sửa tên riêng tiếng Trung, tiếng Nhật mà bộ nhận giọng nghe sai, theo từ điển của hồ sơ.

Tiếng Trung nhiều chữ cùng âm nên tên người hay bị viết bằng chữ khác: "许玮甯" thành "徐伟宁"
(giọng đọc AISHELL, SenseVoice: 269 trên 575 tên không đúng chữ, sửa theo cách này còn 91). Ở đây
so từng chữ theo âm, bỏ thanh điệu; tên từ ba chữ được lệch thêm các cặp âm hay lẫn (zh/z, n/l,
ang/an...). Cách so học từ PassByYou888/zASR-zh-context (Apache-2.0), mã viết riêng cho app.

Tiếng Nhật chỉ sửa tên viết bằng katakana (FLEURS: 35 trên 127 tên sai): đổi chữ kana ra âm rồi so
như tên tiếng Anh. Tên viết bằng kanji chưa sửa được.

Tên tiếng Anh ở `heard_names.py`. Chỉ dùng tên người dùng ghi trong hồ sơ.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

from dichtat.context.heard_names import MAX_DISTANCE, MAX_NAMES, distance

_HERE = Path(__file__).parent


@lru_cache(maxsize=2)
def _words(language: str) -> frozenset[str]:
    path = _HERE / f"tu_thuong_{language}.txt"  # nguồn: tu_thuong_cjk.NGUON.txt
    return frozenset(path.read_text(encoding="utf-8").split())


def _replace(text: str, found: Iterable[tuple[float, int, int, int, str]]) -> str:
    """Viết tên vào các đoạn (độ lệch, thứ tự phụ, đầu, cuối, tên), đoạn giống nhất trước."""
    taken: set[int] = set()
    spots: list[tuple[int, int, str]] = []
    for _, _, start, end, name in sorted(found):
        if taken.isdisjoint(range(start, end)):
            taken.update(range(start, end))
            spots.append((start, end, name))
    for start, end, name in sorted(spots, reverse=True):
        text = text[:start] + name + text[end:]
    return text


# ----- tiếng Trung -----
_HAN = re.compile(r"[\u3400-\u9fff]+")
_LONGEST_WORD = 4
_FAR = 9
# Chữ công cụ của câu nói ("这里是好的"): bộ nhận giọng hiếm khi viết tên người bằng các chữ này.
# Chỉ chặn với tên tới ba chữ, tên phiên âm dài ("布赖恩科在奇") thì vẫn sửa.
_PARTICLES = frozenset(
    "的了是我你他她它们們这這那哪谁誰不没沒在有就都也很还還又吗嗎呢吧啊着著过過把被给給从從到说說要让讓因个個"
)
# Tên hai chữ phải đúng âm; ba chữ được lẫn một âm, dài hơn được lẫn hai.
_MAX_NEAR = {2: 0, 3: 1}


@lru_cache(maxsize=1)
def _readings() -> dict[str, tuple[frozenset[str], frozenset[str]]]:
    """Chữ Hán -> (các âm đọc không thanh điệu, các âm đó sau khi gộp âm hay lẫn)."""
    sounds: dict[str, set[str]] = defaultdict(set)
    for line in (_HERE / "am_han.txt").read_text(encoding="utf-8").splitlines():
        sound, _, chars = line.partition(" ")
        for c in chars:
            sounds[c].add(sound)
    return {c: (frozenset(s), frozenset(map(_blur, s))) for c, s in sounds.items()}


def _blur(sound: str) -> str:
    if sound[:2] in ("zh", "ch", "sh"):
        sound = sound[0] + sound[2:]
    elif sound[0] == "n":
        sound = "l" + sound[1:]
    return sound[:-1] if sound.endswith(("ang", "eng", "ing")) else sound


def _han_gap(a: str, b: str, limit: int) -> int:
    """Số chữ chỉ gần âm giữa đoạn nghe được `a` và tên `b` cùng độ dài.

    Có chữ khác hẳn âm, hoặc quá `limit` chữ gần âm, thì trả _FAR."""
    table = _readings()
    near, short = 0, len(a) <= 3
    for x, y in zip(a, b, strict=True):
        if x == y:
            continue
        if (short and x in _PARTICLES) or x not in table or y not in table:
            return _FAR
        if table[x][0] & table[y][0]:
            continue
        near += 1
        if near > limit or not table[x][1] & table[y][1]:
            return _FAR
    return near


class HeardHanNames:
    """Tên tiếng Trung của một hồ sơ."""

    def __init__(self, names: Iterable[str]) -> None:
        self._by_size: dict[int, list[str]] = defaultdict(list)
        kept = [n for n in names if len(n) >= 2 and _HAN.fullmatch(n)]
        for name in kept[:MAX_NAMES]:
            self._by_size[len(name)].append(name)

    def fix(self, text: str) -> str:
        """`text` với các tên bị viết bằng chữ cùng âm đã viết lại đúng."""
        if not self._by_size:
            return text
        found: list[tuple[float, int, int, int, str]] = []
        for run in _HAN.finditer(text):
            s, at = run.group(), run.start()
            if len(s) < 2:
                continue
            cut = self._inside_words(s)
            for size, names in self._by_size.items():
                limit = _MAX_NEAR.get(size, 2)
                for i in range(len(s) - size + 1):
                    j = i + size
                    piece = s[i:j]
                    if piece in names:  # đã đúng: giữ chỗ, đoạn chồng lên nó không được đổi
                        found.append((-1, -size, at + i, at + j, piece))
                        continue
                    # Đoạn là từ thường, hoặc cắt ngang một từ thường: không phải tên.
                    if cut[i] or cut[j] or piece in _words("zh"):
                        continue
                    for name in names:
                        gap = _han_gap(piece, name, limit)
                        if gap <= limit:
                            found.append((gap, -size, at + i, at + j, name))
        return _replace(text, found)

    @staticmethod
    def _inside_words(s: str) -> list[bool]:
        """Với mỗi chỗ giữa hai chữ: có nằm trong một từ thường nào không."""
        cut = [False] * (len(s) + 1)
        words = _words("zh")
        for i in range(len(s) - 1):
            for j in range(i + 2, min(len(s), i + _LONGEST_WORD) + 1):
                if s[i:j] in words:
                    cut[i + 1 : j] = [True] * (j - i - 1)
        return cut


# ----- tiếng Nhật -----
_KANA = re.compile(r"[ぁ-ゖァ-ヴー・]+")
_KATAKANA_WORD = re.compile(r"[ァ-ヴー]+")
_MIN_KANA, _MAX_KANA = 3, 20
_MIN_KEY = 6
_KATAKANA_SHARE = 0.7  # tên nghe sai có thể lẫn vài chữ hiragana, chứ không phần lớn
_SMALL = "ァィゥェォャュョ"
_ROWS = {
    "": "アイウエオ", "k": "カキクケコ", "s": "サシスセソ", "t": "タチツテト", "n": "ナニヌネノ",
    "h": "ハヒフヘホ", "m": "マミムメモ", "r": "ラリルレロ", "g": "ガギグゲゴ", "d": "ダヂヅデド",
    "b": "バビブベボ", "p": "パピプペポ",
}  # fmt: skip
_KANA_SOUND = {
    c: row + v for row, chars in _ROWS.items() for c, v in zip(chars, "aiueo", strict=True)
}
_KANA_SOUND |= dict(zip("ザジズゼゾ", ("sa", "ji", "su", "se", "so"), strict=True))
_KANA_SOUND |= dict(zip("ヤユヨワヲンヴ", ("ya", "yu", "yo", "wa", "o", "n", "b"), strict=True))
_KANA_SOUND |= dict(zip("シチツフヂヅ", ("Si", "Ci", "tsu", "fu", "ji", "su"), strict=True))
_KANA_SOUND |= dict(zip(_SMALL, ("a", "i", "u", "e", "o", "a", "u", "o"), strict=True))
_KANA_SOUND |= dict.fromkeys("ーッ・", "")


@lru_cache(maxsize=4096)
def kana_key(text: str) -> str:
    """Cách đọc thô của chữ kana: "ヴェルサイユ" -> "berusaiyu". Có chữ khác kana thì trả ""."""
    out = ""
    for c in text:
        c = chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c
        sound = _KANA_SOUND.get(c)
        if sound is None:
            return ""
        if c in _SMALL and out[-1:] and out[-1] in "aiueo":
            out = out[:-1]  # "ヴェ" là "be", không phải "bue"
        out += sound
    return re.sub(r"(.)\1+", r"\1", out)


def _is_katakana(c: str) -> bool:
    return "ァ" <= c <= "ヴ" or c == "ー"


class HeardKanaNames:
    """Tên tiếng Nhật viết bằng katakana của một hồ sơ."""

    def __init__(self, names: Iterable[str]) -> None:
        keyed = [
            (n, kana_key(n)) for n in names if n and all(_is_katakana(c) or c == "・" for c in n)
        ]
        self._names = [(n, k) for n, k in keyed if len(k) >= _MIN_KEY][:MAX_NAMES]
        self._known = {w for n in names for w in _KATAKANA_WORD.findall(n)}

    def fix(self, text: str) -> str:
        """`text` với các tên katakana nghe sai đã viết lại đúng."""
        if not self._names:
            return text
        found: list[tuple[float, int, int, int, str]] = []
        for run in _KANA.finditer(text):
            s, at = run.group(), run.start()
            for i in range(len(s)):
                for j in range(i + _MIN_KANA, min(len(s), i + _MAX_KANA) + 1):
                    piece = s[i:j]
                    if not self._may_be_name(s, i, j):
                        continue
                    key = kana_key(piece)
                    for name, wanted in self._names:
                        d = distance(key, wanted, MAX_DISTANCE)
                        if d <= MAX_DISTANCE:
                            found.append((d, -len(piece), at + i, at + j, name))
        return _replace(text, found)

    def _may_be_name(self, s: str, i: int, j: int) -> bool:
        piece = s[i:j]
        if "・" in (piece[0], piece[-1]):
            return False
        if sum(map(_is_katakana, piece)) < _KATAKANA_SHARE * len(piece):
            return False
        # Không cắt ngang một từ katakana.
        if i and _is_katakana(s[i - 1]) and _is_katakana(s[i]):
            return False
        if j < len(s) and _is_katakana(s[j]) and _is_katakana(s[j - 1]):
            return False
        # Có từ thường ("ドレス") hoặc tên đã đúng ở trong: để yên. Tên nhiều phần ("マリー・...")
        # thì chỉ để yên khi phần nào cũng vậy.
        settled = [w in _words("ja") or w in self._known for w in _KATAKANA_WORD.findall(piece)]
        return not (all(settled) if "・" in piece else any(settled))
