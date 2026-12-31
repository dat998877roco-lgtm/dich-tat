"""Thành ngữ Nhật, Hàn trong câu nháp: đổi sang cách nói thẳng rồi mới dịch.

"首になった" (bị đuổi việc) ra "Nó trở thành một cái cổ", "발목 잡지 마" (đừng cản) ra "Đừng giữ
mắt cá chân". Bộ dịch dịch đúng câu nói thẳng, nên viết lại câu gốc trước khi dịch; động từ chia
thế nào thì vế thay chia đúng thế ấy.

Bảng `idioms_cjk.txt` tự soạn: `thành ngữ => cách nói thẳng !! chữ chặn`, vế trái là biểu thức
chính quy, cộng thêm:
- tiếng Nhật `<引っ張る>`: động từ ở mọi dạng; thêm `1` (`<決める1>`) khi là nhóm 1 (bỏ る).
- tiếng Hàn `<잡/잡아>`: gốc động từ và dạng 아/어, để nhận cả 잡지, 잡으면, 잡은, 잡았다.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

_TABLE = Path(__file__).with_name("idioms_cjk.txt")
_VERB = re.compile(r"<([^<>=!]+)>")

# Đuôi động từ Nhật nhóm 5: dạng a, i, u, e, o và dạng đứng trước て/た.
_GODAN = {
    "る": "らりるれろっ", "く": "かきくけこい", "ぐ": "がぎぐげごい", "す": "さしすせそし",
    "む": "まみむめもん", "ぶ": "ばびぶべぼん", "ぬ": "なにぬねのん", "つ": "たちつてとっ",
    "う": "わいうえおっ",
}  # fmt: skip
_VOICED = frozenset("ぐむぶぬ")


class _Rule(NamedTuple):
    pattern: re.Pattern[str]
    write: Callable[[re.Match[str]], str]
    unless: re.Pattern[str] | None
    draft_only: bool


def _japanese(verb: str) -> dict[str, str]:
    """Các dạng của động từ, kể cả て/た để đổi được cặp て-で."""
    if verb.endswith("する"):
        head = verb[:-2]
        table = {
            "te": "して", "ta": "した", "ba": "すれば", "passive": "され", "can": "でき",
            "o": "しよう", "order": "しろ", "u": "する", "a": "し", "i": "し",
        }  # fmt: skip
        return {name: head + text for name, text in table.items()}
    if verb == "来る":
        return {
            "te": "来て", "ta": "来た", "ba": "来れば", "passive": "来られ", "can": "来られ",
            "o": "来よう", "order": "来い", "u": "来る", "a": "来", "i": "来",
        }  # fmt: skip
    if verb.endswith("1"):
        stem = verb[:-2]
        return {
            "te": stem + "て", "ta": stem + "た", "ba": stem + "れば",
            "passive": stem + "られ", "can": stem + "られ", "o": stem + "よう",
            "order": stem + "ろ", "u": stem + "る", "a": stem, "i": stem,
        }  # fmt: skip
    stem, last = verb[:-1], verb[-1]
    a, i, u, e, o, before_te = _GODAN[last]
    te, ta = ("で", "だ") if last in _VOICED else ("て", "た")
    return {
        "te": stem + before_te + te, "ta": stem + before_te + ta, "ba": stem + e + "ば",
        "passive": stem + a + "れ", "can": stem + e, "o": stem + o + "う", "order": stem + e,
        "u": stem + u, "a": stem + a, "i": stem + i,
    }  # fmt: skip


# Chữ phải theo sau thì mới đúng là dạng đó.
_JAPANESE_AFTER = {
    "can": "(?=[るなたてま])", "order": "(?=[よ。！!？?、」』…]|$)", "a": "(?=[なずぬん])",
}  # fmt: skip


def _hangul(syllable: str, final: int) -> str:
    """Chữ Hàn không có phụ âm cuối, thêm phụ âm cuối số `final`: 하 + ㄴ -> 한."""
    return chr(ord(syllable) + final)


def _final(syllable: str) -> int:
    return (ord(syllable) - 0xAC00) % 28


_N, _L, _B, _SS = 4, 8, 17, 20  # ㄴ, ㄹ, ㅂ, ㅆ


def _korean(verb: str) -> dict[str, str]:
    stem, inf = verb.split("/")
    head, last = stem[:-1], stem[-1]
    vowel = _final(last) == 0
    past = inf[:-1] + _hangul(inf[-1], _SS)
    return {
        "past": past,
        "present": (head + _hangul(last, _N) if vowel else stem + "는") + "다",
        "polite": (head + _hangul(last, _B) if vowel else stem + "습") + "니",
        "will": head + _hangul(last, _L) if vowel else stem + "을",
        "eu": stem if vowel else stem + "으",
        "done": head + _hangul(last, _N) if vowel else stem + "은",
        "stem": stem,
        "inf": inf,
    }


_KOREAN_AFTER = {"eu": "(?=[면니려러세시십])", "stem": "(?=[지고네는게기던냐니자다거겠도구])"}


def _compile(line: str, lang: str) -> _Rule:
    draft_only = line.startswith("~ ")
    line = line.removeprefix("~ ")
    idiom, _, rest = line.partition(" => ")
    plain, _, unless = rest.partition(" !! ")
    forms, after = (_japanese, _JAPANESE_AFTER) if lang == "ja" else (_korean, _KOREAN_AFTER)
    names: list[str] = []

    def spell(m: re.Match[str]) -> str:
        choices = []
        for name, text in forms(m[1]).items():
            names.append(name)
            choices.append(f"(?P<{name}>{re.escape(text)}{after.get(name, '')})")
        return f"(?:{'|'.join(choices)})"

    pattern = _VERB.sub(spell, idiom)
    if lang == "ko":
        pattern = r"(?<![가-힣])" + pattern
    elif re.match(r"[(?:]*[一-龯]", pattern):  # 人口を割り当て không phải 口を割る
        pattern = r"(?<![一-龯])" + (pattern if "|" not in pattern else f"(?:{pattern})")
    parts = _VERB.split(plain.strip())  # chữ thường xen kẽ động từ
    table = {n: "".join(p if k % 2 == 0 else forms(p)[n] for k, p in enumerate(parts))
             for n in names}  # fmt: skip
    if names:

        def write(m: re.Match[str]) -> str:
            return table[next(n for n in names if m[n] is not None)]
    else:

        def write(m: re.Match[str]) -> str:
            return parts[0]

    block = re.compile(unless.strip()) if unless else None
    return _Rule(re.compile(pattern), write, block, draft_only)


@lru_cache(maxsize=1)
def _rules() -> dict[str, tuple[_Rule, ...]]:
    found: dict[str, list[_Rule]] = {}
    lang = ""
    for line in _TABLE.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            lang = line.strip("[]")
        elif line.strip() and not line.startswith("#"):
            found.setdefault(lang, []).append(_compile(line, lang))
    return {lang: tuple(rules) for lang, rules in found.items()}


def plain_source(text: str, lang: str, draft: bool = True) -> str:
    """Câu Nhật, Hàn với thành ngữ đã đổi sang cách nói thẳng; tiếng khác trả nguyên câu.

    `draft=False`: cho model dịch chính trên máy, bỏ các mục model ấy vốn dịch đúng."""
    for rule in _rules().get(lang, ()):
        if rule.draft_only and not draft:
            continue
        if rule.pattern.search(text) and not (rule.unless and rule.unless.search(text)):
            text = rule.pattern.sub(rule.write, text)
    return text
