"""Câu nói quen, đứng trọn một câu: dùng thẳng câu tiếng Việt, không qua bộ dịch nháp.

"いただきます。" ra "Tôi sẽ ăn nó.", "다녀오겠습니다." ra "Tôi sẽ đến.", "ざまあみろ！" ra "Nào, đi
nào!". Những câu này không dịch từng chữ được, mà số lượng có hạn, nên để trong bảng `phrases.txt`.

Một dòng chữ có thể gồm nhiều câu ("덤벼! 이 자식아! 오늘 끝을 보자."): câu nào có trong bảng lấy từ
bảng, phần còn lại vẫn dịch bằng model.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path

from dichtat.engines.translate.dates import date_line

_TABLE = Path(__file__).with_name("phrases.txt")
_SENTENCE = re.compile(r"[^.!?。．！？…\n]*(?:[.!?。．！？…~〜♪]+[」』”\"')）]*\s*|\n+|$)")
_EDGES = " \t\u3000-–—「」『』“”\"'()（）[]♪~〜,、"
_MARKS = str.maketrans({"。": ".", "．": ".", "！": "!", "？": "?"})
_QUOTES = str.maketrans("「」『』“”、", '"""""",')  # như model vẫn viết


def _key(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\s,、'’]+", "", text)


@lru_cache(maxsize=1)
def _table() -> dict[str, dict[str, str]]:
    found: dict[str, dict[str, str]] = {}
    lang = ""
    for line in _TABLE.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            lang = line.strip("[]")
        elif line.strip() and not line.startswith("#"):
            left, _, vietnamese = line.partition(" = ")
            for phrase in left.split(" / "):
                for name in {lang, lang.partition("-")[0]}:  # [en-gọi] cũng thuộc bảng [en]
                    found.setdefault(name, {})[_key(phrase)] = vietnamese.strip()
    return found


def phrase(sentence: str, lang: str) -> str | None:
    """Câu tiếng Việt cho đúng một câu nói quen, giữ dấu câu và ngoặc của câu gốc."""
    table = _table().get(lang)
    if not table:
        return None
    m = re.fullmatch(
        rf"([{re.escape(_EDGES)}]*)(.*?)([.!?。．！？…~〜♪]*)([^\w]*)", sentence.strip()
    )
    if m is None or not m[2] or len(m[2]) > 30:
        return None
    marks = m[3].translate(_MARKS)
    said = _key(m[2])
    if "?" in marks:
        vietnamese = table.get(said + "?")
    else:
        vietnamese = table.get(said) or (table.get(said + "!") if marks else None)
        vietnamese = vietnamese or date_line(m[2], lang)
    if vietnamese is None:
        return None
    if sum(c.isalpha() for c in m[2]) > 3 and m[2].isupper():  # phụ đề toàn chữ hoa
        vietnamese = vietnamese.upper()
    return m[1].translate(_QUOTES) + vietnamese + marks + m[4].translate(_QUOTES)


def radio_calls(text: str) -> str | None:
    """Bản dịch của dòng tiếng Anh chỉ gồm lời gọi khi bắn súng, đánh trận ("Reloading! Cover
    me!"). None khi có câu nào không nằm trong phần [en-gọi] của bảng."""
    said = [phrase(s, "en-gọi") for s in _SENTENCE.findall(text) if s.strip()]
    return " ".join(s for s in said if s) if said and all(said) else None


def translate_with_phrases(
    texts: Sequence[str], lang: str, translate: Callable[[Sequence[str]], list[str]]
) -> list[str]:
    """Dịch các dòng, câu nói quen lấy từ bảng; mỗi lô chỉ gọi `translate` một lần."""
    if lang not in _table():
        return translate(texts)
    plan: list[list[str | int]] = []  # chữ: đã có tiếng Việt; số: vị trí trong `rest`
    rest: list[str] = []
    for text in texts:
        row: list[str | int] = []
        pending = ""
        sentences = [s for s in _SENTENCE.findall(text) if s]
        ready = [phrase(s, lang) for s in sentences]
        if not any(ready):
            sentences, ready = [text], [None]
        for sentence, known in zip(sentences, ready, strict=True):
            if known is None:
                pending += sentence
                continue
            if pending.strip():
                row.append(len(rest))
                rest.append(pending.strip())
            pending = ""
            row.append(known)
        if pending.strip():
            row.append(len(rest))
            rest.append(pending if len(sentences) == 1 else pending.strip())
        plan.append(row)
    done = translate(rest) if rest else []
    return [" ".join(p if isinstance(p, str) else done[p] for p in row) for row in plan]
