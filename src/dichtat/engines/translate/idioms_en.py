"""Thành ngữ tiếng Anh trong câu nháp: đổi sang cách nói thẳng rồi mới dịch.

Bộ dịch nhanh dịch theo mặt chữ: "You're toast." thành "Anh là bánh mì nướng", "Be my guest."
thành "Hãy là khách của tôi". Cùng model ấy dịch đúng câu nói thẳng ("You're finished.", "Please go
ahead."), nên chỉ cần viết lại câu tiếng Anh. Bản dịch chính (Gemini, Ollama) không qua đây.

Bảng `idioms_en.txt` tự soạn, mỗi dòng: `thành ngữ => cách nói thẳng !! chữ chặn`.
- `<kick>`: động từ ở mọi thì, vế phải giữ đúng thì đó (`<die>`).
- `{p}` my, your, John's... · `{po}` me, you, John tương ứng · `{self}` myself, yourself...
- `{o}` me, you, him, everyone... · `{os}` dạng chủ ngữ của nó.
- `^` ở đầu: chỉ khi mở đầu một vế câu; `^$` ở cuối: chỉ khi hết vế câu; `^,`: có dấu phẩy sau.
- Chữ chặn: câu có chữ này thì có thể đang nói nghĩa đen, để nguyên.

Thành ngữ nào hay gặp chọn theo số lần xuất hiện trong phụ đề phim, thành ngữ nào ít khi mang nghĩa
đen xem ở MAGPIE (hslh/magpie-corpus, CC BY 4.0); không chép câu nào của các bộ đó vào bảng.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

_TABLE = Path(__file__).with_name("idioms_en.txt")

# Động từ bất quy tắc: quá khứ, phân từ. Còn lại theo quy tắc.
_IRREGULAR = {
    line.split()[0]: (line.split()[1], line.split()[-1])
    for line in """
be was been|beat beat beaten|become became become|begin began begun|bend bent|bite bit bitten
blow blew blown|break broke broken|bring brought|buy bought|catch caught|come came come|cost cost
cut cut|do did done|drive drove driven|feel felt|get got gotten|give gave given|go went gone
have had|hear heard|hide hid hidden|hit hit|keep kept|know knew known|lay laid|leave left|lend lent
let let|lie lay lain|lose lost|make made|mean meant|pay paid|quit quit|rise rose risen
ring rang rung|rub rubbed|run ran run|say said|see saw seen|sleep slept|spill spilled|spit spat
steal stole stolen
stab stabbed|slip slipped|chicken chickened|cover covered|understand understood|take took taken
tell told|think thought|throw threw thrown|drop dropped|stop stopped|win won|hurt hurt
panic panicked|kid kidded|stay stayed|pop popped|fall fell fallen|add added|reveal revealed
""".replace("\n", "|").split("|")
    if line.strip()
}
_DOUBLE_ING = {"cut", "get", "hit", "let", "quit", "rub", "run", "spit", "stab", "slip", "drop",
               "stop", "win", "kid", "pop", "begin"}  # fmt: skip
_AFTER_HAVE = re.compile(
    r"(?:\b(?:have|has|had|having|been|be|being|is|are|was|were|am|gets?|got)|'(?:ve|s|re|m|d)|"
    r"\b(?:haven|hasn|hadn|isn|aren|wasn|weren)'t)(?: (?:already|just|never|really|all|not|you|we|"
    r"i|they|he|she|it))?\s*$",
    re.IGNORECASE,
)
# Trước động từ là chỗ chỉ đi với nguyên mẫu: "to", "can", "don't", hoặc đầu câu (câu bảo làm).
_NEEDS_BASE = re.compile(
    r"(?:^|[.!?,;:\"(♪-]|\b(?:to|will|would|can|could|should|must|may|might|shall|do|does|did|gonna|"
    r"gotta|wanna|let's|let \w+|please|just|and|or|better|not|never|always|why)|'(?:ll|d)|n't"
    r"(?: you)?)\s*$",
    re.IGNORECASE,
)
_BE = {
    "am": "base", "'m": "base", "are": "base", "'re": "base", "is": "s", "'s": "s", "was": "past",
    "were": "past", "be": "base", "been": "pp", "being": "ing",
}  # fmt: skip
_OBJECT = {"my": "me", "your": "you", "his": "him", "her": "her", "our": "us", "their": "them"}
_SUBJECT = {"me": "I", "him": "he", "her": "she", "us": "we", "them": "they"}

_START = r"(?:(?<=^)|(?<=[.!?,;:\"“(♪-])|(?<=[.!?,;:\"“(♪-] ))"
_END = (
    r"(?=\s*(?:[.!?,;:…\"”)♪]|--|- |$)|\s+(?:now|man|dude|guys|boys|girls|okay|ok|then|please|kid|"
    r"buddy|fellas|folks|sir|honey|pal|already|and|but|so|or|because|when|if|until|before|after|"
    r"right now|this time)\b)"
)


class _Rule(NamedTuple):
    key: str  # từ phải có trong câu, để bỏ qua nhanh
    pattern: re.Pattern[str]
    verbs: tuple[str, ...]
    plain: str
    unless: re.Pattern[str] | None


@lru_cache(maxsize=512)
def _forms(verb: str) -> dict[str, str]:
    """{"base", "s", "past", "pp", "ing"} của một động từ."""
    if verb == "be":
        return {"base": "be", "s": "is", "past": "was", "pp": "been", "ing": "being"}
    if verb == "have":
        return {"base": "have", "s": "has", "past": "had", "pp": "had", "ing": "having"}
    consonant_y = verb.endswith("y") and verb[-2] not in "aeiou"
    es = verb.endswith(("s", "sh", "ch", "x", "z", "o"))
    third = verb[:-1] + "ies" if consonant_y else verb + ("es" if es else "s")
    if verb in _IRREGULAR:
        past, pp = _IRREGULAR[verb]
    else:
        regular = verb[:-1] + "ied" if consonant_y else verb + ("d" if verb[-1] == "e" else "ed")
        past = pp = regular
    if verb in _DOUBLE_ING:
        ing = verb + verb[-1] + "ing"
    elif verb.endswith("ie"):
        ing = verb[:-2] + "ying"
    elif verb == "panic":
        ing = "panicking"
    elif verb.endswith("e") and not verb.endswith("ee"):
        ing = verb[:-1] + "ing"
    else:
        ing = verb + "ing"
    return {"base": verb, "s": third, "past": past, "pp": pp, "ing": ing}


def _spell(verb: str) -> str:
    if verb == "be":
        return r"\b(?:am|is|are|was|were|be|been|being)|'(?:m|re|s)"
    forms = dict.fromkeys(_forms(verb).values())
    if verb == "get":
        forms["got"] = None
    dropped = [f[:-1] + "'" for f in forms if f.endswith("ing")]  # "pullin' my leg"
    return "|".join(re.escape(f) for f in sorted([*forms, *dropped], key=len, reverse=True))


def _which(verb: str, seen: str, before: str) -> str:
    """Dạng của động từ vừa gặp; "pulled" sau "have", "was" là phân từ."""
    seen = seen.lower()
    if verb == "be":
        return _BE[seen]
    if seen.endswith("in'"):
        return "ing"
    forms = _forms(verb)
    if seen == forms["base"] and seen != forms["past"]:
        return "base"
    for name in ("s", "ing"):
        if seen == forms[name]:
            return name
    after_have = _AFTER_HAVE.search(before) is not None
    if seen == forms["base"]:  # hit, let, cut: ba dạng như nhau
        if _NEEDS_BASE.search(before):
            return "base"
        return "pp" if after_have else "past"
    if seen == forms["pp"] and (after_have or seen != forms["past"]):
        return "pp"
    return "past"


def _to_be(form: str, before: str) -> str:
    """Dạng của "be" theo chủ ngữ đứng trước: "guys mean business" -> "guys are serious"."""
    if form == "base" and _NEEDS_BASE.search(before):
        return "be"
    plural = re.search(r"\b(?:you|we|they|these|those|\w+s)\s*$", before, re.IGNORECASE)
    if form == "past":
        return "were" if plural else "was"
    return "am" if re.search(r"\bI\s*$", before) else "are"


_TOKENS: dict[str, str] = {
    "{p}": r"(?P<p>my|your|his|her|our|their|its|\w+'s)",
    "{o}": r"(?P<o>me|you|him|her|us|them|it|everyone|everybody|someone|somebody|anyone|\w+)",
    "{self}": r"(?:my|your|him|her|our|them|it)sel(?:f|ves)",
}


def _compile(line: str) -> _Rule:
    idiom, _, rest = line.partition(" => ")
    plain, _, unless = rest.partition(" !! ")
    verbs: list[str] = []
    start, end = r"(?<![\w'])", r"(?![\w'])"
    words = idiom.split()
    if words[0] == "^":
        words, start = words[1:], _START
    if words[-1] == "^$":
        words, end = words[:-1], end + _END
    elif words[-1] == "^,":
        words, end = words[:-1], r"(?=,)"
    parts: list[str] = []
    for word in words:
        if word in _TOKENS:
            parts.append(_TOKENS[word])
        elif word.startswith("<"):
            verb = word.strip("<>")
            verbs.append(verb)
            parts.append(f"(?P<v{len(verbs)}>{_spell(verb)})")
        else:
            parts.append(word)
    if words[0] == "<be>" or words[0].startswith("'"):
        start = ""  # "I'm broke", "I've got your back"
    literal = [w for w in words if re.fullmatch(r"[a-z]+", w)]
    return _Rule(
        max(literal, key=len, default=""),
        re.compile(start + r"\s+".join(parts) + end, re.IGNORECASE),
        tuple(verbs),
        plain.strip(),
        re.compile(unless.strip(), re.IGNORECASE) if unless else None,
    )


@lru_cache(maxsize=1)
def _rules() -> tuple[_Rule, ...]:
    lines = _TABLE.read_text(encoding="utf-8").splitlines()
    return tuple(_compile(line) for line in lines if line.strip() and not line.startswith("#"))


def _writer(rule: _Rule) -> Callable[[re.Match[str]], str]:
    def write(m: re.Match[str]) -> str:
        before = m.string[: m.start()]
        found = m.groupdict()
        form = _which(rule.verbs[0], found["v1"], before) if rule.verbs else "base"

        def verb(v: re.Match[str]) -> str:
            if v[1] == "be" and rule.verbs[:1] == ("be",):
                return found["v1"]
            if v[1] == "be" and form in ("base", "past"):
                return _to_be(form, before)
            return _forms(v[1])[form]

        new = re.sub(r"<(\w+)>", verb, rule.plain)
        if owner := found.get("p"):
            other = _OBJECT.get(owner.lower(), owner.removesuffix("'s"))
            new = new.replace("{po}", other).replace("{p}", owner)
        if other := found.get("o"):
            new = new.replace("{os}", _SUBJECT.get(other.lower(), other)).replace("{o}", other)
        old = m.group()
        if len(old) > 3 and old.isupper():
            new = new.upper()
        elif old[:1].isupper():
            new = new[:1].upper() + new[1:]
        if before[-1:].isalnum() and new[:1].isalnum():
            new = " " + new
        return new

    return write


def plain_english(text: str) -> str:
    """Câu tiếng Anh với thành ngữ đã đổi sang cách nói thẳng; không có thì trả nguyên câu."""
    if "’" in text:
        plain = plain_english(text.replace("’", "'"))
        return text if plain == text.replace("’", "'") else plain
    low = text.lower()
    for rule in _rules():
        if rule.key in low and (rule.unless is None or not rule.unless.search(text)):
            text = rule.pattern.sub(_writer(rule), text)
    return text
