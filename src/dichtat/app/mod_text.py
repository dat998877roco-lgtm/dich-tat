"""Chữ mod XUnity gửi từ game: câu nào dịch bằng model nhanh, câu nào cần model trên máy.

XUnity gửi từng câu một và chờ trả lời rồi mới gửi câu sau. Model trên máy mất khoảng 2 giây mỗi
câu, nên một màn tin tức làm nút bấm phải chờ cả phút. Ở đây chỉ hiệu ứng lá bài (sai một chữ là
sai luật) đi đường chậm, phần còn lại dùng model nhanh.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from dichtat.app.card_rules import md_line
from dichtat.core.models import ContentKind, Segment

_RULES = re.compile(
    r"\b(face-up|face-down|summon(?:s|ed|ing)?|GY|graveyard|your opponent|this card|"
    r"once per turn|negate[ds]?|banish(?:ed)?|tribute[ds]?|monsters?|materials?|ATK|DEF|"
    r"Deck|destroy(?:s|ed)?|target(?:s|ed)?|spells?|traps?|LP|the field|your hand|inflict|"
    r"damage|Phase)\b",
    re.IGNORECASE,
)
_EFFECT_CHARS = 60
# Một cụm là đủ biết câu ngắn này nói về luật, không phải chữ menu.
_SURE_RULE = re.compile(
    r"\bunaffected by\b|\beffect damage\b|\bwith effects of\b|\bLevels?/Ranks?\b", re.IGNORECASE
)
# Thẻ định dạng của TextMesh Pro, chỗ trống {0} và xuống dòng: giữ nguyên, chỉ dịch phần ở giữa.
# "%s", "%02d": chỗ điền của printf, model chèn dấu cách vào là game hỏng. Không có cờ dấu cách để
# "50% damage" không thành chỗ điền.
_PRINTF = r"%(?:\d+\$)?[-+#0]*\d*(?:\.\d+)?[sdif](?![a-zA-Z])"
_MARKUP = re.compile(r"(</?[a-zA-Z#][^<>]*>|\{[^{}]*\}|" + _PRINTF + r"|\r?\n)")
_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_NAME = "(?P<m>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\\.?"
# "Jan 14", "Jan 14, 2027", "2027 Jan 14", "31 Dec 2026". Chỉ chữ hoa đầu: "may 2" không phải ngày.
_DATES = (
    re.compile(rf"\b(?P<d>\d{{1,2}}) {_NAME} (?P<y>\d{{4}})\b"),
    re.compile(rf"\b(?P<y>\d{{4}}) {_NAME} (?P<d>\d{{1,2}})\b"),
    re.compile(rf"\b{_NAME} (?P<d>\d{{1,2}})\b(?:, (?P<y>\d{{4}})\b)?"),
)


def is_effect(text: str) -> bool:
    """Mô tả luật của lá bài: dài, có ít nhất hai từ của luật chơi."""
    if _SURE_RULE.search(text):
        return True
    if len({w.lower() for w in _RULES.findall(text)}) < 2:
        return False
    # Hiệu ứng ngắn ("Destroy all monsters your opponent controls.") là một câu có dấu chấm.
    return len(text) >= _EFFECT_CHARS or (len(text) >= 25 and text.rstrip().endswith("."))


def plain_dates(text: str) -> str:
    """Ngày viết kiểu Anh thành ngày/tháng: "Jan 14 11:59" -> "14/1 11:59"."""

    def swap(m: re.Match[str]) -> str:
        year = f"/{m['y']}" if m["y"] else ""
        return f"{int(m['d'])}/{_MONTHS[m['m'].lower()]}{year}"

    for pattern in _DATES:
        text = pattern.sub(swap, text)
    return text


# Câu có thẻ định dạng ở giữa ("a <b>brave</b> new world"): cắt ở từng thẻ thì mỗi khúc dịch riêng,
# trật tự từ sai. Che cả cụm trong thẻ bằng một mã, dịch cả câu, dịch riêng chữ trong thẻ.
_LINE = re.compile(r"(\r?\n|<br ?/?>)")
_PAIRED = re.compile(
    r"(<([a-zA-Z]+)(?:=[^<>]*)?>|\{([a-zA-Z]+)(?:=[^{}]*)?\})([^<>{}]*)(</\2>|\{/\3\})"
)
_LONE = re.compile(r"<[a-zA-Z#/][^<>]*>|\{[^{}]*\}|" + _PRINTF)
_VALUE = re.compile(r"\{[^{}]*\}|" + _PRINTF)  # chỗ điền tên hay số: là một phần của câu
_CODE = re.compile(r"X(\d+)Z")
_LETTER = re.compile(r"[^\W\d_]")
_JOINED = re.compile(r"(X\d+Z)\s?([:/-])\s?(?=X\d+Z)")


def _tagged(
    line: str,
    translate: Callable[[list[Segment]], dict[int, str]],
    ready: Callable[[str], str | None],
) -> str | None:
    """Dịch cả câu có thẻ ở giữa. None: không phải loại này, hay model làm rơi mã."""
    if _CODE.search(line):
        return None
    spans: list[tuple[str, str, str]] = []  # thẻ mở (hay thẻ đơn), chữ trong, thẻ đóng

    def hide(m: re.Match[str]) -> str:
        pair = (m[1], m[4], m[5]) if m.re is _PAIRED else (m[0], "", "")
        spans.append(pair)
        return f"X{len(spans)}Z"

    masked = _LONE.sub(hide, _PAIRED.sub(hide, line)).strip()
    outer = _CODE.sub("", masked)
    # Thẻ đơn chỉ ở đầu hay cuối câu thì cắt ra như cũ là đủ; chữ trong thẻ và chỗ điền là một phần
    # của câu ("{0}を手に入れた"). Thẻ lồng nhau thì không ghép lại được.
    # Chữ trong thẻ đã có bản dịch sẵn ("<b>29 day(s) left</b> LOG") là nhãn riêng của nó.
    part = any(
        _VALUE.fullmatch(opening) or (inner.strip() and ready(inner.strip()) is None)
        for opening, inner, _ in spans
    )
    middle = re.sub(r"^(?:X\d+Z\s*)+|(?:\s*X\d+Z)+[.!?:]*$", "", masked)
    if not _LETTER.search(outer) or not (part or _CODE.search(middle)):
        return None
    if any(_CODE.search(inner) for _, inner, _ in spans):
        return None
    sentence = ready(masked)
    todo = [] if sentence is not None else [Segment(0, 1, masked, ContentKind.DIALOGUE)]
    inners: list[str | None] = []
    for i, (_, inner, _) in enumerate(spans, 1):
        body = inner.strip()
        known = ready(body) if _LETTER.search(body) else body
        inners.append(known)
        if known is None:
            todo.append(Segment(i, 1, body, ContentKind.DIALOGUE))
    found = translate(todo) if todo else {}
    out = sentence if sentence is not None else found.get(0, "")
    # "%02d:%02d": model thêm dấu cách giữa hai chỗ điền.
    out = _JOINED.sub(r"\1\2", out) if _JOINED.search(masked) else out
    if sorted(int(n) for n in _CODE.findall(out)) != list(range(1, len(spans) + 1)):
        return None
    for i, (opening, inner, closing) in enumerate(spans, 1):
        body = inners[i - 1] if inners[i - 1] is not None else found.get(i, "")
        if inner.strip() and not body:
            return None
        if body and inner.strip()[-1:] not in ".。":
            body = body.rstrip(".")  # model coi tên trong thẻ là cả câu, thêm dấu chấm
        whole = opening + (inner.replace(inner.strip(), body) if inner.strip() else inner) + closing
        out = out.replace(f"X{i}Z", whole)
    return line.replace(line.strip(), out)


# Bộ đếm nhiệm vụ "(0/15)": tách ra để câu tra được bảng, và một câu chỉ dịch một lần.
_COUNTER = re.compile(r"\s*\(\d+/\d+\)$")


def strip_markup(text: str) -> str:
    """Bỏ thẻ định dạng, giữ chỗ điền và xuống dòng."""
    return re.sub(r"</?[a-zA-Z#][^<>]*>|\{/?(?:b|i|u|s|color|size|font|a)(?:=[^{}]*)?\}", "", text)


def translate_pieces(
    text: str,
    translate: Callable[[list[Segment]], dict[int, str]],
    ready: Callable[[str], str | None] = md_line,
) -> str:
    """Dịch phần chữ giữa các thẻ. Rỗng khi có phần nào không dịch được. `ready`: câu có sẵn bản
    dịch, mặc định là bảng của Master Duel."""
    lines = _LINE.split(text)
    whole = {}
    for i in range(0, len(lines), 2):
        body = plain_dates(lines[i])
        if (done := _tagged(body, translate, ready)) is not None:
            whole[i] = done
    if whole:
        for i in range(0, len(lines), 2):
            if i not in whole:
                whole[i] = translate_pieces(lines[i], translate, ready)
                if lines[i] and not whole[i]:
                    return ""
            lines[i] = whole[i]
        return "".join(lines)
    pieces = _MARKUP.split(text)
    todo = []
    for i in range(0, len(pieces), 2):  # vị trí lẻ là thẻ
        pieces[i] = plain_dates(pieces[i])
        body = _COUNTER.sub("", pieces[i].strip())
        if not re.search(r"[^\W\d_]", body):
            continue
        known = ready(body)
        if known is not None:
            pieces[i] = pieces[i].replace(body, known)
        else:
            todo.append(Segment(i, 1, body, ContentKind.DIALOGUE))
    found = translate(todo) if todo else {}
    for seg in todo:
        vi = found.get(seg.region_id, "")
        if not vi:
            return ""
        pieces[seg.region_id] = pieces[seg.region_id].replace(seg.text, vi)
    return "".join(pieces)
