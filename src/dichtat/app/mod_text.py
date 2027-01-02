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
# Thẻ định dạng của TextMesh Pro, chỗ trống {0} và xuống dòng: giữ nguyên, chỉ dịch phần ở giữa.
_MARKUP = re.compile(r"(</?[a-zA-Z#][^<>]*>|\{[^{}]*\}|\r?\n)")
_QUOTED = re.compile(r'"([^"\n]{2,60})"')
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
    if len({w.lower() for w in _RULES.findall(text)}) < 2:
        return False
    # Hiệu ứng ngắn ("Destroy all monsters your opponent controls.") là một câu có dấu chấm.
    return len(text) >= _EFFECT_CHARS or (len(text) >= 25 and text.rstrip().endswith("."))


def quoted_names(text: str) -> dict[str, str]:
    """Trong hiệu ứng, tên lá bài nằm trong ngoặc kép: giữ nguyên tiếng Anh."""
    return {name: name for name in _QUOTED.findall(text)}


def plain_dates(text: str) -> str:
    """Ngày viết kiểu Anh thành ngày/tháng: "Jan 14 11:59" -> "14/1 11:59"."""

    def swap(m: re.Match[str]) -> str:
        year = f"/{m['y']}" if m["y"] else ""
        return f"{int(m['d'])}/{_MONTHS[m['m'].lower()]}{year}"

    for pattern in _DATES:
        text = pattern.sub(swap, text)
    return text


# Bộ đếm nhiệm vụ "(0/15)": tách ra để câu tra được bảng, và một câu chỉ dịch một lần.
_COUNTER = re.compile(r"\s*\(\d+/\d+\)$")


def translate_pieces(text: str, translate: Callable[[list[Segment]], dict[int, str]]) -> str:
    """Dịch phần chữ giữa các thẻ. Rỗng khi có phần nào không dịch được."""
    pieces = _MARKUP.split(text)
    todo = []
    for i in range(0, len(pieces), 2):  # vị trí lẻ là thẻ
        pieces[i] = plain_dates(pieces[i])
        body = _COUNTER.sub("", pieces[i].strip())
        if not re.search(r"[^\W\d_]", body):
            continue
        ready = md_line(body)
        if ready is not None:
            pieces[i] = pieces[i].replace(body, ready)
        else:
            todo.append(Segment(i, 1, body, ContentKind.DIALOGUE))
    found = translate(todo) if todo else {}
    for seg in todo:
        vi = found.get(seg.region_id, "")
        if not vi:
            return ""
        pieces[seg.region_id] = pieces[seg.region_id].replace(seg.text, vi)
    return "".join(pieces)
