"""Tiếng gọi người nghe trong bản nháp Hàn, Nhật, khi dịch qua tiếng Anh.

Model Hàn-Anh viết "여보" (vợ chồng gọi nhau) và "얘야" (người lớn gọi trẻ) thành cùng một chữ
"Honey", nên sang tiếng Việt vợ gọi chồng là "Con yêu". "동생아" thành "Brother" rồi "Anh trai",
"주인님" thành "Lord" rồi "Chúa ơi", "社長" thành "Mr. President" rồi "Ngài Tổng thống".

Cách sửa: câu gốc có tiếng gọi trong bảng thì đổi chữ gọi trong bản tiếng Anh thành chữ mà model
Anh-Việt hiểu đúng ("Babe" -> "Em yêu", "Sweetie" -> "Con yêu"). Cả câu nhờ vậy đi theo đúng vai,
không chỉ riêng tiếng gọi. Chỉ đụng chữ đứng riêng giữa hai dấu câu, là chỗ của tiếng gọi.
"""

from __future__ import annotations

import re
from typing import NamedTuple

_LOVE = "honey|baby|darling|dear|sweetheart|sweetie"
_CHIEF = r"sir|madam|ma'am|mr\. president|president|boss"
_SHIP = "captain|sir|chief|commander|boss"


class _Title(NamedTuple):
    source: re.Pattern[str]
    english: re.Pattern[str]  # chữ model Hàn-Anh, Nhật-Anh hay viết
    better: str
    wrong: re.Pattern[str] | None = None  # còn sai trong bản tiếng Việt
    right: str = ""


def _title(source: str, english: str, better: str, wrong: str = "", right: str = "") -> _Title:
    return _Title(
        re.compile(source),
        re.compile(rf"(^|[,.!?…\-–—\"“]\s*)(?:my )?(?:{english})(?=\s*(?:[,.!?…\"”]|$))", re.I),
        better,
        re.compile(rf"(?<!\w)(?:{wrong})(?!\w)", re.I) if wrong else None,
        right,
    )


# Chọn chữ tiếng Anh bằng cách thử từng chữ trên phụ đề Hàn thật rồi đếm bản dịch ra gì (vòng 102).
_TITLES: dict[str, tuple[_Title, ...]] = {
    "ko": (
        _title(r"여보(?!세요|게|시)", _LOVE, "Babe"),
        _title(r"(?<![가-힣])(?:얘야|애야|아가(?![가-힣]))", _LOVE, "Sweetie"),
        _title(r"동생아", "brother|sister", "Little brother"),
        _title(r"(?:사장|대표|실장|본부장)님", _CHIEF, "Chief"),
        _title(r"회장님", rf"mr\. chairman|{_CHIEF}", "Chairman"),
        _title(r"(?<![가-힣])대장(?:님|(?![가-힣]))", _SHIP, "Commander"),
        _title(r"주인님", "lord|master|sir", "Master", "sư phụ", "chủ nhân"),
        _title(
            r"(?<![가-힣])대위(?:님|(?![가-힣]))",
            "captain",
            "Captain",
            "(?:thuyền|cơ|hạm|đội) trưởng",
            "đại úy",
        ),
    ),
    "ja": (
        _title(r"ダーリン|ハニー", _LOVE, "Babe"),
        _title(r"弟よ", "brother", "Little brother"),
        _title(r"妹よ", r"(?:little )?sister|sis", "Little sister"),
        _title(r"社長", _CHIEF, "Chief"),
        _title(r"会長", rf"mr\. chairman|{_CHIEF}", "Chairman"),
        _title(r"隊長", _SHIP, "Commander"),
        _title(r"ご主人(?:様|さま)", "lord|master|sir", "Master", "sư phụ", "chủ nhân"),
    ),
}


def _put(better: str, m: re.Match[str]) -> str:
    return m[1] + (better if m.start() == 0 or m[1].strip() not in ("", ",") else better.lower())


def clear_calls(source: str, english: str, lang: str) -> str:
    """Bản tiếng Anh với tiếng gọi viết bằng chữ mà model Anh-Việt dịch đúng vai."""
    found = [t for t in _TITLES.get(lang, ()) if t.source.search(source)]
    if len(found) != 1:  # hai người được gọi trong một câu: không biết chữ nào của ai
        return english
    return found[0].english.sub(lambda m: _put(found[0].better, m), english)


def plain_calls(source: str, text: str, lang: str) -> str:
    """Bản tiếng Việt với tiếng gọi model Anh-Việt không có chữ riêng ("sư phụ" -> "chủ nhân")."""
    for title in _TITLES.get(lang, ()):
        if title.wrong is not None and title.source.search(source):
            text = title.wrong.sub(
                lambda m, right=title.right: (
                    right[0].upper() + right[1:] if m[0][0].isupper() else right
                ),
                text,
            )
    return text
