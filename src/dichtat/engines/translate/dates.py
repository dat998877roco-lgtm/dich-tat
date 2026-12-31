"""Năm và ngày tháng trước khi đưa cho bộ dịch.

- Tiếng Nhật ghi năm theo niên hiệu: 昭和60年 là 1985, 令和6年 là 2024. Bản nháp dịch thành "năm
  1960" hay "tháng Tư 1st", Gemma để nguyên "năm Showa 60". `western_years` đổi sẵn sang năm dương.
  Tiếng Trung có 民国34年, tiếng Hàn có 단기 4278년 (đều là 1945), đổi cùng cách.
- Dòng chỉ có ngày tháng ("December 24th", "4월 1일") thì `date_line` viết thẳng "Ngày 24 tháng 12":
  bản nháp ra "Tháng Mười Hai 24th".

Niên hiệu không kèm số năm (昭和の歌, 明治時代) để nguyên cho bộ dịch.

Biết để kiểm lỗi này nhờ Aashay-Git/yumemiru (MIT) nhắc model "昭和60年 is 1985"; bảng tự soạn.
"""

from __future__ import annotations

import re

# Năm đầu của mỗi niên hiệu Nhật từ thời Chiến Quốc (game, phim cổ trang hay dùng) tới nay.
_ERAS = {
    "応仁": 1467, "文明": 1469, "長享": 1487, "延徳": 1489, "明応": 1492, "文亀": 1501,
    "永正": 1504, "大永": 1521, "享禄": 1528, "天文": 1532, "弘治": 1555, "永禄": 1558,
    "元亀": 1570, "天正": 1573, "文禄": 1592, "慶長": 1596, "元和": 1615, "寛永": 1624,
    "正保": 1644, "慶安": 1648, "承応": 1652, "明暦": 1655, "万治": 1658, "寛文": 1661,
    "延宝": 1673, "天和": 1681, "貞享": 1684, "元禄": 1688, "宝永": 1704, "正徳": 1711,
    "享保": 1716, "元文": 1736, "寛保": 1741, "延享": 1744, "寛延": 1748, "宝暦": 1751,
    "明和": 1764, "安永": 1772, "天明": 1781, "寛政": 1789, "享和": 1801, "文化": 1804,
    "文政": 1818, "天保": 1830, "弘化": 1844, "嘉永": 1848, "安政": 1854, "万延": 1860,
    "文久": 1861, "元治": 1864, "慶応": 1865, "明治": 1868, "大正": 1912, "昭和": 1926,
    "平成": 1989, "令和": 2019,
}  # fmt: skip
_STARTS = sorted(_ERAS.values())
_REPUBLIC = 1912  # 民国元年
_SPARE = 12  # giấy tờ in trước còn ghi 平成32年 (2020) dù 平成 dừng ở năm 31

_WIDE = str.maketrans("０１２３４５６７８９", "0123456789")
_HAN = {c: i for i, c in enumerate("〇一二三四五六七八九")} | {"零": 0}
_NUMBER = "(元|[0-9０-９]{1,3}|[〇零一二三四五六七八九十百]{1,5})"
_SCHOOL = "明治|慶応|大正|昭和|文化"  # cũng là tên trường: 慶応3年生 là sinh viên năm ba
_ERA_YEAR = re.compile(
    rf"({'|'.join(_ERAS)}) ?{_NUMBER} ?年"
    # 昭和30年代 là cả mười năm, 昭和5年間, 明治5年目 là khoảng thời gian.
    r"(?!代|間|目|ぶり)"
    # 平成20年（2008年）: người viết đã ghi sẵn năm dương.
    r"(度)?([（(](?:西暦)?[0-9０-９]{4}年?度?[)）])?"
)
_DECADE = re.compile(r"(明治|大正|昭和|平成) ?([1-6１-６][0０]|[二三四五六]?十) ?年代")
_REPUBLIC_YEAR = re.compile(rf"民[国國] ?{_NUMBER} ?年(?![代间間])")

_SPELLED_YEAR = re.compile(  # 二〇二四年: HachimiMT đọc là "hai mươi hai mươi tư"
    r"(?<![〇零一二三四五六七八九十百千0-9])([一二][〇零一二三四五六七八九]{3}) ?年(?![间間])"
)


def _number(text: str) -> int:
    text = text.translate(_WIDE)
    if text == "元":
        return 1
    if text.isdigit():
        return int(text)
    if not set(text) & set("十百"):  # 二〇
        return int("".join(str(_HAN[c]) for c in text))
    total, current = 0, None
    for c in text:
        if c in "十百":
            total += (1 if current is None else current) * (10 if c == "十" else 100)
            current = None
        else:
            current = _HAN[c]
    return total + (current or 0)


def _era_length(start: int) -> int:
    later = [s for s in _STARTS if s > start]
    return (later[0] - start + 1) if later else 200


def western_years(text: str, lang: str) -> str:
    """Đổi năm theo niên hiệu trong câu tiếng Nhật (và 民国 trong tiếng Trung) sang năm dương."""
    if "年" not in text and "단기" not in text:
        return text
    if lang.startswith("zh"):
        text = _SPELLED_YEAR.sub(lambda m: f"{_number(m[1])}年", text)
        return _REPUBLIC_YEAR.sub(lambda m: f"{_REPUBLIC - 1 + _number(m[1])}年", text)
    if lang == "ko":  # 단기 4278년: năm Đàn Quân, phim xưa hay dùng
        return re.sub(r"단기 ?(\d{4})년", lambda m: f"{int(m[1]) - 2333}년", text)
    if lang != "ja" or "西暦" in text and not re.search("[（(]西暦", text):
        return text  # "昭和10年は西暦1935年です": câu đang nói về chính cách ghi năm

    def year(m: re.Match[str]) -> str:
        start, number = _ERAS[m[1]], _number(m[2])
        if not 1 <= number <= _era_length(start) + _SPARE:
            return m[0]
        after = text[m.end() :]
        if number <= 6 and m[1] in _SCHOOL.split("|") and re.match("生(?!まれ|れ)", after):
            return m[0]
        return f"{start - 1 + number}年{m[3] or ''}"

    def decade(m: re.Match[str]) -> str:
        first = _ERAS[m[1]] - 1 + _number(m[2])
        return f"{first}年から{first + 9}年"

    return _ERA_YEAR.sub(year, _DECADE.sub(decade, text))


def plain_years(english: str, source: str) -> str:
    """1867年 là một năm, không phải thập niên: bước dịch sang tiếng Anh hay viết "1867s"."""
    years = re.findall(r"(?<!\d)(\d{4}) ?[年년](?![代대])", source.translate(_WIDE))
    return re.sub(r"\b(\d{4})s\b", lambda m: m[1] if m[1] in years else m[0], english)


_MONTHS = (
    "january february march april may june july august september october november december"
).split()
_MONTH = "|".join([*_MONTHS, *(m[:3] for m in _MONTHS), "sept"])
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_EN_DATES = (
    re.compile(rf"(?P<m>{_MONTH})\.? {_DAY}(?:,? (?P<y>\d{{4}}))?", re.IGNORECASE),
    re.compile(rf"(?:the )?{_DAY} (?:of )?(?P<m>{_MONTH})\.?,?(?: (?P<y>\d{{4}}))?", re.IGNORECASE),
)
_CJK_YEAR = r"(\d{4}|[〇零一二三四五六七八九]{4}) ?[年년]"
_CJK_DATE = re.compile(rf"(?:{_CJK_YEAR} ?)?{_NUMBER} ?[月월] ?{_NUMBER} ?[日号號일]")
_YEAR_ALONE = re.compile(
    rf"(?:西暦|公元|서기)? ?{_CJK_YEAR}|(\d{{1,4}}) ?A\.?D\.?|A\.?D\.? ?(\d{{1,4}})"
)
_BEFORE_CHRIST = re.compile(r"(?:紀元前|公元前|기원전) ?(\d{1,5}) ?[年년]|(\d{1,5}) ?B\.?C\.?E?\.?")


def date_line(text: str, lang: str) -> str | None:
    """Câu tiếng Việt cho dòng chỉ có một ngày tháng (đã bỏ dấu câu hai đầu). None nếu không phải.

    "May 5" đứng riêng luôn là ngày; "May 2005" (chỉ có tháng) để bộ dịch lo."""
    if len(text) > 30 or not re.search(r"\d|[月월年]", text):
        return None
    alone = western_years(text, lang).translate(_WIDE)
    if m := _YEAR_ALONE.fullmatch(alone):
        return f"Năm {_number(m[1] or m[2] or m[3])}"
    if m := _BEFORE_CHRIST.fullmatch(alone):
        return f"Năm {m[1] or m[2]} trước Công nguyên"
    if lang == "en":
        m = next((m for p in _EN_DATES if (m := p.fullmatch(text))), None)
        if m is None:
            return None
        month, day, year = _MONTHS.index(_full(m["m"])) + 1, int(m[_day_group(m)]), m["y"]
    else:
        m = _CJK_DATE.fullmatch(alone)
        if m is None or "元" in (m[2], m[3]):
            return None
        month, day, year = _number(m[2]), _number(m[3]), m[1] and str(_number(m[1]))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"Ngày {day} tháng {month}" + (f" năm {year}" if year else "")


def _full(month: str) -> str:
    return next(m for m in _MONTHS if m.startswith(month.lower()[:3]))


def _day_group(m: re.Match[str]) -> int:
    return next(i for i in range(1, 4) if (m[i] or "").isdigit() and len(m[i]) < 3)
