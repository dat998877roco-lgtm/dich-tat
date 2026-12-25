"""Tiêu đề chương, phần, tập: dịch bằng luật, không gửi model.

Model nhỏ hay đọc sai số La Mã: laptop 24/12 (Ollama gemma4:e2b) dịch "CHAPTER LIII." thành
"CHƯƠNG XIII." rồi ghi vào bộ nhớ dịch, lần nào cũng hiện sai. Tiêu đề chỉ gồm từ khoá và con
số thì đổi từ khoá sang tiếng Việt, giữ nguyên con số như chữ gốc (số chữ tiếng Anh, số Hán thì
đổi ra số Ả Rập). Tiêu đề có thêm tên chương ("Chapter 3: The Ball") vẫn để model dịch.
"""

from __future__ import annotations

import re

# Từ khoá tiếng Anh -> tiếng Việt (viết thường, hàm _cased đổi theo kiểu chữ gốc).
_EN_NUMBERED = {
    "chapter": "chương",
    "chap": "chương",
    "ch": "chương",
    "part": "phần",
    "book": "quyển",
    "volume": "tập",
    "vol": "tập",
    "episode": "tập",
    "ep": "tập",
    "act": "hồi",
    "scene": "cảnh",
    "section": "mục",
    "stage": "màn",
    "round": "vòng",
}
_EN_ALONE = {
    "prologue": "mở đầu",
    "epilogue": "kết",
    "preface": "lời nói đầu",
    "foreword": "lời nói đầu",
    "contents": "mục lục",
    "table of contents": "mục lục",
    "introduction": "giới thiệu",
    "appendix": "phụ lục",
    "the end": "hết",
    "afterword": "lời bạt",
}
_ROMAN = re.compile(r"(?=[MDCLXVI])M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})")
_ONES = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_EN = re.compile(
    r"(?P<kw>[A-Za-z]+)(?P<dot>\.?)\s+(?P<num>[A-Za-z0-9]+(?:-[A-Za-z]+)?)(?P<tail>\s*[.:]?)"
)

# Trung, Nhật: 第五十三章, 第3話. Hàn: 제3장, 3화.
_CJK_UNIT = {
    "章": "Chương",
    "话": "Chương",
    "話": "Chương",
    "回": "Hồi",
    "节": "Tiết",
    "節": "Tiết",
    "卷": "Quyển",
    "巻": "Quyển",
    "部": "Phần",
    "集": "Tập",
    "幕": "Màn",
}
_KO_UNIT = {"장": "Chương", "화": "Chương", "권": "Quyển", "부": "Phần", "편": "Phần"}
_CJK_DIGIT = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "兩": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CJK_MULT = {"十": 10, "百": 100, "千": 1000}
_CJK = re.compile(
    r"第\s*(?P<num>[0-9０-９零〇一二两兩三四五六七八九十百千]+)\s*(?P<unit>[章话話回节節卷巻部集幕])"
)
# "장", "권", "부" còn là lượng từ (3장 = 3 lá bài, 2권 = 2 cuốn): chỉ nhận khi có "제" đứng trước.
# "화" (tập/chương truyện) thì nhận cả khi đứng một mình: "15화".
_KO = re.compile(r"제\s*(?P<num>[0-9０-９]+)\s*(?P<unit>[장화권부편])|(?P<num2>[0-9０-９]+)\s*화")
_FULLWIDTH = str.maketrans("０１２３４５６７８９", "0123456789")
MAX_NUMBER = 9999


def _cased(word: str, like: str) -> str:
    """Viết từ tiếng Việt theo kiểu chữ của từ gốc: CHAPTER -> CHƯƠNG, Chapter -> Chương."""
    letters = [ch for ch in like if ch.isalpha()]
    if letters and all(ch.isupper() for ch in letters) and len(letters) > 1:
        return word.upper()
    if letters and letters[0].isupper():
        return word[:1].upper() + word[1:]
    return word


def _english_number(word: str) -> int | None:
    """ "twenty-one" -> 21, "Seven" -> 7; None nếu không phải số chữ tiếng Anh tới 99."""
    w = word.lower()
    if w in _ONES:
        return _ONES[w]
    if w in _TENS:
        return _TENS[w]
    head, _, tail = w.partition("-")
    if head in _TENS and tail in _ONES and _ONES[tail] < 10:
        return _TENS[head] + _ONES[tail]
    return None


def _english_numeral(num: str) -> str | None:
    """Con số hiển thị: số Ả Rập và số La Mã giữ nguyên, số chữ tiếng Anh đổi ra số Ả Rập."""
    if num.isdigit():
        return num if 0 < int(num) <= MAX_NUMBER else None
    if _ROMAN.fullmatch(num.upper()) and (num.isupper() or num.islower()):
        return num
    value = _english_number(num)
    return None if value is None else str(value)


def cjk_number(text: str) -> int | None:
    """Số Hán ("五十三", "一百零五", "十二") hoặc chữ số (cả toàn khổ) -> int."""
    text = text.translate(_FULLWIDTH)
    if text.isdigit():
        return int(text)
    if not text or any(ch not in _CJK_DIGIT and ch not in _CJK_MULT for ch in text):
        return None
    if not any(ch in _CJK_MULT for ch in text):
        # Viết từng chữ số như năm: "二〇二四" = 2024, "五三" = 53.
        value = 0
        for ch in text:
            value = value * 10 + _CJK_DIGIT[ch]
        return value
    total, digit = 0, None
    for ch in text:
        if ch in _CJK_MULT:
            total += (1 if digit is None else digit) * _CJK_MULT[ch]
            digit = None
        elif _CJK_DIGIT[ch] == 0:
            digit = None  # "一百零五": 零 chỉ giữ chỗ hàng chục trống
        elif digit is not None:
            return None  # "百二三": hai chữ số liền nhau giữa cách viết có hàng
        else:
            digit = _CJK_DIGIT[ch]
    return total + (digit or 0)


def is_chapter_heading(text: str) -> bool:
    """Dòng chỉ là tiêu đề chương/phần ("CHAPTER III.", "第十二章"): luật dịch nhận ra nó."""
    return heading_translation(text, "vi") is not None


def heading_translation(text: str, target_lang: str = "vi") -> str | None:
    """Bản dịch tiếng Việt của một tiêu đề chương/phần chỉ gồm từ khoá và con số, hoặc None."""
    if not target_lang.lower().startswith("vi"):
        return None
    s = " ".join(text.split())
    if not s or len(s) > 40:
        return None
    alone = _EN_ALONE.get(s.rstrip(".:").lower())
    if alone is not None:
        return _cased(alone, s) + s[len(s.rstrip(".:")) :]
    m = _EN.fullmatch(s)
    if m is not None:
        word = _EN_NUMBERED.get(m["kw"].lower())
        short = m["kw"].lower() in ("chap", "ch", "vol", "ep")
        if word is not None and (m["dot"] == "" or short):
            numeral = _english_numeral(m["num"])
            if numeral is not None:
                return f"{_cased(word, m['kw'])} {numeral}{m['tail'].strip()}"
        return None
    m = _CJK.fullmatch(s)
    if m is not None:
        value = cjk_number(m["num"])
        if value is not None and 0 < value <= MAX_NUMBER:
            return f"{_CJK_UNIT[m['unit']]} {value}"
        return None
    m = _KO.fullmatch(s)
    if m is not None:
        num, unit = (m["num"], m["unit"]) if m["num"] else (m["num2"], "화")
        value = int(num.translate(_FULLWIDTH))
        if 0 < value <= MAX_NUMBER:
            return f"{_KO_UNIT[unit]} {value}"
    return None
