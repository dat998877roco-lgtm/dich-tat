"""Bản dịch nháp giữ đúng số lớn: 2億ドル là 200 triệu đô la.

Tiếng Trung, Nhật, Hàn đếm theo vạn (万, 만) và ức (億, 억). Bộ dịch nhanh đi qua tiếng Anh hay
đổi sai hàng: "2億ドル" thành "2 tỷ đô la", "5만 달러" thành "5.000 đô la". Vì vậy tự đổi con số,
đưa cho model một số hai chữ số (nó chép nguyên), dịch xong thay lại bằng số thật viết kiểu
Việt Nam.

Chỉ đụng tới số có 万, 億, 만, 억 và chắc chắn là số: bỏ qua 数百万 (hàng triệu), 百万長者
(triệu phú), 千万 trong tiếng Trung (nhất định), 만 đứng trong từ thường.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from decimal import Decimal

_WIDE_DIGITS = str.maketrans("０１２３４５６７８９．，", "0123456789.,")
_ONES = {c: i for i, c in enumerate("零一二三四五六七八九")} | {"〇": 0, "两": 2, "兩": 2}
_ONES |= {c: i for i, c in enumerate("영일이삼사오육칠팔구")}
_TENS = {"十": 10, "百": 100, "千": 1000, "십": 10, "백": 100, "천": 1000}
_BIG = {
    "万": 10**4, "萬": 10**4, "만": 10**4, "億": 10**8, "亿": 10**8, "억": 10**8,
    "兆": 10**12, "조": 10**12,
}  # fmt: skip

_DIGITS = r"[0-9０-９](?:[,，]?[0-9０-９]|[ \u00a0](?=[0-9]{3}(?![0-9])))*(?:[.．][0-9０-９]+)?"
_HAN = "[〇零一二三四五六七八九两兩十百千]"
_K1 = "[일이삼사오육칠팔구]"
# "이천오백", "십이": chữ số đứng trước hàng; tránh nhận "구구만", "이구만" là số.
_KOR = f"(?=[일이삼사오육칠팔구십백천])(?:{_K1}?천)?(?:{_K1}?백)?(?:{_K1}?십)?{_K1}?"
_CJK_PART = rf"(?:(?:{_DIGITS}[百千])*{_DIGITS}[百千]?|{_HAN}+)(?:[万萬][億亿]|[万萬億亿兆])"
_KOR_PART = rf"(?:(?:{_DIGITS} ?[백천] ?)*{_DIGITS} ?[십백천]? ?[만억조]|{_KOR}[만억])"
_LARGE = re.compile(
    r"(?<![0-9０-９][.,，])"
    rf"(?<![0-9０-９〇零一二三四五六七八九两兩十百千數数几幾何余餘]){_CJK_PART}(?:{_CJK_PART})*"
    rf"(?:{_HAN}*[十百千]{_HAN}*|[0-9０-９][0-9０-９,，]*千?|[一二三四五六七八九])?"
    r"(?![0-9０-９万萬億亿兆])"
    rf"|(?<![0-9０-９][.,])(?<![0-9０-９가-힣]){_KOR_PART}(?: ?{_KOR_PART})*"
    r"(?: ?(?:[0-9]+ ?천|[0-9]{1,4}|[일이삼사오육칠팔구]?천))?(?![0-9만억])"
)
# Đứng sau số thì đó là một từ khác: triệu phú, một phần vạn, Vạn Lý Trường Thành.
_NOT_AFTER = re.compile(
    "[長长富分里物能事一別别不要]|火急|大山|장자|에(?! )|에 (?:하나|말씀)|의 말씀|다행|분의"
)
_LOOSE_AFTER = re.compile("[長长富分]|장자| ?분의")
# Chỉ là số khi có đơn vị theo sau: 오만 원 là 50.000 won, 오만 đứng riêng là "kiêu ngạo"; 2조 là
# "điều 2" hay "2 nghìn tỷ"; 千万 trong tiếng Trung còn là "nhất định".
_DOUBTFUL = re.compile("千[万萬]|천만|[일이삼사오육칠팔구][만억]|[0-9]+ ?조(?: ?[0-9]+)?")
_COUNTED = re.compile(
    "[元円美欧歐英港人名吨噸ドユ]| ?(?:달러|원|불(?!손)|명|개|톤|마리|엔|파운드|유로|위안|배|번|표)"
)
# "以百万美元计", "(百万美元)": đơn vị ghi ở đầu bảng, không phải một triệu.
_TABLE_UNIT = re.compile("[以位(（千]$|[수몇십백천] $")
# "150-200万", "二、三万", "5에서 6만": hàng vạn tính cho cả hai số, để model tự dịch.
# "3분의 1만": chỉ một phần ba.
_NUMERAL = "0-9０-９.．,，一二三四五六七八九十百千일이삼사오육칠팔구십백천"
_RANGE = re.compile(
    rf"(?<![{_NUMERAL}万萬億亿兆만억조])[{_NUMERAL}]+"
    "(?: ?[-–~～〜、至到] ?|에서 ?|から)$|분의 ?$"
)

STAND_INS = (37, 43, 59, 67, 83, 47, 73, 89)
_UNITS = "không một hai ba bốn năm sáu bảy tám chín".split()

Used = list[tuple[int, str]]  # (số thay tạm, số thật viết kiểu Việt Nam)


def value(text: str) -> int | None:
    """Giá trị của "2億5000万", "三十万", "5만 3천". None nếu không đọc được."""
    text = re.sub("[, ，\u00a0]", "", text.translate(_WIDE_DIGITS))
    text = re.sub("[万萬][億亿]", "兆", text)
    if short := re.fullmatch("(.*([万萬億亿]))([一二三四五六七八九1-9])", text):
        # Nói tắt: 两万七 là hai vạn bảy (27.000), không phải 20.007.
        head = value(short[1])
        return (
            None
            if head is None
            else head + int(_ONES.get(short[3], short[3])) * _BIG[short[2]] // 10
        )
    if short := re.fullmatch("(.*억)([1-9일이삼사오육칠팔구])천", text):
        text = f"{short[1]}{short[2]}천만"  # 1억 5천 là 150 triệu
    total = section = Decimal(0)
    current: Decimal | None = None
    for part in re.findall(r"[0-9]+(?:\.[0-9]+)?|.", text):
        if part[0].isdigit() and part.isascii():
            current = Decimal(part)
        elif part in _ONES:
            current = Decimal(_ONES[part]) if current is None else current * 10 + _ONES[part]
        elif part in _TENS:
            section += (1 if current is None else current) * _TENS[part]
            current = None
        elif part in _BIG:
            total += ((section + (current or 0)) or 1) * _BIG[part]
            section, current = Decimal(0), None
        else:
            return None
    total += section + (current or 0)
    return int(total) if total == int(total) else None


def vietnamese(number: int) -> str:
    """200000000 là "200 triệu", 1500000000 là "1,5 tỷ", 50000 là "50.000"."""
    for size, name in ((10**9, "tỷ"), (10**6, "triệu")):
        if number >= size and number * 1000 % size == 0:
            whole, rest = divmod(number * 1000 // size, 1000)
            tail = f",{rest:03d}".rstrip("0") if rest else ""
            return f"{whole:,}".replace(",", ".") + f"{tail} {name}"
    return f"{number:,}".replace(",", ".")


def mask_digits(text: str) -> tuple[str, Used]:
    """Như `mask`, chỉ với số viết bằng chữ số (3.54亿). HachimiMT dịch 五万 thành "năm vạn" vốn
    đã đúng và hợp văn truyện, chỉ số viết bằng chữ số là hay sai hàng."""
    return mask(text, written=False)


def mask(text: str, written: bool = True) -> tuple[str, Used]:
    """Thay các số lớn trong `text` bằng số hai chữ số. `written`: cả số viết bằng chữ (五万)."""
    if not any(ch in _BIG for ch in text):
        return text, []
    plain = text.translate(_WIDE_DIGITS)
    free = [n for n in STAND_INS if str(n) not in plain]
    used: Used = []

    def swap(m: re.Match[str]) -> str:
        found = m.group()
        after = text[m.end() : m.end() + 5]
        exact = found[0].isdigit()  # viết bằng chữ số thì chắc là số hơn
        if not exact and (not written or "千百" in found or "천백" in found):
            return found  # 千百万人 là hàng triệu người
        if (_LOOSE_AFTER if exact else _NOT_AFTER).match(after):
            return found
        if _DOUBTFUL.fullmatch(found) and not _COUNTED.match(after):
            return found
        if not exact and _TABLE_UNIT.search(text[: m.start()]):
            return found
        if _RANGE.search(text[: m.start()]):
            return found
        number = value(found)
        if number is None or number < 10**4 or len(used) == len(free):
            return found
        used.append((free[len(used)], vietnamese(number)))
        # Sau số có chữ Latin hay số khác thì chừa khoảng trắng.
        return str(used[-1][0]) + (" " if after[:1].isascii() and after[:1].isalnum() else "")

    return _LARGE.sub(swap, text), used


def convert(text: str, names: Iterable[str] = ()) -> str:
    """Viết sẵn số lớn kiểu Việt Nam trong câu gốc: "6.37亿美元" thành "637 triệu美元". Dành cho
    model ngôn ngữ: nó chép số đã đổi, còn tự đổi thì hay sai hàng. Câu có tên trong `names` mang
    chữ 万, 億 (十万大山) thì để nguyên cho khớp bảng tên."""
    if any(n in text and any(ch in _BIG for ch in n) for n in names):
        return text
    masked, used = mask(text)
    for stand_in, number in used:
        masked = re.sub(rf"(?<![0-9]){stand_in}(?![0-9])", number, masked, count=1)
    return masked


def _spelled(number: int) -> str:
    tens, ones = divmod(number, 10)
    last = {1: "mốt", 4: "(?:tư|bốn)", 5: "lăm"}.get(ones, _UNITS[ones])
    return f"{_UNITS[tens]} mươi {last}"


def unmask(text: str, used: Used) -> str | None:
    """Trả số thật về bản dịch. None khi model làm mất hay đổi một con số."""
    for stand_in, number in used:
        finder = re.compile(
            rf"(?<![0-9.,])(?:{stand_in}|{_spelled(stand_in)})(?![0-9]|[.,][0-9]"
            r"|\s+(?:nghìn|ngàn|triệu|tỷ|vạn|trăm)\b)",
            re.IGNORECASE,
        )
        text, count = finder.subn(number, text)
        text = re.sub(rf"({re.escape(number)})(?=[^\W\d_])", r"\1 ", text)  # "37yen"
        if count != 1:
            return None
    return text
