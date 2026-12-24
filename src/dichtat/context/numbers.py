"""Mẫu câu theo con số: câu chỉ khác con số thì dùng lại bản dịch cũ, không gọi model.

Giao diện game đầy chữ có số chạy liên tục ("Gold 3,450", "HP 120/150", "Time 00:45"). Mỗi lần số
đổi, OCR ra một câu mới và trước đây phải gọi model dịch lại. Ý tưởng lưu mẫu ("Gold {0}") học
từ OverSub (chỉ ý tưởng, không lấy mã).

Chỉ lưu mẫu khi bản dịch chứa đủ đúng các con số của chữ gốc (so theo chữ số), để biết chắc mỗi
chỗ trống ứng với con số nào.
"""

from __future__ import annotations

import re

from dichtat.context.normalize import loose_key

_NUM = re.compile(r"\d+(?:[.,:/]\d+)*")
_MARK = re.compile("\ue000(\\d+)(s?)\ue001")
_SWAP = str.maketrans({",": ".", ".": ","})
MIN_LETTERS = 2  # mẫu phải còn ít nhất chừng này chữ cái ngoài con số


def numbers(text: str) -> list[str]:
    return _NUM.findall(text)


def template_key(text: str) -> str | None:
    """Khóa so sánh của mẫu: mọi con số thành "0". None nếu chữ không có số hoặc quá ít chữ."""
    if not _NUM.search(text):
        return None
    key = loose_key(_NUM.sub("0", text), fold_case=False)
    if sum(ch.isalpha() for ch in key) < MIN_LETTERS:
        return None
    return key


def _digits(s: str) -> str:
    return "".join(ch for ch in s if ch.isdigit())


def make_template(source: str, translation: str) -> str | None:
    """Bản dịch có chỗ trống thay cho con số, hoặc None nếu không ghép được chắc chắn.

    Mỗi con số trong bản dịch phải ứng với đúng một con số của chữ gốc có cùng chữ số (theo thứ
    tự gặp), và mọi con số của chữ gốc đều phải có mặt. Model đổi "3,450" thành "3.450" (cách
    viết số của tiếng Việt) thì ghi nhớ để đổi dấu cho số mới.
    """
    src = numbers(source)
    if not src:
        return None
    used = [False] * len(src)
    out: list[str] = []
    pos = 0
    for m in _NUM.finditer(translation):
        form = m.group(0)
        j = next(
            (k for k, s in enumerate(src) if not used[k] and _digits(s) == _digits(form)),
            None,
        )
        if j is None:
            return None
        used[j] = True
        swap = form != src[j] and form == src[j].translate(_SWAP)
        if form != src[j] and not swap:
            return None  # cùng chữ số mà cách viết lạ: không đoán
        out.append(translation[pos : m.start()])
        out.append(f"\ue000{j}{'s' if swap else ''}\ue001")
        pos = m.end()
    if not all(used):
        return None
    out.append(translation[pos:])
    return "".join(out)


def fill_template(template: str, source: str) -> str | None:
    """Điền con số của `source` vào mẫu. None nếu số lượng con số không khớp."""
    src = numbers(source)
    marks = [int(m.group(1)) for m in _MARK.finditer(template)]
    if not marks or max(marks) >= len(src):
        return None

    def put(m: re.Match[str]) -> str:
        value = src[int(m.group(1))]
        return value.translate(_SWAP) if m.group(2) else value

    return _MARK.sub(put, template)
