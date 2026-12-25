"""Câu đang nói dở (nghe giọng): phần chữ nào đã chắc để dịch và hiện ngay, không đợi hết câu.

Bộ nhận giọng nghe lại câu đang nói mỗi giây một lần. Chữ ở đuôi hay đổi ở lần nghe sau, nên chỉ
lấy phần đầu mà hai lần nghe liền nhau giống nhau (LocalAgreement-2 của ufal/whisper_streaming,
MIT, viết lại), rồi lùi về chỗ ngắt được để bản dịch không cụt nghĩa.
"""

from __future__ import annotations

import re

from dichtat.context.unfinished import _EN_AUX, _EN_OPEN, _ZH_OPEN

_EDGE = re.compile(r"\W+")
_STOP = re.compile(r"[、。，,;；:：!！?？.…]$")
# Động từ đứng cuối câu nên nửa câu tiếng Nhật, Hàn chưa có nghĩa: chỉ lấy tới hết một vế.
_JA_CLAUSE = re.compile(
    r"(?:て|から|ので|けど|けれど|たら|なら|れば|ます|ました|ません|です|でした|だった|ない|のに|ながら)$"
)
_KO_CLAUSE = re.compile(r"(?:[고며면서다요죠까]|는데|은데|인데|지만|니까|려고|도록|자마자)$")
_NOT_KO = re.compile(r"(?:에서|그리고|보다|마다)$")  # trợ từ, liên từ trùng đuôi
_CHARS = ("zh", "yue", "ja")
# Ngắn hơn thì chưa đủ nghĩa; dài thêm chừng này mới dịch lại.
_MIN_UNITS = {"zh": 5, "yue": 5, "ja": 6, "ko": 2}
_STEP = {"zh": 3, "yue": 3, "ja": 3, "ko": 1}


def _units(text: str, lang: str | None) -> list[str]:
    return [c for c in text if not c.isspace()] if lang in _CHARS else text.split()


def _bare(unit: str) -> str:
    return _EDGE.sub("", unit).lower()


def same_start(a: list[str], b: list[str]) -> int:
    """Số đơn vị đầu giống nhau, bỏ qua dấu câu và chữ hoa."""
    n = 0
    for x, y in zip(a, b, strict=False):
        if _bare(x) != _bare(y):
            break
        n += 1
    return n


class LiveText:
    def __init__(self) -> None:
        self._last: list[str] | None = None
        self._sent = 0

    def feed(self, text: str, lang: str | None) -> str | None:
        """Chữ vừa nghe được của câu đang nói. Trả về phần đầu nên dịch, None khi chưa có gì mới."""
        units = _units(text, lang)
        same = same_start(self._last, units) if self._last is not None else 0
        self._last = units
        agreed = units[: _cut(units, same, lang)]
        size = sum(1 for u in agreed if _bare(u))
        if size < _MIN_UNITS.get(lang or "", 3) or size - self._sent < _STEP.get(lang or "", 2):
            return None
        self._sent = size
        return ("" if lang in _CHARS else " ").join(agreed).rstrip(" 、。，,;；:：.…")


def _cut(units: list[str], n: int, lang: str | None) -> int:
    """Lùi từ `n` đơn vị đầu về chỗ ngắt được. Dấu câu ở cuối lần nghe là do máy tự đặt nên không
    tin."""

    def stop(i: int) -> bool:  # có dấu câu ngay sau i đơn vị đầu, và sau đó còn chữ
        glued = 0 < i < len(units) and _STOP.search(units[i - 1]) is not None
        return glued or (0 < i < len(units) - 1 and _STOP.fullmatch(units[i]) is not None)

    if lang in ("ja", "ko"):
        size = 4 if lang == "ja" else 1
        clause = _JA_CLAUSE if lang == "ja" else _KO_CLAUSE
        while n and not stop(n):
            tail = _bare("".join(units[max(0, n - size) : n]))
            if clause.search(tail) and not (lang == "ko" and _NOT_KO.search(tail)):
                break
            n -= 1
        return n
    if lang in _CHARS:
        while n and not _bare(units[n - 1]):
            n -= 1
        if n and not stop(n):
            n -= 1  # có thể mới nghe nửa từ: "两个残" của "两个残疾人"
        while n and _ZH_OPEN.search("".join(units[max(0, n - 3) : n])):
            n -= 1
        return n
    while n and _bare(units[n - 1]) in _EN_OPEN | _EN_AUX:
        n -= 1
    return n
