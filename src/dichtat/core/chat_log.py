"""Nhận ra khung chat trong game để mỗi tin nhắn là một đoạn riêng.

Tin của nhiều người nằm sát nhau, thẳng lề, cùng cỡ, thường không có dấu câu: y hệt một đoạn văn
ngắt dòng. Gom chung thì cả khung chat thành một câu dài, và phải dịch lại mỗi khi có tin mới.
Dấu hiệu là đầu dòng: "[Team] Kira:", "[21:05] Kira:", "<Kira>", "Kira:". Từ hai dòng thẳng lề có
đầu như vậy trở lên mới coi là khung chat.

Tin dài bị ngắt xuống dòng thì dòng dưới không có tên và dòng trên đã gần đầy khung. Ý tưởng so với
dòng rộng nhất và coi dòng không tên là phần tiếp: fatazity/regnum-translator, n1kirey/squadlingo
(đều MIT); mã viết riêng.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from dichtat.core.models import OcrLine
from dichtat.core.page_layout import text_units

_TIME = r"[\[(【]?\d{1,2}[:：.]\d{2}(?:[:：.]\d{2})?[\])】]?"
# Bộ đọc chữ hay bỏ sót ngoặc mở ở sát mép: "World] Kira:".
_TAG = r"(?:\[[^\[\]]{1,24}\]|【[^【】]{1,16}】|［[^［］]{1,16}］|\w{1,16}[\]】］])"
# Tên người chơi: không có dấu câu, tối đa ba từ. Dấu hai chấm nửa cỡ mà sau đó là số hay "//" thì
# là giờ, địa chỉ trang web.
_LETTER = r"[^\s:：,.!?。、！？，\"“”「」\[\]<>]"
_NAME = rf"{_LETTER}{{1,20}}(?:\s{_LETTER}{{1,16}}){{0,2}}"
_COLON = r"\s?(?:：|:(?!\d|//))"
# Đầu tin có kênh, giờ hay ngoặc quanh tên; nhóm `head` là phần không phải lời nhắn.
_MARKED = re.compile(
    rf"\s*(?P<head>(?:{_TIME}\s*)?(?:{_TAG}\s*)+(?:{_NAME}{_COLON}|{_COLON})?"
    rf"|{_TIME}\s*(?:{_NAME}{_COLON})?"
    rf"|\([^()]{{1,16}}\)\s*{_NAME}{_COLON}"  # "(All) Kira:"; chỉ có ngoặc tròn thì là câu văn
    rf"|(?:{_TIME}\s*)?(?:{_TAG}\s*)*<[^<>]{{1,24}}>{_COLON}?)\s*\S"
)
_NAMED = re.compile(rf"\s*(?P<head>{_NAME}{_COLON})\s*\S")

_ALIGN = 0.5  # lề trái lệch nhau tối đa chừng này lần chiều cao dòng
# Khung của dòng mở đầu bằng "一" được bộ đọc nới sang trái gần một chữ (engines/ocr/rapid_ocr.py).
_OUTDENT = 1.0
_INDENT = 6.0  # dòng dưới của một tin có thể thụt vào tới chừng này lần chiều cao dòng
_REACH = 8.0  # hai đầu tin cách nhau quá chừng này lần chiều cao dòng thì là hai khung khác nhau
# Dòng dưới của một tin cách dòng trên tối đa chừng này lần chiều cao dòng. Rộng hơn mức chung vì
# khung ôm sát chữ của dòng ngắn ("up", "runs out") thấp hơn hẳn; đã có tên người gửi chặn phía sau.
_GAP = 1.3
_SPARE = 1.0  # chỗ trống phải dư thêm chừng này chữ mới chắc từ sau còn vừa dòng trên


def message_head(text: str) -> str | None:
    """Phần đầu tin (kênh, giờ, tên) của một dòng chat; None nếu dòng không có."""
    found = _MARKED.match(text) or _NAMED.match(text)
    return found.group("head") if found else None


def _first_word(text: str) -> str:
    """Phần không bị ngắt ở đầu dòng: một từ, với chữ Hán, Kana là hai chữ."""
    word = text.split(maxsplit=1)[0]
    return word[:2] if any("\u3040" <= ch <= "\u9fff" for ch in word[:2]) else word


@dataclass(frozen=True, slots=True)
class _Column:
    left: int
    top: int
    bottom: int
    right: int  # mép phải của dòng rộng nhất


class ChatLog:
    """Các dòng mở đầu tin nhắn trong một lần quét."""

    def __init__(self, lines: Sequence[OcrLine]) -> None:
        self._heads: dict[int, _Column] = {}  # id của dòng mở đầu tin -> khung chat
        heads = [ln for ln in lines if message_head(ln.text)]
        while heads:
            first = heads.pop(0)
            column = [first]
            for ln in list(heads):
                h = min(ln.rect.h, column[-1].rect.h)
                near = ln.rect.y - column[-1].rect.bottom <= _REACH * h
                if near and abs(ln.rect.x - first.rect.x) <= _ALIGN * h:
                    column.append(ln)
                    heads.remove(ln)
            if len(column) >= 2:
                self._add(column, lines)

    def _add(self, column: list[OcrLine], lines: Sequence[OcrLine]) -> None:
        left, h = column[0].rect.x, column[0].rect.h
        top, bottom = column[0].rect.y, column[-1].rect.bottom + round(_REACH * h)
        right = max(
            ln.rect.right
            for ln in lines
            if -_ALIGN * h <= ln.rect.x - left <= _INDENT * h and top <= ln.rect.y <= bottom
        )
        for ln in column:
            self._heads[id(ln)] = _Column(left, top, bottom, right)

    def opens(self, line: OcrLine) -> bool:
        """`line` mở đầu một tin nhắn trong khung chat."""
        return id(line) in self._heads

    def goes_on(self, block: Sequence[OcrLine], line: OcrLine) -> bool | None:
        """`line` có nối tiếp tin nhắn `block` không; None khi `block` không phải tin nhắn."""
        column = self._heads.get(id(block[0]))
        if column is None:
            return None
        prev, h = block[-1], max(1, block[0].rect.h)
        if not -_OUTDENT * h <= line.rect.x - column.left <= _INDENT * h:
            return False
        if line.rect.y - prev.rect.bottom > _GAP * h:
            return False
        units = text_units(prev.text.strip())
        size = prev.rect.w / max(1.0, units)
        room = column.right - prev.rect.right
        # Từ đầu của dòng dưới còn vừa dòng trên: game không ngắt ở đó, đây là dòng khác
        # (thông báo của hệ thống, tin bị che mất tên).
        return room < (text_units(_first_word(line.text)) + 0.5 + _SPARE) * size
