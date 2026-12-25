"""Câu ngắn mà nghĩa tùy vào câu ngay trước: "Right." sau "Rẽ trái hay phải?" là "Phải", sau một lời
nhắc là "Ừ"; "I did." sau "Bạn mang thuốc chưa?" là "Tôi mang rồi", không phải "Tôi đã làm".

Model nhỏ trên máy gần như bỏ qua các câu trước khi chúng chỉ nằm trong recent_context. Gửi câu
trước cùng lô cho dịch lại (rồi bỏ bản dịch đó, engines/translate/ollama.py) thì model hiểu đúng
hơn. Ghi câu trước vào chính đoạn cần dịch thì nhanh hơn nhưng có lúc model chép câu trước vào bản
dịch. Bài thử đầu tiên lấy từ xumengzhi/screen-translate (MIT): cùng một câu đáp, hai câu trước khác
nhau.
"""

from __future__ import annotations

import re

MAX_WORDS = 4
MAX_CJK = 8
MAX_BEFORE = 80  # câu trước dài hơn thì chỉ lấy câu cuối, đỡ mất thời gian dịch lại

_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3]")
_SENTENCES = re.compile(r"(?<=[.!?…])\s+|(?<=[。！？])")


def is_short_reply(text: str) -> bool:
    letters = len(_CJK.findall(text))
    if letters:
        return letters <= MAX_CJK
    return 0 < len(re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)*", text)) <= MAX_WORDS


def line_before(text: str, previous: str) -> str:
    """Phần của `previous` cần gửi kèm để hiểu `text`; rỗng nếu không cần."""
    previous = " ".join(previous.split())
    if not previous or not is_short_reply(text) or previous == " ".join(text.split()):
        return ""
    if len(previous) > MAX_BEFORE:
        previous = [s for s in _SENTENCES.split(previous) if s.strip()][-1].strip()
    return previous if len(previous) <= MAX_BEFORE else ""
