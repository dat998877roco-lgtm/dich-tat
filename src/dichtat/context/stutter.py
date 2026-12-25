"""Chữ nói lắp trong lời thoại game, truyện tranh tiếng Anh: "W-What are you doing?!".

Model nhỏ để sót chữ cái gốc ("W-Cậu đang làm gì vậy?!") hoặc hiểu sai ("C-Captain!" thành "Thuyền
trưởng C!"). App gửi model câu đã bỏ chỗ lắp, rồi thêm lại vẻ ấp úng theo chữ tiếng Việt: "C-Cậu
đang làm gì vậy?!". Tiếng Nhật ("ま、待って") model dịch ổn, để nguyên.
"""

from __future__ import annotations

import re

# "W-What", "I-I'm", "Th-that", "W-W-What". Chữ sau gạch phải là một từ mở đầu bằng đúng chữ đó, nên
# "T-shirt", "X-ray", "co-op", "re-read" không phải nói lắp.
_STUTTER = re.compile(
    r"(?<![\w'’-])([a-z]|th|sh|ch|wh|ph)(?:-\1)*-(?=\1(?:[a-z]|['’][a-z]|\s+[a-z]))", re.IGNORECASE
)
_OPENING = re.compile(r"\W*")  # ngoặc, nháy, gạch đầu dòng trước từ đầu tiên
_ONSET = re.compile(r"ngh|ng|nh|kh|th|tr|ch|ph|gh|gi(?=\w)|qu|[^\W\d_]", re.IGNORECASE)
_DONE = re.compile(r"(\w+)-\1(?!-)", re.IGNORECASE)  # "Đ-Đừng", "Tôi-tôi": đã nói lắp sẵn
_LEFT_OVER = re.compile(r"(?:[a-z]{1,2}-)+(?=\w)", re.IGNORECASE)


def without_stutter(text: str) -> str:
    """Câu để gửi model. "H-how are you" vẫn viết hoa đầu câu; "A-A battery" không phải nói lắp."""
    out: list[str] = []
    pos = 0
    for m in _STUTTER.finditer(text):
        if text.startswith("A ", m.end()) and m[1] == "A":
            continue
        follow = text[m.end()]
        out += [text[pos : m.start()], follow.upper() if m[0][0].isupper() else follow]
        pos = m.end() + 1
    return "".join(out) + text[pos:]


def _starts_with_stutter(text: str) -> bool:
    opening = _OPENING.match(text)
    return _STUTTER.match(text, opening.end() if opening else 0) is not None


def stutter_in_vietnamese(source: str, translated: str) -> str:
    """Bản dịch tiếng Việt nói lắp ở đầu câu nếu câu gốc nói lắp ở đầu câu. Bản dịch cũ trong bộ
    nhớ còn sót chữ cái gốc ("W-Cậu") thì thay luôn."""
    if not translated or not _starts_with_stutter(source):
        return translated
    at = _OPENING.match(translated).end()  # type: ignore[union-attr]
    head, body = translated[:at], translated[at:]
    if _DONE.match(body):
        return translated
    left = _LEFT_OVER.match(body)
    if left is not None:
        body = body[left.end() :]
    onset = _ONSET.match(body)
    if onset is None:
        return translated
    first = onset[0]
    if left is not None and left[0][:1].isupper():
        body = body[0].upper() + body[1:]
        first = first[0].upper() + first[1:]
    return f"{head}{first}-{body}"
