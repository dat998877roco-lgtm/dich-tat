"""Chuẩn hóa văn bản trước khi so sánh hoặc tạo khóa cache."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """NFKC + gộp khoảng trắng + bỏ khoảng trắng hai đầu.

    NFKC đưa chữ toàn khổ (Ａ, １) về dạng thường, giúp OCR các font game khác nhau
    vẫn ra cùng một khóa. Không đổi hoa/thường vì "Party" và "party" có thể khác nghĩa
    trong giao diện game.
    """
    return _WS.sub(" ", unicodedata.normalize("NFKC", text)).strip()


# Số chú thích kiểu Wikipedia "[1]", "[12]" và dạng OCR đọc nhầm "[l", "[I]".
# Không đụng tới "[E]", "[Space]"... vì game dùng để chỉ phím bấm.
_FOOTNOTE = re.compile(
    r"\[(?:\d{1,3}|[lI|]\d?|\d[lI|]|citation needed)\]?(?=[\s.,;:!?)\]]|$)", re.IGNORECASE
)


_EMPTY_BRACKETS = re.compile(r"\[\s*\]")  # chú thích nhỏ OCR không đọc được số: "[ ]"


def strip_footnotes(text: str) -> str:
    """Bỏ số chú thích trước khi dịch để chúng không bị chép vào bản dịch."""
    out = _EMPTY_BRACKETS.sub("", _FOOTNOTE.sub("", text))
    return re.sub(r"[ \t]{2,}", " ", out).strip() if out != text else text
