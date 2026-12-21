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
