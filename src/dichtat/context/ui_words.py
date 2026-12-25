"""Chữ giao diện game đứng một mình (nút, thẻ menu) có cách gọi tiếng Việt cố định.

Model nhỏ chạy trên máy dịch sai các chữ một từ không có ngữ cảnh: laptop 25/12, Master Duel,
gemma4:e2b dịch nút "SHOP" thành "TÔI MUA". App dịch bằng bảng, không gọi model, như tiêu đề
chương (context/headings.py). Bản dịch nháp cũng vậy: "Save" ra "Tiết kiệm", ロード ra "Đường".

Chỉ ghi từ không đổi nghĩa khi đứng một mình làm nút. Chỉ dùng khi cả đoạn đúng bằng từ đó, không
có dấu câu (lời thoại "Help!" không phải nút), ngoài chế độ truyện tranh, và từ điển của hồ sơ game
chưa có từ đó.
"""

from __future__ import annotations

import re

from dichtat.context.headings import cased
from dichtat.context.ui_words_table import TABLE


def _read(table: str) -> dict[str, str]:
    words: dict[str, str] = {}
    for line in table.splitlines():
        vi, *languages = (cell.strip() for cell in line.split(" | "))
        for cell in languages:
            words |= {w.strip(): vi for w in cell.split(";") if w.strip() not in ("", "-")}
    return words


UI_WORDS = _read(TABLE)  # chữ gốc (tiếng Anh viết thường) -> tiếng Việt
_LANGS = ("en", "ja", "ko", "zh")
_WAITING = re.compile(r"\s*(?:\.{2,}|…+|・{2,})$")  # "Loading...", "ロード中…"
# Vạch màu cạnh nút bị OCR đọc thành "I", "|", "l": laptop 25/12, Master Duel, "I SHOP" ->
# "Tôi mua sắm", "I DECK" -> "Bộ bài của tôi". Chỉ bỏ trước tên mục viết hoa (danh từ): "I QUIT"
# có thể là lời thoại "Tôi bỏ cuộc".
_BAR = re.compile(r"[|Il1]\s*(?=[A-Z])")
_BAR_NOUNS = frozenset(
    "shop store settings options missions quests inventory friends notices notifications news "
    "profile deck solo".split()
)


def ui_word_translation(
    text: str,
    source_lang: str | None,
    target_lang: str = "vi",
    glossary: dict[str, str] | None = None,
) -> str | None:
    """Bản dịch của một chữ giao diện đứng một mình, hoặc None."""
    if not target_lang.lower().startswith("vi"):
        return None
    if source_lang and source_lang.split("-")[0].lower() not in _LANGS:
        return None
    s = " ".join(text.split())
    if (bar := _BAR.match(s)) is not None:
        rest = s[bar.end() :]
        if rest.isupper() and rest.lower() in _BAR_NOUNS:
            s = rest
    word = UI_WORDS.get(s.lower())
    if word is None and (dots := _WAITING.search(s)) is not None:
        s = s[: dots.start()]
        word = UI_WORDS.get(s.lower())
        if word is None or not word.startswith("đang "):
            return None  # "Attack..." có thể là lời thoại bỏ lửng
        word += "..."
    if word is None:
        return None
    if glossary and any(k.strip().lower() == s.lower() for k in glossary):
        return None
    return cased(word, s) if s.isascii() else word[:1].upper() + word[1:]
