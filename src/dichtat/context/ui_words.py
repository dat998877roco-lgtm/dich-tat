"""Chữ giao diện game tiếng Anh đứng một mình (nút, thẻ menu) có cách gọi tiếng Việt cố định.

Model nhỏ chạy trên máy dịch sai các chữ một từ không có ngữ cảnh: laptop 25/12, Master Duel,
gemma4:e2b dịch nút "SHOP" thành "TÔI MUA". App dịch bằng bảng, không gọi model, như tiêu đề
chương (context/headings.py).

Chỉ ghi từ không đổi nghĩa khi đứng một mình làm nút. Chỉ dùng khi cả đoạn đúng bằng từ đó, không
có dấu câu (lời thoại "Help!" không phải nút), ngoài chế độ truyện tranh, và từ điển của hồ sơ game
chưa có từ đó.
"""

from __future__ import annotations

import re

from dichtat.context.headings import cased

UI_WORDS_EN: dict[str, str] = {
    "shop": "cửa hàng",
    "store": "cửa hàng",
    "settings": "cài đặt",
    "options": "tùy chọn",
    "back": "quay lại",
    "cancel": "hủy",
    "confirm": "xác nhận",
    "continue": "tiếp tục",
    "exit": "thoát",
    "quit": "thoát",
    "close": "đóng",
    "skip": "bỏ qua",
    "retry": "thử lại",
    "loading": "đang tải",
    "missions": "nhiệm vụ",
    "quests": "nhiệm vụ",
    "inventory": "túi đồ",
    "friends": "bạn bè",
    "notices": "thông báo",
    "notifications": "thông báo",
    "news": "tin tức",
    "profile": "hồ sơ",
    "new game": "trò chơi mới",
    "start": "bắt đầu",
    "next": "tiếp",
    "deck": "bộ bài",
    "solo": "chơi đơn",
}

_WORDS = re.compile(r"[A-Za-z]+(?: [A-Za-z]+)?")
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
    if source_lang and source_lang.split("-")[0].lower() != "en":
        return None
    s = " ".join(text.split())
    if (bar := _BAR.match(s)) is not None:
        rest = s[bar.end() :]
        if rest.isupper() and rest.lower() in _BAR_NOUNS:
            s = rest
    if not _WORDS.fullmatch(s):
        return None
    word = UI_WORDS_EN.get(s.lower())
    if word is None:
        return None
    if glossary and any(k.strip().lower() == s.lower() for k in glossary):
        return None
    return cased(word, s)
