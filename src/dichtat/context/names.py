"""Hỏi riêng model trên máy: các câu vừa dịch có tên riêng nào, để nhớ và viết tên thống nhất.

Vì sao hỏi riêng: Gemini có thể tự ghi thêm tên vào `names` ngay trong lượt dịch, nhưng model nhỏ
trên máy (gemma4:e2b) hầu như không làm. Đo 25/12/2026 trên 48 câu Trung, Hàn, Nhật có 12 tên lặp
lại: chỉ 2 tên được nhớ, và "如月" bị viết ba kiểu khác nhau trong bốn câu. Hỏi riêng một lượt cho 8
câu đã dịch thì tìm ra 11 trên 12 tên, cách viết chép đúng từ bản dịch đang hiện. Khi đã nhớ,
model chép đúng tên ở cả 32 câu thử.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

NameLines = Sequence[tuple[str, str]]  # (câu gốc, bản dịch)

NAMES_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "names": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"src": {"type": "string"}, "vi": {"type": "string"}},
                "required": ["src", "vi"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["names"],
    "additionalProperties": False,
}

# Chỉ ghi luật của đúng tiếng nguồn: ghi cả ba thì model đọc tên Nhật theo âm Hán-Việt.
_READING = {
    "zh": "tên người đọc theo âm Hán-Việt (李逍遥 là Lý Tiêu Dao)",
    "ja": "tên người Nhật viết bằng chữ Latinh theo cách đọc tiếng Nhật (田中 là Tanaka, 神崎凛 "
    "là Kanzaki Rin), không dùng âm Hán-Việt",
    "ko": "tên người Hàn viết bằng chữ Latinh (김민준 là Kim Min-jun)",
}

_SYSTEM = """Bạn tìm tên riêng trong lời thoại truyện, game. Mỗi dòng có dạng "câu gốc => bản \
dịch". Liệt kê mọi tên người, địa danh, tên nhóm hay môn phái có trong các câu. src là tên đúng \
như trong câu gốc, không kèm trợ từ hay kính ngữ. vi là cách viết tên đó trong bản dịch: chép \
đúng từ bản dịch tương ứng; nếu các bản dịch viết tên khác nhau thì chọn cách đúng nhất theo quy \
tắc: {reading}. Không ghi từ thường, đại từ, chức danh. Không có tên thì trả names rỗng."""

_HONORIFIC = re.compile("(さん|くん|君|ちゃん|さま|様|先輩|先生|殿|씨|님)$")
_HONORIFIC_VI = re.compile("-(san|kun|chan|sama|senpai|sensei|dono|ssi|nim)$", re.IGNORECASE)
_NAME_SRC = re.compile(
    r"[\u3005\u3040-\u30ff\u3400-\u9fff\uac00-\ud7a3][\u3005\u3040-\u30ff・\s"
    r"\u3400-\u9fff\uac00-\ud7a3]{1,14}"
)
_WORD = re.compile(r"\w+")


def names_lang(text: str, source_lang: str | None) -> str | None:
    """Tiếng nguồn cần hỏi tên (zh, ja, ko), None khi không cần: tên phương Tây giữ nguyên văn."""
    code = (source_lang or "").split("-")[0].lower()
    if code:
        return code if code in _READING else None
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7a3]", text):
        return "ko"
    return "zh" if re.search(r"[\u3400-\u9fff]", text) else None


def build_names_prompt(lang: str) -> str:
    return _SYSTEM.format(reading=_READING[lang])


def build_names_message(lines: NameLines) -> str:
    return json.dumps({"lines": [f"{src} => {vi}" for src, vi in lines]}, ensure_ascii=False)


def _capitalised_inside(vi: str, text: str) -> bool:
    """`vi` có trong `text` và viết hoa vì là tên, không phải chỉ vì đứng đầu câu."""
    for m in re.finditer(re.escape(vi), text):
        words = _WORD.findall(vi)
        if m.start() == 0 or text[: m.start()].rstrip()[-1:] in ".!?…\"“'(:-":
            words = words[1:]  # chữ hoa đầu câu không nói lên gì
        if any(w[0].isupper() for w in words):
            return True
    return False


def trusted_names(proposed: Sequence[tuple[str, str]], history: NameLines) -> list[tuple[str, str]]:
    """Chỉ giữ tên chắc: chữ gốc có trong ít nhất hai câu, và cách viết lấy từ bản dịch của một
    câu có tên đó, viết hoa giữa câu ("sư phụ", "anh" không phải tên riêng)."""
    out: dict[str, str] = {}
    for src, vi in proposed:
        src, vi = _HONORIFIC.sub("", src), _HONORIFIC_VI.sub("", vi)  # "ミオ先輩" => "Mio"
        if not vi or not _NAME_SRC.fullmatch(src):
            continue
        having = [text for line, text in history if src in line]
        if len(having) >= 2 and any(_capitalised_inside(vi, text) for text in having):
            out.setdefault(src, vi)
    return list(out.items())
