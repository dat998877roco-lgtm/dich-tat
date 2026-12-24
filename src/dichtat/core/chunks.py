"""Tách câu và chia đoạn văn dài thành từng nhóm câu để dịch dần.

Đọc trang web, một đoạn văn liền có thể dài 1.500-2.100 ký tự. Gửi cả đoạn cho model chạy trên
máy (Ollama gemma4:e2b, khoảng 100-140 ký tự/giây) thì mất 13-18 giây mới hiện được gì, và lượt
gọi đó chặn mọi đoạn khác (đo trên laptop 24/12/2026). Chia đoạn thành nhóm câu khoảng 300 ký tự
thì phần đầu hiện sau vài giây, phần sau thay dần.
"""

from __future__ import annotations

import re

# Chấm câu rồi khoảng trắng, câu sau mở bằng chữ không phải chữ thường (hoặc dấu ngoặc mở);
# chữ Trung, Nhật: sau 。！？ là hết câu (trừ khi còn ngoặc đóng theo sau).
_SPLIT = re.compile(r"(?<=[.!?…])[\"'”’)\]]*\s+(?=[\"'“‘(\[]*[^\sa-z])|(?<=[。！？])(?![」』”’）])")
_ABBREV = re.compile(
    r"(?:^|[\s\"'“‘(])(?:Mr|Mrs|Ms|Dr|St|Prof|Sr|Jr|Lt|Capt|Col|Gen|No|vs|[A-Z])\.$"
)

CHUNK_CHARS = 300  # một nhóm câu: model trên máy dịch xong trong vài giây
LONG_TEXT_CHARS = 450  # đoạn dài hơn thế mới chia


def split_sentences(text: str) -> list[str]:
    """Tách câu, giữ dấu đóng ngoặc ở câu trước. Không tách sau "Mr.", "Mrs.", "J."..."""
    out, start = [], 0
    for m in _SPLIT.finditer(text):
        if _ABBREV.search(text[start : m.start()]):
            continue
        piece = text[start : m.end()].strip()
        if piece:
            out.append(piece)
        start = m.end()
    tail = text[start:].strip()
    return out + [tail] if tail else out


def split_chunks(
    text: str, max_chars: int = CHUNK_CHARS, min_total: int = LONG_TEXT_CHARS
) -> list[str]:
    """Chia đoạn dài thành các nhóm câu liền nhau, mỗi nhóm tới khoảng max_chars ký tự (một câu
    dài hơn thì đứng riêng, không cắt giữa câu). Đoạn ngắn hơn min_total, hoặc không tách được
    câu, trả về một phần duy nhất."""
    flat = " ".join(text.split())
    if len(flat) <= min_total:
        return [flat] if flat else []
    parts: list[str] = []
    cur = ""
    for sentence in split_sentences(flat):
        if cur and len(cur) + 1 + len(sentence) > max_chars:
            parts.append(cur)
            cur = sentence
        else:
            cur = f"{cur} {sentence}" if cur else sentence
    if cur:
        parts.append(cur)
    return parts
