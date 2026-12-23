"""Nhớ vài câu thoại vừa dịch (câu gốc => bản dịch) để gửi kèm lần dịch sau.

Model không thấy bản dịch của chính nó ở lượt trước, nên mỗi câu tự chọn xưng hô: câu này
"ta/ngươi", câu sau "tôi/bạn". Gửi kèm vài cặp gần nhất giúp giữ thống nhất xưng hô, tên riêng,
thuật ngữ. Chỉ nhớ câu ra dáng lời thoại (đủ dài), bỏ chữ giao diện ngắn ("HP", "Save") vì chúng
chỉ làm nhiễu; câu cũ quá `max_age_s` thì quên (đã sang cảnh khác).
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

from dichtat.context.normalize import normalize_text


def _cjk_count(text: str) -> int:
    return sum(
        1
        for ch in text
        if 0x3040 <= ord(ch) <= 0x30FF or 0x3400 <= ord(ch) <= 0x9FFF or 0xAC00 <= ord(ch) <= 0xD7AF
    )


def is_sentence(text: str, min_words: int = 3, min_cjk: int = 5) -> bool:
    """Câu ra dáng lời thoại/câu văn, không phải nhãn giao diện ngắn."""
    t = text.strip()
    return _cjk_count(t) >= min_cjk or len(t.split()) >= min_words


class RecentPairs:
    def __init__(
        self,
        maxlen: int = 4,
        max_age_s: float = 300.0,
        max_chars: int = 300,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._items: deque[tuple[str, str, float]] = deque(maxlen=maxlen)
        self._max_age_s = max_age_s
        self._max_chars = max_chars
        self._clock = clock

    def clear(self) -> None:
        self._items.clear()

    def add(self, source: str, translation: str) -> None:
        src = normalize_text(source)
        vi = translation.strip()
        if not src or not vi or src == vi or not is_sentence(src):
            return
        if len(src) > self._max_chars or len(vi) > self._max_chars:
            return  # đoạn văn dài (trang web, sách): không phải lời thoại
        # Câu đã có thì chuyển lên làm câu mới nhất, không lặp lại
        kept = [(s, v, t) for s, v, t in self._items if s != src]
        self._items = deque(kept, maxlen=self._items.maxlen)
        self._items.append((src, vi, self._clock()))

    def lines(self, exclude: set[str] | frozenset[str] = frozenset()) -> list[str]:
        """Các cặp "câu gốc => bản dịch", cũ đến mới; bỏ câu đang được dịch ở lượt này."""
        now = self._clock()
        skip = {normalize_text(t) for t in exclude}
        return [
            f"{s} => {v}" for s, v, t in self._items if now - t <= self._max_age_s and s not in skip
        ]
