"""Cửa sổ đang dịch đã sang nội dung khác (video khác, truyện khác) chưa, xem theo tên cửa sổ.

Vài câu vừa dịch được gửi kèm lần dịch sau để giữ xưng hô. Mở video khác trong cùng trình duyệt thì
các câu đó thành ngữ cảnh sai: đang xem phim kiếm hiệp chuyển sang video nấu ăn, model dịch thành
"Ngươi cần hai quả trứng và ta dùng một chút bơ". Tên cửa sổ gửi kèm cũng còn là tên phim cũ.

Tên cửa sổ hay đổi mà nội dung vẫn thế: số thông báo "(3)", số chương, số khung hình một giây. Nên
so các từ trong tên sau khi bỏ số, còn chung từ một nửa hoặc chung tên bộ truyện thì coi như cũ.
"""

from __future__ import annotations

import math
import re

from dichtat.context.profiles import strip_browser

SAME_WORDS = 0.5
CHECK_S = 2.0  # xem tên cửa sổ mỗi chừng này giây

# Tên trang đứng cuối tên cửa sổ: hai video khác nhau vẫn chung tên trang.
_SITES = {
    "youtube", "youtube music", "netflix", "bilibili", "哔哩哔哩", "哔哩哔哩_bilibili", "tiktok",
    "facebook", "facebook watch", "twitch", "vimeo", "dailymotion", "niconico", "ニコニコ動画",
    "prime video", "disney+", "x", "twitter", "reddit", "instagram", "douyin", "抖音", "iqiyi",
    "youku", "weibo", "naver tv", "viki", "crunchyroll", "vieon", "fpt play",
}  # fmt: skip
_PART = re.compile(r"\s+[-–—|·•]\s+|\s*[|｜]\s*")
_COUNT = re.compile(r"^\s*[(\[]\d+\+?[)\]]\s*")
_NUMBER = re.compile(r"\d+")
_WORD = re.compile(r"[^\W_]+")
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")
# Trang đang tải, thẻ trống: chưa phải nội dung.
_BLANK = re.compile(
    r"(?:new tab|thẻ mới|tab mới|new private tab|start page|trang bắt đầu|untitled|loading|"
    r"about:blank|https?://\S+|\S+\.(?:com|net|org|vn|jp|kr|cn|tv)(?:/\S*)?)",
    re.IGNORECASE,
)


def _parts(title: str) -> list[str]:
    """Các phần của tên cửa sổ (tên chương, tên truyện), bỏ tên trình duyệt và tên trang."""
    text = _COUNT.sub("", strip_browser(title)).strip()
    if not text or _BLANK.fullmatch(text):
        return []
    parts = [p.strip().casefold() for p in _PART.split(text) if p.strip()]
    return [p for p in parts if p not in _SITES]


def _words(part: str) -> set[str]:
    out: set[str] = set()
    for word in _WORD.findall(_NUMBER.sub(" ", part)):
        if _CJK.search(word) and len(word) > 1:  # chữ Hán, kana viết liền: so từng cặp chữ
            out.update(word[i : i + 2] for i in range(len(word) - 1))
        else:
            out.add(word)
    return out


def same_topic(a: str, b: str) -> bool:
    """Hai tên cửa sổ nói về cùng một nội dung (cùng video, cùng truyện khác chương)."""
    pa, pb = _parts(a), _parts(b)
    if not pa or not pb:
        return True  # tên trống, trang đang tải: không đủ để nói là đã đổi
    wa, wb = [_words(p) for p in pa], [_words(p) for p in pb]
    if any(x and x in wb for x in wa):
        return True
    all_a, all_b = set().union(*wa), set().union(*wb)
    if not all_a or not all_b:
        return True
    return len(all_a & all_b) >= SAME_WORDS * min(len(all_a), len(all_b))


class TopicWatcher:
    """Theo dõi tên của một cửa sổ. `look` trả True đúng một lần khi nội dung đã đổi."""

    def __init__(self) -> None:
        self._title = ""
        self._next = ""
        self._last = -math.inf

    def due(self, now: float) -> bool:
        return now - self._last >= CHECK_S

    def look(self, title: str, now: float) -> bool:
        self._last = now
        if not _parts(title):
            self._next = ""
            return False
        if not self._title or same_topic(self._title, title):
            self._title, self._next = title, ""
            return False
        if self._next and same_topic(self._next, title):  # thấy hai lần liền: không phải thoáng qua
            self._title, self._next = title, ""
            return True
        self._next = title
        return False
