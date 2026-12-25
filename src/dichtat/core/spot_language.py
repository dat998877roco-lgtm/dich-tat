"""Chữ trên màn hình là tiếng gì, suy từ loại chữ đọc được.

Chữ tượng hình, kana, hangul thắng chữ Latin: game Nhật, Hàn, Trung nào cũng có "HP", "SKIP", "Lv."
xen vào, còn game Anh thì không có chữ Hán. Nhật, Trung giản thể, Trung phồn thể dùng chung nhiều
chữ Hán nên so bằng bảng mã cũ của từng nước (Shift JIS, GB2312, Big5): "設定・装備" viết đủ bằng
Shift JIS nhưng GB2312 thiếu 設, Big5 thiếu 装.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence

import numpy as np

AUTO = "auto"  # mã "tự nhận" trong cài đặt
SURE_READ = 0.8  # dòng đọc chắc từ chừng này mới tính
SURE_HANGUL = 0.85  # model Hàn đọc chữ Hán, kana ra hangul bừa với điểm 0,5-0,75
# Hai lần nhìn màn hình cách nhau ít nhất, nhiều nhất chừng này giây. Mỗi lần tốn chừng nửa giây.
LOOK_MIN_S = 1.5
LOOK_MAX_S = 10.0
_NATIVE_SHARE = 0.3  # chữ Hán, kana, hangul (mỗi chữ tính bằng ba chữ cái) từ chừng này là đủ
_PROSE_WORDS = 4  # dòng Latin từ chừng này chữ là câu văn, ngắn hơn là chữ giao diện: tính nhẹ
_KANA_SHARE = 1 / 8
# Tiếng nào đứng trước thì thắng khi hai bảng mã cùng viết được hết ("返回", "背包").
_CODECS = (("zh", "gb2312"), ("zh-tw", "big5"), ("ja", "shift_jis"))


class ScreenLanguage:
    """Nhìn lại khung hình khi chữ trên đó đã thay gần hết, báo khi màn hình sang tiếng khác.

    spot(khung): mã tiếng hoặc None. lang: tiếng đang đọc, "" khi chưa biết. Đang đọc dở một tiếng
    thì phải nhận ra tiếng khác hai lần liền mới đổi: một câu tiếng khác chen vào không đủ."""

    def __init__(self, spot: Callable[[np.ndarray], str | None], lang: str = "") -> None:
        self._spot = spot
        self.lang = lang
        self._checked = False  # tiếng của lần trước chưa chắc đúng với màn hình lần này
        self._next_t = -math.inf
        self._gap = LOOK_MIN_S
        self._doubt: str | None = None  # tiếng khác vừa thấy một lần
        self._texts: frozenset[str] = frozenset()  # chữ có trên màn hình lần nhìn gần nhất
        self._thumb: np.ndarray | None = None

    def look(self, frame: np.ndarray, texts: Iterable[str], now: float) -> str | None:
        """Mã tiếng mới khi cần đổi, None khi giữ nguyên. texts: chữ bộ quét đang thấy."""
        if now < self._next_t or frame.size == 0:
            return None
        seen = frozenset(texts)
        thumb = _thumb(frame)
        if self._checked and self._doubt is None and not self._changed(seen, thumb):
            return None
        self._texts, self._thumb = seen, thumb
        found = self._spot(frame)
        self._next_t = now + LOOK_MIN_S
        if found is None:  # màn hình đang tải, ảnh không chữ: lát nữa nhìn lại
            return None
        first, self._checked = not self._checked, True
        if found == self.lang:
            self._doubt = None
            self._next_t = now + self._gap  # vẫn tiếng cũ: nhìn thưa dần
            self._gap = min(LOOK_MAX_S, 2 * self._gap)
            return None
        self._gap = LOOK_MIN_S
        if first or found == self._doubt:
            self.lang, self._doubt = found, None
            return found
        self._doubt = found
        return None

    def _changed(self, seen: frozenset[str], thumb: np.ndarray) -> bool:
        if seen or self._texts:
            return 2 * len(seen & self._texts) < max(1, min(len(seen), len(self._texts)))
        # Không đọc ra chữ nào (đang đọc nhầm tiếng, hoặc cảnh không chữ): nhìn hình có đổi không.
        return self._thumb is None or float((np.abs(thumb - self._thumb) > 6).mean()) >= 0.03


def _thumb(frame: np.ndarray) -> np.ndarray:
    """Lưới 32x18 ô sáng trung bình, đủ để biết hình có đổi không."""
    h, w = frame.shape[:2]
    ys = np.linspace(0, h - 1, 18 * 4).astype(int)
    xs = np.linspace(0, w - 1, 32 * 4).astype(int)
    small = frame[np.ix_(ys, xs)].astype(np.float32)
    gray = small[..., :3].mean(axis=2) if small.ndim == 3 else small
    return gray.reshape(18, 4, 32, 4).mean(axis=(1, 3))


def _hangul(text: str) -> int:
    return sum("\uac00" <= c <= "\ud7a3" for c in text)


def _kana(text: str) -> int:
    return sum("\u3041" <= c <= "\u3096" or "\u30a1" <= c <= "\u30fa" for c in text)


def _fits(char: str, codec: str) -> bool:
    try:
        char.encode(codec)
    except UnicodeEncodeError:
        return False
    return True


def spot_language(
    readings: Sequence[tuple[str, float]], korean: Sequence[tuple[str, float]] = ()
) -> str | None:
    """Mã tiếng ("en", "ja", "ko", "zh", "zh-tw"), None khi quá ít chữ để đoán.

    readings: (chữ, độ chắc) do model đọc Nhật, Trung, Anh. korean: các dòng model đó không đọc
    được, đọc lại bằng model tiếng Hàn."""
    text = "".join(t for t, score in readings if score >= SURE_READ)
    hangul = sum(_hangul(t) for t, score in korean if score >= SURE_HANGUL)
    han = [c for c in text if "\u4e00" <= c <= "\u9fff"]
    kana = _kana(text)
    latin, weight = 0, 0.0
    for line, score in readings:
        if score >= SURE_READ:
            letters = sum(c.isascii() and c.isalpha() for c in line)
            latin += letters
            weight += letters if len(line.split()) >= _PROSE_WORDS else letters / 3
    native = max(hangul, kana + len(han))
    if native < 2 or native * 3 < _NATIVE_SHARE * (native * 3 + weight):
        return "en" if latin >= 4 else None
    if hangul > kana + len(han):
        return "ko"
    if kana >= _KANA_SHARE * native:
        return "ja"
    counts = {lang: sum(_fits(c, codec) for c in han) for lang, codec in _CODECS}
    return max(counts, key=lambda lang: counts[lang])
