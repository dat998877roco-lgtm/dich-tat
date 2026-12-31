"""Phụ đề chạy chữ (YouTube tự tạo, phát trực tiếp): dịch theo câu, không theo dòng.

Phụ đề kiểu này hiện từng từ ở dòng dưới; đầy dòng thì dòng dưới nhảy lên trên và dòng mới bắt đầu.
Theo dõi từng dòng như chữ game thì dòng dưới lúc nào cũng "đang hiện dần" nên không được dịch, dòng
trên vừa dịch xong thì đã trôi mất: cảnh giả "captions" (tools/game_sim.py) 25/12, bản dịch chỉ loé
lên nửa giây. Ở đây các lần đọc được nối thành một chuỗi từ, cắt thành câu, và cả hộp phụ đề là một
vùng chữ duy nhất mang câu đang nói.

Ý tưởng nối các lần đọc thành một chuỗi từ (so khớp đuôi, từ cuối đọc dở thì thay) lấy từ SubLens
(github.com/bnsware/SubLens, lớp Roller trong sublens/pipeline.py, giấy phép MIT, Copyright (c) 2026
bnsware), viết lại và thêm: tự nhận ra phụ đề chạy chữ, hiện dần theo dòng, tiếng Trung và Nhật.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

from dichtat.context.heard_names import common_words
from dichtat.core.models import OcrLine, Rect

QUIET_S = 0.8  # không có từ mới trong chừng này giây: phần đang có coi như nói xong
HOLD_S = 1.0  # câu đã trọn được hiện ít nhất chừng này giây trước khi sang câu sau
MIN_UNIT = 4.0  # câu ngắn hơn chừng này từ thì gộp với câu sau
MAX_UNIT = 16.0  # lời không có dấu câu: dài tới chừng này từ thì ngắt ở cuối dòng
MARK_AHEAD = 2  # dấu câu tự thêm chỉ tin khi sau nó đã có chừng này từ
OWN_MARKS = 40  # cứ chừng này từ có một dấu hết câu: phụ đề đã có dấu sẵn
PAUSE_FROM = 0.4  # câu quá dài: ngắt ở dấu phẩy từ chừng này phần của MAX_UNIT
MARK_BEFORE = 12  # cho model dấu câu xem thêm chừng này từ đứng trước câu đang hiện
CJK_WEIGHT = 0.45  # một chữ Hán, kana tính bằng chừng này từ
MEMORY_WORDS = 80  # số từ cuối dùng để so khớp với lần đọc mới
MATCH_SHARE = 0.3  # lần đọc mới phải trùng ít nhất chừng này phần với chuỗi từ đã có
PART_MIN = 3.0  # câu dở chỉ hiện thêm khi có thêm chừng này từ (bản dịch không đổi liên tục)
SAME_WORD = 0.7  # OCR đọc lệch vài chữ cái: giống từ đã có từ mức này là cùng từ
SAME_ROW = 0.85  # tương tự, cho cả dòng (bỏ dấu cách: OCR hay dính hai từ)
FLOW_WORDS = 5.0  # lời không có dấu câu: dòng dưới có thêm chừng này từ thì hiện thêm
BEHIND = 8.0  # còn chừng này từ chưa hiện: đang tụt lại sau lời
CLAUSE_MIN = 5.0  # dấu phẩy sau chừng này từ (kể từ phần đã hiện) cũng là chỗ hiện thêm
# Dòng dưới cùng thấp hơn chừng này lần cỡ chữ: trình phát che mất chân chữ. Laptop 25/12, YouTube:
# khung cao 25 so với 32, Windows OCR đọc 'non-eurooean', 'histo', 'immi rant rou s'. Chữ của dòng
# đó là chữ tạm tới khi nó nhảy lên trên hoặc người nói ngừng.
CLIPPED_ROW = 0.85
# Dòng thấp vì không có chữ có chân ("is a cat at home") cũng trông như bị che. Chỉ coi dòng dưới là
# chữ tạm sau chừng này lần đọc lại ở dòng trên có thêm g, p, y mà lần đầu không có một chữ nào.
CLIP_VOTES = 2
LOST_LETTERS = 3  # OCR bỏ sót tới chừng này chữ đầu dòng thì vẫn nhận ra dòng cũ
REREAD_SAME = 0.6  # lần đọc lại ở dòng trên giống lần đọc cũ từ mức này thì thay
_DESCENDERS = frozenset("gjpqy")

DETECT_S = 10.0  # hai lần dài thêm và một lần nhảy dòng phải thấy trong khoảng này
DETECT_GROWTHS = 2
ROW_MEMORY_S = 4.0
FORGET_S = 90.0  # không thấy phụ đề lâu hơn chừng này thì quên chỗ của nó
GONE_MISSES = 2  # số lần đọc liền không thấy phụ đề thì bỏ bản dịch
# Chữ thay cả câu chừng này lần liền, không dài dần: phụ đề thường, thôi theo kiểu này.
MAX_RESETS = 3
MAX_ROWS = 3
SHIFT_ROWS = 5  # hộp phụ đề có thể nhảy đi chừng này dòng mà vẫn là nó

_CJK = "\u3005\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff"
_CJK_PUNCT = "\u3001\u3002\uff01\uff1f\uff0c"
_TOKEN = re.compile(f"[{_CJK}{_CJK_PUNCT}]|[^\\s{_CJK}{_CJK_PUNCT}]+")
_IS_CJK = re.compile(f"[{_CJK}{_CJK_PUNCT}]")
_KANJI = re.compile("[\u30a1-\u30fa\u3400-\u9fff]")  # chữ Hán, katakana
_SENTENCE_END = re.compile(r"(?:[.!?\u2026]+[\"'\u201d\u2019)\]]*|[\u3002\uff01\uff1f])$")
_CLAUSE_END = re.compile(r"[,;:\u3001\uff0c]$")
_NOT_WORD = re.compile(r"[\W_]+")


def tokens(text: str) -> list[str]:
    """Cắt chữ thành từ; tiếng Trung, Nhật thành từng chữ."""
    return _TOKEN.findall(text)


def join_tokens(words: Sequence[str]) -> str:
    out = ""
    for word in words:
        gap = out and not (_IS_CJK.match(word) or _IS_CJK.match(out[-1]))
        out += (" " if gap else "") + word
    return out


def _fold(word: str) -> str:
    return _NOT_WORD.sub("", word.lower()) or word


def _same_words(new: list[str], old: list[str]) -> list[str]:
    """`new` với các từ đọc lệch đổi về từ giống nó trong `old`, để so khớp hai lần đọc."""
    known = set(old)
    out = []
    for word in new:
        if word not in known and len(word) >= 3:
            near = difflib.get_close_matches(word, known, n=1, cutoff=SAME_WORD)
            word = near[0] if near else word
        out.append(word)
    return out


def _continues(old: str, new: str) -> bool:
    """`new` là `old` hoặc `old` dài thêm (từ cuối của `old` có thể đọc dở), cho phép đọc lệch."""
    a = "".join(_fold(t) for t in tokens(old)[:-1])
    b = "".join(_fold(t) for t in tokens(new))[: len(a)]
    if len(b) < len(a):
        return False
    return a == b or difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= SAME_ROW


def _starts_with_word(new: str, word: str) -> bool:
    """Từ đầu của `new` là `word` (từ đó có thể đọc dở, chữ cuối đọc lệch)."""
    w, first = _fold(word), tokens(new)
    return len(w) >= 2 and bool(first) and _fold(first[0]).startswith(w[: max(2, len(w) - 1)])


def _same_start(old: OcrLine, new: OcrLine) -> bool:
    """Hai lần đọc của một dòng: cùng mép trái, `new` là `old` hoặc dài thêm. OCR hay bỏ sót một hai
    chữ đầu ("mputer science as"): khung lùi vào đúng chừng ấy chữ thì vẫn là dòng đó."""
    h = max(1, new.rect.h)
    shift = old.rect.x - new.rect.x
    if abs(shift) <= 0.6 * h:
        return _continues(old.text, new.text)
    cut, full = (old, new) if shift > 0 else (new, old)
    a = "".join(_fold(t) for t in tokens(old.text)[:-1])
    b = "".join(_fold(t) for t in tokens(new.text))
    if min(len(a), len(b)) < 6 or abs(shift) > 2 * h:
        return False
    letter = full.rect.w / max(1, len(full.text))
    for lost in range(1, LOST_LETTERS + 1):
        if abs(abs(shift) - lost * letter) > 1.5 * letter:
            continue
        if b[lost:].startswith(a) if cut is old else b.startswith(a[lost:]):
            return True
    return False


def _alike(old: Sequence[str], new: Sequence[str]) -> float:
    a, b = "".join(_fold(w) for w in old), "".join(_fold(w) for w in new)
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() if a and b else 0.0


# Mẩu một hai chữ cái trong danh sách từ hay gặp phần lớn là viết tắt; chữ bị che chân cũng ra mẩu
# như thế, nên chỉ tin các từ này.
_SHORT_WORDS = frozenset(
    "a i ah am an as at be by do eh go ha he hi if in is it ll me mr ms my no of oh ok on or re so "
    "to tv uh uk um up us ve we ya yo".split()
)


def _is_known(word: str) -> bool:
    """Từ tiếng Anh thường gặp, số, hay chữ không phải Latinh: đọc ở dòng dưới vẫn tin được."""
    if not any("a" <= c <= "z" for c in word.lower()):
        return True
    base = _NOT_WORD.sub("", next(p for p in re.split("['\u2019]", word.lower()) if p.strip()))
    if len(base) <= 2:
        return base in _SHORT_WORDS
    common = common_words()
    return base in common or any(
        base.endswith(end) and base[: -len(end)] + stem in common
        for end, stem in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("d", ""), ("ing", ""))
    )


def _descenders(words: Sequence[str]) -> int:
    return sum(c in _DESCENDERS for w in words for c in _fold(w))


def _fuller(old: Sequence[str], new: Sequence[str]) -> bool:
    """`new` là `old` đọc lại trọn hơn: giống nhau, và có thêm chữ có chân (g, p, y...) hoặc dài
    hơn. Lần đọc lại tệ hơn lần đầu thì giữ lần đầu."""
    a, b = "".join(_fold(w) for w in old), "".join(_fold(w) for w in new)
    if not a or not b or a == b or _alike(old, new) < REREAD_SAME:
        return False
    return _descenders(new) > _descenders(old) or len(b) > len(a)


def _moved(pos: int, i1: int, i2: int, size: int) -> int:
    """Vị trí `pos` trong chuỗi từ sau khi từ i1 tới i2 được thay bằng `size` từ."""
    return pos + size - (i2 - i1) if pos >= i2 else min(pos, i1 + size)


def _weight(words: Sequence[str]) -> float:
    return sum(CJK_WEIGHT if _IS_CJK.match(w) else 1.0 for w in words)


class Step(Enum):
    """Lần đọc mới so với chuỗi từ đã có."""

    MORE = "more"  # nói tiếp
    SAME = "same"
    OTHER = "other"  # lời khác hẳn: chuỗi bắt đầu lại


@dataclass(frozen=True, slots=True)
class Unit:
    """Phần lời đang hiện trong hộp phụ đề."""

    text: str
    partial: bool  # câu còn đang nói tiếp


# (các từ) -> dấu nên có sau mỗi từ, hoặc None khi chưa dùng được.
Punctuate = Callable[[Sequence[str]], list[str] | None]


class CaptionStream:
    """Nối các lần đọc hộp phụ đề thành một chuỗi từ và chọn phần cần dịch lúc này."""

    def __init__(self, punctuate: Punctuate | None = None) -> None:
        self.words: list[str] = []
        self._punctuate = punctuate
        self._marked: list[str] = []  # `words` kèm dấu câu tự thêm
        self._fixed: list[tuple[str, str]] = []  # (từ, dấu đã đặt sau nó) từ đầu `words`
        self._auto = False  # `_marked` có dấu tự thêm
        self._ends: set[int] = set()  # số từ tính tới cuối mỗi dòng đã đầy
        self._start = 0  # từ đầu tiên của câu đang hiện
        self._sent = 0  # đã đưa ra tới từ này
        self._sent_partial = True
        self._sent_at = float("-inf")
        self._last_new = float("-inf")
        self._soft: int | None = None  # từ vị trí này là chữ của dòng dưới bị che chân
        self._row = 0  # từ đầu tiên của dòng dưới cùng
        self._dirty = False  # câu đang hiện vừa được sửa từ: đưa ra lại
        self._clip_votes = 0  # số lần đọc lại cho thấy trình phát che chân chữ dòng dưới

    def matches(self, rows: Sequence[str]) -> bool:
        found = self._align([t for row in rows for t in tokens(row)])
        return found is not None or self._moved_up(rows) is not None

    def _moved_up(self, rows: Sequence[str]) -> tuple[int, int, int] | None:
        """Dòng dưới cùng lần trước chỉ có một, hai từ ("Simon") nay nằm trên một dòng mới: vẫn là
        lời đó nói tiếp, dù quá ít từ trùng. Dòng đó có thể nhảy lên lúc chưa đọc hết, nên hai từ
        cuối trùng với hai từ đầu là đủ. Kết quả như của `_align`."""
        if len(rows) < 2 or not self.words:
            return None
        old = [_fold(w) for w in self.words]
        new = [_fold(w) for row in rows for w in tokens(row)]
        row = len(old) - self._row
        for size in range(min(len(old), len(new)), 0, -1):
            if old[-size:] == new[:size]:
                whole = size == row == len(tokens(rows[0]))
                return (len(old) - size, len(old), size) if size > 1 or whole else None
        return None

    def _align(self, new: list[str]) -> tuple[int, int, int] | None:
        """(vị trí của new[0] trong chuỗi, số từ cũ còn đúng, số từ của new đã có); None: không
        phải phần nối tiếp của chuỗi."""
        if not self.words or not new:
            return None
        base = max(0, len(self.words) - MEMORY_WORDS)
        old = [_fold(w) for w in self.words[base:]]
        cur = _same_words([_fold(w) for w in new], old)
        found = difflib.SequenceMatcher(None, old, cur, autojunk=False).get_matching_blocks()[:-1]
        same = sum(b.size for b in found)
        if not found or same < min(len(cur), max(2, MATCH_SHARE * len(cur))):
            return None
        last = found[-1]
        if last.a + last.size < len(old) - 3:  # đuôi chuỗi không có trong lần đọc mới
            return None
        return base + last.a - last.b, base + last.a + last.size, last.b + last.size

    def feed(self, rows: Sequence[str], now: float, clipped: bool = False) -> Step:
        """Các dòng đang hiện, từ trên xuống. `clipped`: dòng dưới cùng bị che chân chữ."""
        new: list[str] = []
        breaks: list[int] = []
        for row in rows:
            new += tokens(row)
            breaks.append(len(new))
        if not new:
            return Step.SAME
        found = self._align(new) or self._moved_up(rows)
        if found is None:
            fresh = not self.words
            self.words, self._ends = new, set(breaks[:-1])
            self._start = self._sent = 0
            self._sent_partial, self._last_new, self._dirty = True, now, False
            step = Step.MORE if fresh else Step.OTHER
        else:
            offset, kept, used = found
            if used < len(new):  # từ mới, hoặc từ cuối lần trước đọc dở nay đọc đủ
                self.words[kept:] = new[used:]
                self._sent = min(self._sent, len(self.words))
                self._last_new = now
            self._ends = {e for e in self._ends if e <= len(self.words)}
            self._ends |= {offset + b for b in breaks[:-1] if offset + b > 0}
            if len(breaks) > 1:
                self._correct(new[: breaks[-2]], len(new) - breaks[-2])
            step = Step.MORE if used < len(new) else Step.SAME
        last = len(new) - (breaks[-2] if len(breaks) > 1 else 0)
        clips = clipped and self._clip_votes >= CLIP_VOTES
        self._soft = max(0, len(self.words) - last) if clips else None
        self._row = max(0, len(self.words) - last)
        return step

    def _correct(self, upper: list[str], tail: int) -> None:
        """Dòng đã nhảy lên trên được đọc trọn: thay các từ lần trước đọc cụt ở dòng dưới ('immi
        rant rou s' thành 'immigrant groups'). `tail`: số từ của dòng dưới cùng, ở cuối chuỗi,
        không đụng tới. Câu đang hiện có từ bị sửa thì đưa ra lại."""
        end = len(self.words) - tail
        # Các dòng trên nằm ngay trước dòng dưới cùng. Khớp xa hơn thì từ hay gặp ("people", "the")
        # ghép nhầm vào câu trước: lấy chỗ bắt đầu cho đoạn chữ giống các dòng trên nhất. Từ cụt hay
        # bị tách đôi ('immi rant') nên đoạn cũ có thể nhiều từ hơn.
        first = max(0, end - len(upper) - len(upper) // 2 - 2)
        starts = range(first, max(first, end - len(upper) // 2) + 1)
        base = max(starts, key=lambda k: _alike(self.words[k:end], upper))
        old = self.words[base:end]
        found = difflib.SequenceMatcher(
            None, [_fold(w) for w in old], [_fold(w) for w in upper], autojunk=False
        )
        edits = []
        for tag, i1, i2, j1, j2 in found.get_opcodes():
            if tag != "replace":
                continue
            new = upper[j1:j2]
            # Đầu, cuối dòng trên: phần chuỗi cũ khớp vào đó có thể kéo dài sang dòng khác.
            if j1 == 0:
                i1 = max(
                    range(max(i1, i2 - len(new) - 3), i2), key=lambda k: _alike(old[k:i2], new)
                )
            if j2 == len(upper):
                i2 = max(
                    range(i1 + 1, min(i2, i1 + len(new) + 3) + 1),
                    key=lambda k: _alike(old[i1:k], new),
                )
            if _fuller(old[i1:i2], new):
                edits.append((base + i1, base + i2, new))
                if _descenders(new) and not _descenders(old[i1:i2]):
                    self._clip_votes += 1
        for i1, i2, words in reversed(edits):
            if self._start <= i1 < self._sent:
                self._dirty = True
            self.words[i1:i2] = words
            size = len(words)
            self._start = _moved(self._start, i1, i2, size)
            self._sent = _moved(self._sent, i1, i2, size)
            self._ends = {_moved(e, i1, i2, size) for e in self._ends if not i1 < e < i2}

    @property
    def waiting(self) -> bool:
        """Còn từ chưa đưa ra (phải đọc lại hộp phụ đề dù ảnh không đổi)."""
        return self._sent < len(self.words) or self._sent_partial

    def _add_marks(self, quiet: bool) -> None:
        """Lời không có dấu câu thì thêm dấu, từ đó cắt câu như lời có dấu."""
        self._marked, self._auto = self.words, False
        base = max(0, self._start - MARK_BEFORE)
        words = self.words[base:]
        if self._punctuate is None:
            return
        ends = sum(_SENTENCE_END.search(w) is not None for w in self.words[:-1])
        if ends * OWN_MARKS >= len(self.words):
            return  # lời có dấu sẵn; lẻ tẻ một "Dr." thì chưa tính là có
        marks = self._punctuate(words)
        if marks is None:
            return
        sure = len(words) if quiet else len(words) - MARK_AHEAD
        self._auto = True
        # Dấu đã đặt thì giữ: model đổi ý khi có thêm từ, mà câu theo dấu cũ đã hiện rồi.
        fixed = self._fixed
        new: list[tuple[str, str]] = []
        for i, word in enumerate(self.words):
            if i < len(fixed) and _fold(fixed[i][0]) == _fold(word):
                new.append((word, fixed[i][1]))
            elif i < base:
                new.append((word, ""))
            elif i - base < sure:
                new.append((word, marks[i - base] if word[-1:].isalnum() else ""))
            else:
                break
        self._fixed = new
        self._marked = [w + m for w, m in new] + self.words[len(new) :]

    def _text(self) -> str:
        words = self._marked[self._start : self._sent]
        if self._auto:
            before = self._marked[self._start - 1] if self._start else "."
            for i, word in enumerate(words):
                if _SENTENCE_END.search(before):
                    words[i] = word[:1].upper() + word[1:]
                before = word
        return join_tokens(words)

    def unit(self, now: float) -> Unit | None:
        """Phần lời mới cần dịch, None nếu chưa có gì mới."""
        if not self.words:
            return None
        quiet = now - self._last_new >= QUIET_S
        self._add_marks(quiet)
        words = self._marked
        stable = self._stable_end(quiet)
        if self._sent > self._start and not self._sent_partial and stable > self._sent:
            rest = words[self._sent : stable]
            closed = self._closes(self._sent)
            if closed:
                if self._dirty:  # câu đang hiện vừa được sửa từ: dịch lại nó trước khi sang câu sau
                    return self._resend()
                # Câu đang hiện đã trọn: sang câu sau khi câu sau đủ dài.
                ready = quiet or _weight(rest) >= MIN_UNIT
                if not ready or now - self._sent_at < HOLD_S:
                    return self._resend()
                self._start, self._dirty = self._sent, False
        end, partial = self._cut(stable, quiet)
        behind = _weight(words[end:stable]) >= BEHIND and now - self._sent_at >= HOLD_S
        if end == self._sent > self._start and not partial and behind and not self._dirty:
            # Câu đã hiện đủ chữ, chỉ còn thiếu dấu "đã trọn", mà lời đã đi xa: sang câu sau luôn.
            # Chờ thêm một lần đọc nữa thì máy đọc chậm càng lúc càng tụt lại sau lời.
            self._start = end
            end, partial = self._cut(stable, quiet)
        if end <= self._start or (end == self._sent and partial == self._sent_partial):
            return self._resend()
        if end < self._sent and (partial or not self._auto):
            return self._resend()  # còn dấu tự thêm có thể tới sau khi vài từ câu sau đã hiện
        if partial and _weight(words[self._sent : end]) < PART_MIN:
            return self._resend()
        same_text = end == self._sent
        self._sent, self._sent_partial, self._dirty = end, partial, False
        if not same_text:
            self._sent_at = now
        unit = Unit(self._text(), partial)
        self._trim()
        return unit

    def _resend(self) -> Unit | None:
        """Phần câu đang hiện vừa được sửa từ (đọc lại ở dòng trên): đưa ra lại để dịch lại."""
        if not self._dirty or self._sent <= self._start:
            return None
        self._dirty = False
        return Unit(self._text(), self._sent_partial)

    def _closes(self, end: int) -> bool:
        """Câu kết thúc ở từ thứ `end` là hết hẳn, từ sau thuộc câu khác."""
        unit = self._marked[self._start : end]
        return bool(unit) and (
            (_SENTENCE_END.search(unit[-1]) is not None and _weight(unit) >= MIN_UNIT)
            or _weight(unit) >= MAX_UNIT * 0.6
        )

    def _stable_end(self, quiet: bool) -> int:
        """Tới từ nào thì chữ đã yên: cuối dòng đã đầy, hết câu, dấu phẩy; từ cuối cùng có thể
        đang hiện dở nên không tính."""
        if quiet:
            return len(self.words)
        # Dòng dưới bị che chân chữ: chữ của nó chưa tính là yên, đợi nó nhảy lên được đọc lại.
        words = self._marked if self._soft is None else self._marked[: self._soft]
        if not words:
            return 0
        if _SENTENCE_END.search(words[-1]):
            return len(words)
        if self._soft is None:
            best = max((e for e in self._ends if e < len(words)), default=0)
        else:
            best = len(words)  # các dòng trên đã đầy
        for i in range(len(words) - 2, max(best, self._start) - 1, -1):
            if _SENTENCE_END.search(words[i]):
                return i + 1
            since = max(self._sent, self._start)
            if _CLAUSE_END.search(words[i]) and _weight(words[since : i + 1]) >= CLAUSE_MIN:
                return i + 1
        # Lời không có dấu câu: đủ nhiều từ mới ở dòng dưới thì cũng đưa ra, trừ từ cuối cùng. Chỉ
        # tới từ đầu tiên trông như đọc cụt: laptop 31/12, dòng bị che chân mà khung chữ vẫn cao đủ
        # nên không nhận ra, "'ve only ry uh sparse" đi thẳng vào bản dịch.
        flow = len(self.words) - 1
        cut = (i for i in range(self._row, flow) if not _is_known(self.words[i]))
        flow = next(cut, flow)
        if _weight(self.words[max(self._sent, self._start) : flow]) >= FLOW_WORDS:
            return max(best, flow)
        return best

    def _cut(self, stable: int, quiet: bool) -> tuple[int, bool]:
        """(cuối phần hiện, câu còn dở) trong khoảng từ đầu câu tới `stable`."""
        words, start = self._marked, self._start
        for i in range(start, stable):
            if _SENTENCE_END.search(words[i]) and _weight(words[start : i + 1]) >= MIN_UNIT:
                return i + 1, False
        if _weight(words[start:stable]) > MAX_UNIT:
            fits = [
                e
                for e in self._ends
                if max(start + 1, self._sent) <= e <= stable
                and MAX_UNIT * 0.6 <= _weight(words[start:e]) <= MAX_UNIT
            ]
            if self._auto:  # câu dài: ngắt ở dấu phẩy, không ngắt giữa cụm từ
                pauses = [
                    i + 1
                    for i in range(max(start, self._sent - 1), stable)
                    if _CLAUSE_END.search(words[i])
                    and MAX_UNIT * PAUSE_FROM <= _weight(words[start : i + 1]) <= MAX_UNIT
                ]
                fits = pauses or fits
                if not pauses and (seam := self._seam(start, stable)):
                    return seam, False
            if fits:
                return max(fits), False
            # Không lùi về trước phần đã hiện: lùi thì không bao giờ chốt được câu, phụ đề đứng im.
            end = max(start + 1, self._sent)
            while end < stable and _weight(words[start : end + 1]) <= MAX_UNIT:
                end += 1
            return end, False
        # Người nói ngừng mà dòng dưới còn bị che chân chữ: chưa chốt câu, để khi dòng đó nhảy lên
        # được đọc lại thì từ cụt được sửa ngay trong câu này (vết YouTube 25/12: 'non-eurooean').
        cut_off = self._soft is not None and stable > self._soft
        return stable, not quiet or cut_off

    def _seam(self, start: int, stable: int) -> int:
        """Tiếng Nhật không viết rời từ: ngắt ở chỗ kana sang chữ Hán hay katakana, thường là đầu
        cụm từ mới, thay vì ở cuối dòng ("習慣的パターン | を表現"). 0: không có chỗ nào."""
        words, best = self._marked, 0
        for i in range(max(start + 1, self._sent), stable):
            size = _weight(words[start:i])
            if size > MAX_UNIT:
                break
            kana = "\u3041" <= words[i - 1][-1] <= "\u3096"
            if kana and _KANJI.match(words[i]) and size >= MAX_UNIT * PAUSE_FROM:
                best = i
        return best

    def _trim(self) -> None:
        drop = self._start - MEMORY_WORDS
        if drop > 0:
            del self.words[:drop], self._fixed[:drop]
            self._start -= drop
            self._sent -= drop
            self._ends = {e - drop for e in self._ends if e > drop}


@dataclass(frozen=True, slots=True)
class CaptionScan:
    """Kết quả một lần quét: các dòng còn lại cho cách theo dõi thường, và hộp phụ đề."""

    rest: list[OcrLine]
    area: Rect | None = None  # khung hộp phụ đề, None: không có phụ đề chạy chữ
    unit: Unit | None = None  # lời mới
    gone: bool = False  # phụ đề vừa tắt
    started: bool = False  # vừa nhận ra: bỏ các vùng thường trong khung


class RollingCaptions:
    """Nhận ra phụ đề chạy chữ trong các dòng OCR của cửa sổ và theo dõi nó. Toạ độ màn hình."""

    def __init__(self) -> None:
        self.punctuate: Punctuate | None = None  # giao diện đặt, chỉ cho tiếng Anh
        self.reset()

    def reset(self) -> None:
        self.area: Rect | None = None
        self.shown = False  # đang có phụ đề trên màn hình
        self._height = 0
        self._stream = CaptionStream(self.punctuate)
        self._seen_at = float("-inf")
        self._misses = 0
        self._resets = 0
        self._rows: list[tuple[float, OcrLine]] = []
        self._growths: list[tuple[float, Rect]] = []

    def pending(self) -> Rect | None:
        """Khung phải đọc lại ở lần quét tới dù ảnh không đổi (chờ câu nói xong, chờ xác nhận
        phụ đề đã tắt)."""
        waiting = self.shown and (self._misses > 0 or self._stream.waiting)
        return self.area if waiting else None

    def scan(
        self,
        lines: Sequence[OcrLine],
        areas: Sequence[Rect],
        now: float,
        known: Sequence[Rect] = (),
    ) -> CaptionScan:
        """`areas`: các phần màn hình vừa đọc. `known`: khung các vùng chữ khác đang theo dõi."""
        # Phụ đề còn đang hiện (video dừng lâu) thì không quên: quên lúc này thì vùng của nó không
        # còn ai bỏ, bản dịch nằm lại khi chỗ đó đã đổi.
        if self.area is not None and not self.shown and now - self._seen_at > FORGET_S:
            self.reset()
        if self.area is None:
            return self._detect(lines, now, known)
        if not any(a.intersection(self.area) is not None for a in areas):
            return CaptionScan(list(lines), self.area)
        mine = self._members(lines)
        if self.shown and len(_rows(mine)) < 2:
            mine = self._shifted(lines, len(mine)) or mine
        if not mine:
            return self._missed(lines)
        ids = {id(ln) for ln in mine}
        rest = [ln for ln in lines if id(ln) not in ids]
        rows = _rows(mine)
        clipped = max(ln.rect.h for ln in rows[-1]) < CLIPPED_ROW * self._height
        step = self._stream.feed([_row_text(r) for r in rows], now, clipped)
        if step is Step.MORE:
            self._resets = 0
        elif step is Step.OTHER:
            self._resets += 1
        if self._resets >= MAX_RESETS:
            self.reset()
            return CaptionScan(list(lines), gone=True)
        self._seen_at, self._misses, self.shown = now, 0, True
        for ln in mine:
            self.area = self.area.union(ln.rect)
        return CaptionScan(rest, self.area, self._stream.unit(now))

    def _missed(self, lines: Sequence[OcrLine]) -> CaptionScan:
        assert self.area is not None
        if not self.shown:
            return CaptionScan(list(lines))
        self._misses += 1
        # Chữ khác nằm ngay chỗ đó (cảnh đã đổi) thì bỏ luôn, không chờ đọc lại.
        other = any(ln.rect.intersection(self.area) is not None for ln in lines)
        if self._misses < GONE_MISSES and not other:
            return CaptionScan(list(lines), self.area)
        self.shown, self._misses, self._stream = False, 0, CaptionStream(self.punctuate)
        return CaptionScan(list(lines), gone=True)

    def _fits(self, line: OcrLine) -> bool:
        # Dòng mới chỉ có một từ toàn chữ thấp ("more", "a man"): khung chữ thấp hơn hẳn dòng đầy.
        return 0.4 * self._height <= line.rect.h <= 1.6 * self._height

    def _members(self, lines: Sequence[OcrLine]) -> list[OcrLine]:
        """Các dòng của hộp phụ đề: đúng cỡ chữ, trong khung (dòng dưới có thể vừa thò xuống),
        và có dòng bắt đầu ở mép trái của khung."""
        area, h = self.area, self._height
        assert area is not None
        found = [
            ln
            for ln in lines
            if self._fits(ln)
            and area.y - 0.3 * h <= ln.rect.y + ln.rect.h / 2 <= area.bottom + 0.3 * h
            and area.x - h <= ln.rect.x <= area.right + 2 * h
        ]
        if not any(abs(ln.rect.x - area.x) <= h for ln in found) or len(_rows(found)) > MAX_ROWS:
            return []
        return found

    def _shifted(self, lines: Sequence[OcrLine], known: int) -> list[OcrLine]:
        """Hộp phụ đề dời lên hoặc xuống (thanh điều khiển của trình phát hiện ra): cùng mép trái,
        cùng cỡ chữ, chữ nối tiếp được với lời đang theo. `known`: số dòng đã thấy trong khung
        cũ (dời ít thì dòng dưới còn chạm khung cũ)."""
        area, h = self.area, self._height
        assert area is not None
        found = [
            ln
            for ln in lines
            if self._fits(ln)
            and abs(ln.rect.x - area.x) <= h
            and area.y - SHIFT_ROWS * h <= ln.rect.y <= area.bottom + SHIFT_ROWS * h
        ]
        rows = _rows(found)
        if len(found) <= known or len(rows) > MAX_ROWS:
            return []
        if not self._stream.matches([_row_text(r) for r in rows]):
            return []
        self.area = Rect(area.x, min(ln.rect.y for ln in found), area.w, area.h)
        return found

    @staticmethod
    def _rolled(
        old: OcrLine, new: OcrLine, lines: Sequence[OcrLine], before: Sequence[OcrLine]
    ) -> bool:
        """Cả hộp hai dòng vừa cuộn đúng một nấc: `old` ở dòng dưới lên thay chỗ một dòng khác,
        và dưới nó bắt đầu một dòng mới, cùng mép trái. Dấu hiệu rõ nên chỉ cần thấy dài thêm một
        lần. Laptop 31/12: quét 1,2 s một lần thì mỗi dòng chỉ kịp dài thêm một lần."""
        h = max(1, new.rect.h)

        def under(ln: OcrLine, spot: Rect) -> bool:
            near = abs(ln.rect.y - spot.y) <= 0.35 * h and abs(ln.rect.x - new.rect.x) <= 0.6 * h
            return near and 0.7 <= ln.rect.h / h <= 1.4

        gone = any(under(ln, new.rect) and not _continues(ln.text, new.text) for ln in before)
        fresh = any(under(ln, old.rect) and not _same_start(old, ln) for ln in lines)
        return gone and fresh and len(tokens(new.text)) >= 4

    def _detect(self, lines: Sequence[OcrLine], now: float, known: Sequence[Rect]) -> CaptionScan:
        """Dòng dài thêm từng từ ít nhất hai lần, rồi chính dòng đó nhảy lên một dòng."""
        self._growths = [g for g in self._growths if now - g[0] <= DETECT_S]
        self._rows = [r for r in self._rows if now - r[0] <= ROW_MEMORY_S]
        before = [ln for _, ln in self._rows]
        hit: tuple[OcrLine, OcrLine] | None = None
        for ln in lines:
            size, h = len(tokens(ln.text)), max(1, ln.rect.h)
            for _, old in self._rows:
                was = len(tokens(old.text))
                if was < 1 or not 0.7 <= old.rect.h / h <= 1.4:
                    continue
                if not _same_start(old, ln):
                    continue
                rise = old.rect.y - ln.rect.y
                if abs(rise) <= 0.35 * h:
                    # Dòng mới chỉ có một từ ('transfo' rồi 'transformin Civil') cũng là dài thêm,
                    # nếu từ đó là đầu dòng mới: vết YouTube 25/12 nhận ra phụ đề sớm hơn 3,6 s.
                    grew = size > was and ln.rect.w > old.rect.w + 0.5 * h
                    if grew and (was >= 2 or _starts_with_word(ln.text, old.text)):
                        self._growths.append((now, ln.rect))
                elif was >= 2 and 0.7 * h <= rise <= 2.4 * h and size >= was - 1:
                    grown = sum(
                        abs(r.y - old.rect.y) <= 0.35 * h
                        and min(abs(r.x - old.rect.x), abs(r.x - ln.rect.x)) <= 0.6 * h
                        for _, r in self._growths
                    )
                    # Vừa nhảy lên vừa dài thêm: máy quét thưa (1,5-2 s một lần) ít khi thấy dòng
                    # dài thêm tại chỗ. Danh sách nhặt đồ, khung chat đẩy dòng lên nguyên vẹn.
                    if size > was and ln.rect.w > old.rect.w + 0.5 * h:
                        self._growths.append((now, old.rect))
                        grown += 1
                    if grown >= DETECT_GROWTHS or (grown and self._rolled(old, ln, lines, before)):
                        hit = (ln, old)
        self._rows = [
            r for r in self._rows if not any(_same_row(r[1].rect, ln.rect) for ln in lines)
        ] + [(now, ln) for ln in lines]
        if hit is None or _in_long_text(hit[0].rect, [*known, *(ln.rect for ln in lines)]):
            return CaptionScan(list(lines))
        top, bottom = hit
        self.area, self._height = top.rect.union(bottom.rect), top.rect.h
        self._seen_at = now
        self._rows, self._growths = [], []
        # Dòng vừa trôi khỏi hộp vẫn là đầu câu đang nói: đưa vào chuỗi trước.
        self._stream.feed([_row_text(r) for r in _rows(self._members(before))], now)
        found = self.scan(lines, [self.area], now)
        return CaptionScan(found.rest, found.area, found.unit, found.gone, started=True)


def _in_long_text(top: Rect, others: Sequence[Rect]) -> bool:
    """Dòng `top` nằm trong một đoạn nhiều dòng: trang web đang viết dần ra câu trả lời rồi tự cuộn
    cũng dài từng từ và nhảy lên, nhưng phía trên nó còn cả đoạn; hộp phụ đề chỉ có hai ba dòng."""
    above = sum(
        max(1, round((min(r.bottom, top.y) - r.y) / (1.5 * top.h)))
        for r in others
        if abs(r.x - top.x) <= top.h
        and r.y < top.y - 0.5 * top.h
        and r.bottom >= top.y - (MAX_ROWS + 1) * 1.5 * top.h
    )
    return above >= MAX_ROWS


def _same_row(a: Rect, b: Rect) -> bool:
    return abs(a.y - b.y) <= 0.5 * max(a.h, b.h) and a.x < b.right and b.x < a.right


def _rows(lines: Sequence[OcrLine]) -> list[list[OcrLine]]:
    """Gom các mảnh cùng hàng (OCR hay tách một dòng làm đôi), từ trên xuống, trái sang phải."""
    rows: list[list[OcrLine]] = []
    for ln in sorted(lines, key=lambda x: x.rect.y + x.rect.h / 2):
        mid = ln.rect.y + ln.rect.h / 2
        if rows and mid <= rows[-1][0].rect.y + 0.8 * rows[-1][0].rect.h:
            rows[-1].append(ln)
        else:
            rows.append([ln])
    return [sorted(r, key=lambda x: x.rect.x) for r in rows]


def _row_text(row: Sequence[OcrLine]) -> str:
    return " ".join(ln.text for ln in row)
