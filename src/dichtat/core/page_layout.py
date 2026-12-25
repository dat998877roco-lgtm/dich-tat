"""Đọc cách dàn trang của trang web, trang truyện chữ từ khung các dòng OCR.

`group_lines` cần biết hai điều mà một cặp dòng đứng riêng không nói được:

- Trang này giãn dòng bao nhiêu. Trang truyện hay đặt giãn dòng 1.8 đến 2.2 cỡ chữ, khoảng trống
  giữa hai dòng khi đó lớn hơn cả khoảng trống giữa hai đoạn ở trang khác. Độ giãn được đo từ
  những cặp dòng chắc chắn thuộc một đoạn: dòng trên chưa hết câu và chạy tới mép phải của cột.
- Dòng trên dừng lại vì hết chỗ hay vì hết đoạn. Trình duyệt chỉ xuống dòng khi từ kế tiếp không
  còn chỗ, nên từ đó vẫn vừa mà dòng đã dừng thì đoạn đã hết (tiêu đề, tên người viết, mục lục).

Ý tưởng đo độ giãn của chính trang lấy từ Hon-Lu/OverTranslate (MIT); mã viết lại từ đầu.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Sequence

from dichtat.core.models import OcrLine

# Bước dòng (đầu dòng này tới đầu dòng kia) lớn hơn độ giãn của trang chừng này lần là sang đoạn.
STEP_TOLERANCE = 1.28
# Bước dòng quá chừng này lần chiều cao chữ thì không coi là giãn dòng nữa.
MAX_STEP = 3.4
# Số cặp dòng chắc chắn cần có mới tin độ giãn đo được.
MIN_PAIRS = 2
_BULLET = re.compile(r"^(?:[•●○◦■□▪▶►※・·*–—-]\s*\S|\(?\d{1,3}[.)、]\s*\D)")


def _is_wide(ch: str) -> bool:
    code = ord(ch)
    return 0x2E80 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7A3 or 0xF900 <= code <= 0xFFEF


def _units(text: str) -> float:
    """Bề ngang ước lượng theo cỡ chữ: chữ Hán, Kana, Hangul 1; chữ Latin và dấu cách 0.5."""
    return sum(1.0 if _is_wide(ch) else 0.5 for ch in text)


def _first_word(text: str) -> str:
    """Phần đầu dòng mà trình duyệt không ngắt: một từ, hoặc hai chữ với tiếng Trung, Nhật, Hàn."""
    word = text.split(maxsplit=1)[0]
    return text[:2] if _is_wide(word[0]) else word


class LeadingMemory:
    """Độ giãn dòng đã đo ở các lần quét trước của cùng một cửa sổ, theo cỡ chữ.

    Khi trang cuộn, app chỉ đọc dải vừa lộ ra, có khi hai ba dòng, không đủ để tự đo."""

    SIZES = 6  # số cỡ chữ nhớ cùng lúc: bài viết, tiêu đề, cột bên

    def __init__(self) -> None:
        self._steps: list[tuple[int, float]] = []  # (chiều cao chữ, bước dòng), mới nhất ở cuối

    def learn(self, height: int, step: float) -> None:
        self._steps = [s for s in self._steps if not self._same(s[0], height)][-self.SIZES + 1 :]
        self._steps.append((height, step))

    def recall(self, height: int) -> float | None:
        return next((step for h, step in reversed(self._steps) if self._same(h, height)), None)

    @staticmethod
    def _same(a: int, b: int) -> bool:
        return max(a, b) <= 1.25 * max(1, min(a, b))


class PageLayout:
    """Số đo của một trang, tính một lần cho mọi dòng rồi hỏi theo từng cặp dòng."""

    def __init__(
        self,
        lines: Sequence[OcrLine],
        sentence_end: re.Pattern[str],
        memory: LeadingMemory | None = None,
    ) -> None:
        self._memory = memory
        self._lines = [ln for ln in lines if ln.text.strip()]
        self._sentence_end = sentence_end
        self._columns = {id(ln): self._column(ln) for ln in self._lines}
        self._early = {id(ln): self._ends_early(ln) for ln in self._lines}
        self._pairs = self._sure_pairs()

    # --- Hỏi theo cặp -------------------------------------------------------------------------

    def step_ok(self, prev: OcrLine, cur: OcrLine) -> bool | None:
        """Bước từ `prev` xuống `cur` có đúng độ giãn của trang không. None: trang chưa cho biết."""
        steps = [self._pairs[id(ln)] for ln in self._columns[id(prev)] if id(ln) in self._pairs]
        height = self._height(prev, cur)
        leading: float | None = None
        if len(steps) >= MIN_PAIRS:
            leading = statistics.median(steps)
            if self._memory is not None:
                self._memory.learn(height, leading)
        elif self._memory is not None and not self._in_list(prev):
            leading = self._memory.recall(height)
        return None if leading is None else self._step(prev, cur) <= STEP_TOLERANCE * leading

    def starts_paragraph(self, prev: OcrLine, cur: OcrLine) -> bool:
        """`cur` mở đoạn mới dù `prev` chưa có dấu hết câu: khác cỡ chữ, gạch đầu dòng, hoặc
        `prev` dừng khi vẫn còn chỗ cho từ đầu của `cur`."""
        text = cur.text.strip()
        if self._other_size(prev, cur) or _BULLET.match(text):
            return True
        if text[0].islower() or not self._could_start(text):
            return False  # chữ thường, dấu phẩy, ngoặc đóng đầu dòng: câu trên còn đang chạy
        if self._room(prev, max(self._right(prev), cur.rect.right), text):
            return not self._in_narrow_run(prev)
        # Danh sách (mục lục, menu): phần lớn các dòng quanh đây dừng sớm mà không có dấu hết câu
        # và hiếm dòng nào dài bằng `prev`, nên `prev` cũng là một mục, không phải dòng hết chỗ.
        return self._is_list_item(prev)

    def other_size(self, a: OcrLine, b: OcrLine) -> bool:
        """Hai dòng khác cỡ chữ (xem _other_size)."""
        return self._other_size(a, b)

    # --- Số đo --------------------------------------------------------------------------------

    @staticmethod
    def _height(a: OcrLine, b: OcrLine) -> int:
        return max(1, min(a.rect.h, b.rect.h))

    @staticmethod
    def _step(prev: OcrLine, cur: OcrLine) -> float:
        """Bước dòng, lấy theo tâm: khung sát nét cao thấp theo chữ có đuôi hay không. Dòng nằm
        cắt ngang mép dưới màn hình chỉ thấy nửa trên, tâm bị kéo lên: lấy theo mép trên."""
        if cur.rect.h < 0.85 * prev.rect.h:
            return cur.rect.y - prev.rect.y
        return (cur.rect.y + cur.rect.bottom - prev.rect.y - prev.rect.bottom) / 2

    @staticmethod
    def _could_start(text: str) -> bool:
        return text[0] not in ",.;:!?)]}»”’、。，．！？：；）」』】〉》…~"

    @staticmethod
    def _other_size(a: OcrLine, b: OcrLine) -> bool:
        """Khác cỡ chữ. Chiều cao một mình không đủ: khung sát nét của dòng không có chữ cao hay
        chữ có đuôi thấp hơn hẳn, nên hỏi thêm bề ngang trung bình của một chữ."""
        tall = max(a.rect.h, b.rect.h) / max(1, min(a.rect.h, b.rect.h))
        ua, ub = _units(a.text.strip()), _units(b.text.strip())
        if min(ua, ub) < 3:
            return tall > 1.6
        wa, wb = a.rect.w / ua, b.rect.w / ub
        if (a.rect.h > b.rect.h) != (wa > wb):
            return False
        wide = max(wa, wb) / max(0.1, min(wa, wb))
        return tall > 1.12 and wide > 1.12 and tall * wide > 1.5

    def _column(self, line: OcrLine) -> list[OcrLine]:
        """Các dòng cùng cột, cùng cỡ quanh `line` (kể cả nó)."""
        r, h = line.rect, max(1, line.rect.h)
        return [
            ln
            for ln in self._lines
            if abs(ln.rect.x - r.x) <= 2.5 * h
            and abs(ln.rect.y - r.y) <= 14 * h
            and 0.6 <= ln.rect.h / h <= 1.7
            and not self._other_size(line, ln)
        ]

    def _right(self, line: OcrLine) -> int:
        return max(ln.rect.right for ln in self._columns[id(line)])

    @staticmethod
    def _room(prev: OcrLine, right: int, next_text: str) -> bool:
        """Còn chỗ cho từ đầu của `next_text` sau `prev` không (chừa thêm một cỡ chữ)."""
        unit = prev.rect.w / max(1.0, _units(prev.text.strip()))
        return right - prev.rect.right > (_units(_first_word(next_text)) + 1.0) * unit

    @staticmethod
    def _ragged(line: OcrLine) -> float:
        """Mép phải của các dòng chạy hết chỗ lệch nhau tối đa chừng này: một từ, hoặc một chữ."""
        return (1.3 if _is_wide(line.text.strip()[-1]) else 2.2) * max(1, line.rect.h)

    def _edge_mates(self, line: OcrLine) -> int:
        """Số dòng khác cùng cột dừng ở cùng mép phải với `line`: chữ chạy hết bề ngang."""
        tol = self._ragged(line)
        return sum(
            ln is not line and abs(ln.rect.right - line.rect.right) <= tol
            for ln in self._columns[id(line)]
        )

    def _in_list(self, line: OcrLine) -> bool:
        """Quanh `line` phần lớn các dòng dừng sớm mà không có dấu hết câu: mục lục, menu."""
        near = self._unfinished(line)
        return len(near) >= 3 and sum(self._early[id(ln)] for ln in near) >= 0.6 * len(near)

    def _is_list_item(self, line: OcrLine) -> bool:
        few_mates = self._edge_mates(line) < max(1, 0.15 * len(self._unfinished(line)))
        return few_mates and self._in_list(line)

    def _unfinished(self, line: OcrLine) -> list[OcrLine]:
        """Các dòng khác cùng cột chưa có dấu hết câu."""
        return [
            ln
            for ln in self._columns[id(line)]
            if ln is not line and not self._sentence_end.search(ln.text.rstrip())
        ]

    def _in_narrow_run(self, line: OcrLine) -> bool:
        """`line` nằm trong ba dòng liền nhau dừng ở cùng một mép: chữ chạy cạnh ảnh hay khung chèn,
        cột ở đó hẹp hơn nên dòng nào cũng dừng trước mép phải của cả cột."""
        column = sorted(self._columns[id(line)], key=lambda ln: ln.rect.y)
        at = next(i for i, ln in enumerate(column) if ln is line)
        tol = self._ragged(line)
        for first in range(max(0, at - 2), min(at, len(column) - 3) + 1):
            rights = [ln.rect.right for ln in column[first : first + 3]]
            if max(rights) - min(rights) <= tol:
                return True
        return False

    def _below(self, line: OcrLine) -> OcrLine | None:
        below = [ln for ln in self._columns[id(line)] if ln.rect.y >= line.rect.y + line.rect.h / 2]
        return min(below, key=lambda ln: ln.rect.y, default=None)

    def _ends_early(self, line: OcrLine) -> bool:
        after = self._below(line)
        return after is not None and self._room(line, self._right(line), after.text.strip())

    def _sure_pairs(self) -> dict[int, float]:
        """Bước dòng của các cặp dòng chắc chắn cùng một đoạn, theo id của dòng trên."""
        out: dict[int, float] = {}
        for line in self._lines:
            cur = self._below(line)
            if cur is None or self._sentence_end.search(line.text.rstrip()):
                continue
            h, step = self._height(line, cur), self._step(line, cur)
            if (
                step <= MAX_STEP * h
                and not self._early[id(line)]
                and self._edge_mates(line)
                and not self._in_list(line)
                and not self._other_size(line, cur)
            ):
                out[id(line)] = step
        return out
