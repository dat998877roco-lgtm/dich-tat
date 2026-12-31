"""Gom các dòng OCR thành khối chữ có thứ tự đọc (hạng mục CP-03).

Hai dòng thuộc cùng khối khi:
- khoảng cách dọc giữa chúng nhỏ hơn `max_gap_ratio` lần chiều cao dòng, và
- chúng chồng nhau theo chiều ngang hoặc thẳng lề trái.

Thuật toán: sắp các dòng theo (y, x), rồi nối dòng vào khối gần nhất phía trên
nếu thỏa điều kiện. Độ phức tạp O(n * k) với k là số khối đang mở, đủ nhanh cho
vài trăm dòng mỗi khung hình.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from functools import reduce

import numpy as np

from dichtat.context.headings import is_chapter_heading
from dichtat.core.chat_log import ChatLog
from dichtat.core.columns import dated_rows, grid_cells, same_row, speech_rows
from dichtat.core.furigana import cover_furigana, reading_between, split_furigana
from dichtat.core.item_list import split_items
from dichtat.core.models import OcrLine, Rect, TextBlock
from dichtat.core.page_layout import LeadingMemory, PageLayout, other_size, text_units
from dichtat.core.tilt import group_tilted
from dichtat.core.two_scripts import own_half, script_of

# Ngôn ngữ viết liền không có dấu cách giữa các dòng.
_NO_SPACE_LANGS = ("zh", "ja")


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF  # Hiragana, Katakana
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified
        or 0xF900 <= code <= 0xFAFF  # CJK Compatibility
        or 0xFF00 <= code <= 0xFFEF  # Halfwidth/Fullwidth
    )


# OCR hay tách dấu câu khỏi chữ ("traveler ."): nối lại. Chỉ khi sau dấu là hết câu/khoảng trắng
# để không đụng tới số thập phân, giờ (1.5, 10:30) hay dấu ba chấm đầu câu.
_SPACE_BEFORE_PUNCT = re.compile(r"(?<=[^\s\d]) +([.,!?;:]+)(?=\s|$)")


def tidy_punctuation(text: str) -> str:
    return _SPACE_BEFORE_PUNCT.sub(r"\1", text)


def join_lines(lines: Sequence[str], lang: str | None = None) -> str:
    """Nối các dòng thành một đoạn. Tiếng Trung/Nhật nối liền, còn lại nối bằng dấu cách."""
    parts = [line.strip() for line in lines if line and line.strip()]
    if not parts:
        return ""
    no_space = lang is not None and lang.split("-")[0].lower() in _NO_SPACE_LANGS
    out = parts[0]
    for part in parts[1:]:
        if no_space or (_is_cjk_char(out[-1]) and _is_cjk_char(part[0])):
            out += part
        elif out.endswith("-") and not out.endswith(" -"):
            # Dòng kết thúc bằng gạch nối: nối liền và GIỮ gạch nối. Trình duyệt và game
            # hầu như không tự ngắt từ, nên gạch cuối dòng thường là từ ghép thật
            # ("real-" + "time" -> "real-time"); ngắt âm tiết hiếm gặp thì model vẫn hiểu.
            out = out + part
        else:
            out += " " + part
    return tidy_punctuation(out)


WIDE_GAP = 0.7  # rộng hơn dấu cách, tính theo chiều cao dòng


def merge_row_fragments(
    lines: Sequence[OcrLine],
    max_gap_ratio: float = 1.5,
    wide: set[int] | None = None,
    starts: set[int] | None = None,
) -> list[OcrLine]:
    """Gộp các mẩu nằm cùng một hàng, sát nhau thành một dòng.

    OCR đôi khi cắt một dòng thành nhiều mẩu khi chữ thưa (font đều nét như Notepad,
    giãn chữ trong game): "Hello there," | "traveler.". Hai mẩu được gộp khi chồng nhau
    theo chiều dọc ít nhất một nửa chiều cao, cao gần bằng nhau và cách nhau theo chiều
    ngang không quá max_gap_ratio lần chiều cao chữ (các cột giao diện cách xa hơn thế).

    wide: nhận id của các dòng gộp từ hai mẩu cách nhau rộng hơn một dấu cách (tên và giá trị trong
    bảng cài đặt: "Text speed   Fast").
    starts: id các mẩu mở đầu một lời thoại hay một tên, không nối vào mẩu bên trái. Id của dòng
    gộp từ các mẩu đó được thêm vào.
    """
    rows = sorted(lines, key=lambda ln: (ln.rect.x, ln.rect.y))
    merged: list[OcrLine] = []
    spread: list[bool] = []
    opening: list[bool] = []
    for line in rows:
        cur = line.rect
        target, apart = None, False
        opens = starts is not None and id(line) in starts
        for i, prev_line in enumerate(merged if not opens else ()):
            prev = prev_line.rect
            ref_h = max(1, min(prev.h, cur.h))
            v_overlap = min(prev.bottom, cur.bottom) - max(prev.y, cur.y)
            h_gap = cur.x - prev.right
            if (
                v_overlap >= 0.5 * ref_h
                and max(prev.h, cur.h) <= 1.6 * ref_h
                and -0.5 * ref_h <= h_gap <= max_gap_ratio * ref_h
            ):
                target, apart = i, h_gap >= WIDE_GAP * ref_h
                break
        if target is None:
            merged.append(line)
            spread.append(False)
            opening.append(opens)
        else:
            prev_line = merged[target]
            joined = join_lines([prev_line.text, line.text], prev_line.lang or line.lang)
            merged[target] = OcrLine(
                joined,
                prev_line.rect.union(cur),
                confidence=min(prev_line.confidence, line.confidence),
                lang=prev_line.lang or line.lang,
                icons=(*prev_line.icons, *line.icons),
            )
            spread[target] = spread[target] or apart
    if wide is not None:
        wide.update(id(ln) for ln, apart in zip(merged, spread, strict=True) if apart)
    if starts is not None:
        starts.update(id(ln) for ln, opens in zip(merged, opening, strict=True) if opens)
    return merged


@dataclass(slots=True)
class _OpenBlock:
    lines: list[OcrLine]
    rect: Rect

    @property
    def last(self) -> OcrLine:
        return self.lines[-1]


# Hết câu: dấu chấm/hỏi/than/hai chấm, có thể kèm ngoặc kép hay ngoặc đóng phía sau.
_SENTENCE_END = re.compile(r"[.!?:…。！？：][\"'”’」』)\]»]*$")
# Đọc trang (web, truyện): khối đã đủ chừng này dòng thì tách ở cuối câu kế tiếp, để mỗi đoạn gửi
# dịch ngắn và bản dịch về kịp trước khi trang cuộn qua. Laptop 24/12: trang truyện bị gom cả
# chục dòng thoại vào một khối 341 px, Ollama mất 10-17 giây mỗi khối.
READING_SPLIT_LINES = 4
# Dòng ghi chú đứng riêng trọn trong ngoặc vuông: nguồn ảnh, ghi chú người dịch.
_ASIDE = re.compile(r"\[[^\[\]]+\]")
READING_MAX_LINES = 10  # câu quá dài thì cắt hẳn ở đây


def _new_paragraph(block: _OpenBlock, line: OcrLine, page: PageLayout) -> bool:
    """Chế độ đọc trang: dòng `line` mở đoạn mới dù nằm sát khối (trang web thường không chừa
    khoảng trống giữa các đoạn, chỉ thụt đầu dòng hoặc dòng cuối đoạn ngắn)."""
    n = len(block.lines)
    if n >= READING_MAX_LINES:
        return True
    prev = block.last
    if any(is_chapter_heading(t) or _ASIDE.fullmatch(t.strip()) for t in (prev.text, line.text)):
        # Tiêu đề chương luôn đứng riêng. Laptop 25/12, sách Gutenberg: chú thích ảnh canh giữa
        # dính vào "CHAPTER III." canh giữa ngay dưới (28 -> 57 lần sau khi gom theo độ giãn
        # dòng của trang), tiêu đề dính vào đoạn đầu chương. Dòng ghi chú trọn trong ngoặc vuông
        # cũng vậy: 25 lần còn lại là chú thích ảnh dính "[Copyright 1894 by George Allen.]".
        return True
    ref_h = max(1, min(prev.rect.h, line.rect.h))
    centers = [ln.rect.x + ln.rect.w / 2 for ln in (*block.lines, line)]
    centred = max(centers) - min(centers) <= 0.6 * ref_h
    if not _SENTENCE_END.search(prev.text.rstrip()):
        # Dòng trước chưa hết câu: vẫn là một đoạn, trừ khi nó là tiêu đề, mục lục, tên người viết.
        return not centred and page.starts_paragraph(prev, line)
    if n >= READING_SPLIT_LINES:
        return True
    if centred:
        # Chữ canh giữa (bong bóng thoại truyện tranh, tiêu đề): lề trái lệch và dòng ngắn dài
        # là do canh giữa, không phải đoạn mới (thread nghiên cứu 24/12: bong bóng bị tách vụn).
        # Khác cỡ chữ (chú thích ảnh với tiêu đề, dòng bản quyền) thì vẫn là hai khối.
        return other_size(prev, line)
    if line.rect.x - block.rect.x >= ref_h:  # thụt đầu dòng
        return True
    right = max(block.rect.right, line.rect.right)
    width = right - min(block.rect.x, line.rect.x)
    return right - prev.rect.right > 0.2 * width  # dòng trước ngắn hẳn: dòng cuối đoạn


# Hai màu chữ (B, G, R) lệch tổng cộng quá chừng này là hai màu khác nhau: trắng với kem 69, trắng
# với xanh nhạt của ô tên 121, trắng với vàng 226.
INK_DIFFERENCE = 100
_LABEL = re.compile(r"^(?:【[^】]+】|［[^］]+］|\[[^\]]+\]|<[^>]+>|[?？]{2,}|.{1,20}[:：])$")

# Chữ trạng thái đứng riêng dưới nhãn của nó trong bảng thông tin game. Laptop 25/12, Master Duel:
# Windows OCR trả 'Currently Set' và 'Not Set' thành hai dòng cách nhau 10 px, cùng màu, cùng cỡ,
# và app gom thành một câu 'Currently Set Not Set'. Chỉ nhận dòng viết hoa chữ đầu, không dấu câu:
# dòng cuối của một câu bị ngắt ("...turn the light / on.") không bị tách.
_STATUS_VALUE = re.compile(
    r"(?:not set|unset|none|n/a|on|off|yes|no|locked|unlocked|enabled|disabled|default|auto|"
    r"unknown|empty|owned|not owned|cleared|not cleared|completed?|incomplete|available|"
    r"unavailable|not available|equipped|not equipped)",
    re.IGNORECASE,
)


def _is_status_value(text: str) -> bool:
    text = text.strip()
    return text[:1].isupper() and _STATUS_VALUE.fullmatch(text) is not None


# Tên hay tiêu đề viết hoa từng từ, tối đa ba từ: "Old Merchant", "Princess Lila".
_LATIN_NAME = re.compile(r"^[A-Z][\w.'’-]*(?: (?:of|the|[A-Z][\w.'’-]*)){0,3}$")

Ink = tuple[int, int, int]


def line_ink(frame: np.ndarray, rect: Rect) -> Ink | None:
    """Màu chữ (B, G, R) trong `rect` của khung hình BGR/BGRA; None khi không chắc.

    Nền là màu hay gặp nhất ở mép trên và mép dưới khung chữ, chữ là các điểm khác nền nhất."""
    h, w = frame.shape[:2]
    patch = frame[max(0, rect.y) : min(h, rect.bottom), max(0, rect.x) : min(w, rect.right), :3]
    if patch.shape[0] < 6 or patch.shape[1] < 6:
        return None
    patch = patch[:, :: max(1, patch.shape[1] // 200)].astype(np.int16)  # dòng dài: lấy thưa cột
    back = np.median(np.concatenate([patch[0], patch[-1]]), axis=0)
    far = np.abs(patch - back).sum(axis=2)
    peak = float(np.percentile(far, 98))
    if peak < 120:
        return None  # chữ chìm vào nền: màu đo được không tin được
    core = patch[far >= 0.8 * peak]
    if len(core) < 8:
        return None
    b, g, r = np.median(core, axis=0)
    return int(b), int(g), int(r)


def _new_item(
    block: _OpenBlock,
    line: OcrLine,
    ink: Callable[[OcrLine], Ink | None],
    wide: Collection[int] = (),
    split: Collection[int] = (),
) -> bool:
    """Khung thoại, bảng mô tả trong game: `line` là chữ khác loại với dòng trên (tên người nói với
    lời thoại, tên món đồ với mô tả). Dính nhau thì tên bị dịch như một phần của câu."""
    prev = block.last
    text = prev.text.strip()
    if _is_status_value(line.text) or _is_status_value(text):
        return True
    if id(prev) in wide and id(line) in wide:
        return True  # hai hàng liền nhau đều có tên bên trái, giá trị bên phải
    if id(prev) not in wide and id(line) in wide and _SENTENCE_END.search(text):
        return True  # hàng nút "Like   Reply" dưới một câu đã hết
    if id(line) in split and id(prev) not in split:
        return True
    if len(block.lines) == 1:
        if _LABEL.match(text):
            return True
        # Dòng đầu chỉ có một cái tên, dòng sau dài gấp ba và mở câu mới bằng chữ hoa.
        long_next = line.rect.w >= 3 * prev.rect.w and line.text.strip()[:1].isupper()
        if long_next and _LATIN_NAME.match(text):
            return True
    if other_size(prev, line):
        return True
    if min(text_units(prev.text), text_units(line.text)) < 1:
        return False  # một chữ Latin lẻ: màu đo được dễ sai
    a, b = ink(prev), ink(line)
    if a is None or b is None:
        return False
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) > INK_DIFFERENCE


def _belongs(
    block: _OpenBlock,
    line: OcrLine,
    max_gap_ratio: float,
    left_tol_ratio: float,
    page: PageLayout | None = None,
    ink: Callable[[OcrLine], Ink | None] | None = None,
    chat: ChatLog | None = None,
    wide: Collection[int] = (),
    starts: Collection[int] = (),
    split: Collection[int] = (),
    readings: Sequence[tuple[Rect, Rect]] = (),
) -> bool:
    prev = block.last.rect
    cur = line.rect
    ref_h = max(1, min(prev.h, cur.h))
    gap = cur.y - prev.bottom
    if reading := reading_between(prev, cur, readings):
        gap = min(gap, reading.y - prev.bottom)  # dòng giãn ra để chừa chỗ cho furigana
    if gap < -ref_h:
        return False
    if id(line) in starts:
        return False
    if chat is not None:
        if chat.opens(line):
            return False
        # Tên và lời nhắn hay khác màu nên không xét màu chữ như khung thoại.
        if (goes_on := chat.goes_on(block.lines, line)) is not None:
            return goes_on
    # Trang để đọc: so với độ giãn dòng của chính trang đó, không đo được mới dùng mức chung.
    fits = page.step_ok(block.last, line) if page is not None else None
    if not (gap <= max_gap_ratio * ref_h if fits is None else fits):
        return False
    # Chiều cao chữ chênh quá 2 lần thường là tiêu đề với nội dung: tách khối.
    if max(prev.h, cur.h) > 2.0 * ref_h:
        return False
    if page is not None and _new_paragraph(block, line, page):
        return False
    if page is None and ink is not None and _new_item(block, line, ink, wide, split):
        return False
    overlap = min(prev.right, cur.right) - max(prev.x, cur.x)
    if overlap > 0:
        return True
    return abs(cur.x - block.rect.x) <= left_tol_ratio * ref_h


def _airy(lines: Sequence[OcrLine], readings: Sequence[tuple[Rect, Rect]]) -> bool:
    pairs = zip(lines, lines[1:], strict=False)
    return any(reading_between(a.rect, b.rect, readings) for a, b in pairs)


def _is_vertical(line: OcrLine) -> bool:
    """Cột chữ dọc (truyện tranh, sách Nhật/Trung): khung cao hẳn và phần lớn là chữ Hán/Kana."""
    text = line.text.strip()
    if len(text) < 2 or line.rect.h < 1.5 * line.rect.w:
        return False
    return sum(_is_cjk_char(ch) for ch in text) * 2 >= len(text)


def _is_furigana(small: Rect, main: Rect) -> bool:
    """`small` là cột phiên âm nhỏ sát mép phải cột `main` (cách làm theo thread nghiên cứu
    truyện tranh, 24/12): hẹp hơn, không dài hơn, chồng nhau theo chiều dọc."""
    gap = small.x - main.right
    return (
        main.h > 1.5 * main.w
        and small.w < 0.72 * main.w
        and small.h <= main.h
        and -0.45 * main.w <= gap <= 0.5 * main.w
        and small.right > main.right
        and min(small.bottom, main.bottom) > max(small.y, main.y)
    )


def join_vertical(lines: Sequence[OcrLine]) -> str:
    """Ghép các cột của MỘT lời thoại chữ dọc: cột phải trước, trong cột từ trên xuống, bỏ
    furigana. Trước đây gom như chữ ngang nên "早く学校に行こう" thành "行こう学校に早く"."""
    items = [ln for ln in lines if ln.text.strip()]
    items = [
        ln for ln in items if not any(_is_furigana(ln.rect, o.rect) for o in items if o is not ln)
    ]
    columns: list[list[OcrLine]] = []
    for ln in sorted(items, key=lambda ln: -(ln.rect.x + ln.rect.right)):
        center = ln.rect.x + ln.rect.w / 2
        for col in columns:
            if any(o.rect.x <= center <= o.rect.right for o in col):
                col.append(ln)
                break
        else:
            columns.append([ln])
    return "".join(
        ln.text.strip() for col in columns for ln in sorted(col, key=lambda ln: ln.rect.y)
    )


def _group_vertical(lines: Sequence[OcrLine], lang: str | None) -> list[TextBlock]:
    """Gom các cột chữ dọc nằm sát nhau (cùng một lời thoại) thành khối, đọc từ phải sang."""
    blocks: list[_OpenBlock] = []
    for line in sorted(lines, key=lambda ln: -ln.rect.right):
        cur = line.rect
        target = None
        for block in blocks:
            r = block.rect
            w = max(1, min(cur.w, max(ln.rect.w for ln in block.lines)))  # furigana hẹp: bỏ qua
            gap = r.x - cur.right  # khoảng trống giữa cột mới (bên trái) và khối
            v_overlap = min(r.bottom, cur.bottom) - max(r.y, cur.y)
            if -0.5 * w <= gap <= 0.8 * w and v_overlap >= 0.3 * min(r.h, cur.h):
                target = block
                break
            same_col = min(r.right, cur.right) - max(r.x, cur.x) >= 0.5 * w
            if same_col and -w <= cur.y - r.bottom <= w:  # cột bị OCR cắt làm hai đoạn
                target = block
                break
        if target is None:
            blocks.append(_OpenBlock(lines=[line], rect=cur))
        else:
            target.lines.append(line)
            target.rect = target.rect.union(cur)
    out = []
    for block in blocks:
        block_lang = lang or next((ln.lang for ln in block.lines if ln.lang), None)
        text = join_vertical(block.lines)
        if text:
            out.append(
                TextBlock(lines=tuple(block.lines), rect=block.rect, text=text, lang=block_lang)
            )
    return out


def part_of(block: TextBlock, start: int, end: int) -> TextBlock:
    """Khối chỉ gồm các dòng `start` tới trước `end` của `block`."""
    lines = block.lines[start:end]
    text = join_lines([ln.text for ln in lines], block.lang)
    return TextBlock(lines, reduce(Rect.union, (ln.rect for ln in lines)), text, block.lang)


def _button_rows(rows: Sequence[OcrLine]) -> set[int]:
    """Id các dòng là một hàng nút nằm gọn dưới một dòng dài: "Back        Next" dưới lời hướng
    dẫn. Nút bên trái thẳng lề với đoạn văn nên trông như dòng cuối của đoạn."""
    out: set[int] = set()
    for line in rows:
        for other in rows:
            if other is line or not same_row(line, other):
                continue
            h = max(1, min(line.rect.h, other.rect.h))
            for above in rows:
                r = above.rect
                if (
                    0 <= line.rect.y - r.bottom <= 2 * h
                    and r.x - h <= min(line.rect.x, other.rect.x)
                    and max(line.rect.right, other.rect.right) <= r.right + h
                ):
                    out.add(id(line))
    return out


def _two_scripts(
    blocks: Sequence[_OpenBlock], lang: str
) -> tuple[list[TextBlock], list[_OpenBlock]]:
    """Tách ra các câu viết bằng hai thứ tiếng: (đoạn chỉ dịch nửa của `lang`, các khối còn lại).
    Hai nửa có thể đã nằm chung một khối, hay là hai khối vì khác cỡ chữ, khác màu."""
    found: list[TextBlock] = []
    rest: list[_OpenBlock] = []
    if len({script_of(ln.text) for b in blocks for ln in b.lines} - {None}) < 2:
        return found, list(blocks)
    waiting = sorted(blocks, key=lambda b: (b.rect.y, b.rect.x))
    while waiting:
        block = waiting.pop(0)
        choices = [(block, None)] + [
            (_OpenBlock(block.lines + b.lines, block.rect), b) for b in waiting
        ]
        for whole, second in choices:
            if (own := own_half(whole.lines, lang)) is None:
                continue
            rect = reduce(Rect.union, (ln.rect for ln in whole.lines))
            text = join_lines([ln.text for ln in own], lang)
            found.append(TextBlock(tuple(whole.lines), rect, text, lang, read=tuple(own)))
            if second is not None:
                waiting.remove(second)
            break
        else:
            rest.append(block)
    return found, rest


def group_lines(
    lines: Iterable[OcrLine],
    max_gap_ratio: float = 0.8,
    left_tol_ratio: float = 1.0,
    lang: str | None = None,
    reading: bool = False,
    leading: LeadingMemory | None = None,
    ink: Callable[[OcrLine], Ink | None] | None = None,
) -> list[TextBlock]:
    """Gom dòng thành khối, trả về theo thứ tự đọc (trên xuống, trái sang phải).

    reading: trang để đọc (web, truyện): tách thêm theo đoạn và theo câu, khối ngắn để dịch nhanh.
    leading: độ giãn dòng nhớ từ các lần quét trước của cùng cửa sổ (chỉ dùng khi reading).
    ink: hỏi màu chữ của một dòng, để tách tên người nói, tiêu đề khỏi lời thoại (chỉ dùng khi
        không phải reading). Không có thì chỉ xét khoảng cách như trước.
    """
    lines = [ln for ln in lines if ln.text.strip()]

    def straight(flat: list[OcrLine], source: Callable[[OcrLine], OcrLine]) -> list[TextBlock]:
        look = None if ink is None else (lambda ln: ink(source(ln)))
        return group_lines(flat, max_gap_ratio, left_tol_ratio, lang, reading, None, look)

    tilted, lines = group_tilted(lines, straight)
    readings: list[tuple[Rect, Rect]] = []
    if lang in (None, "ja"):
        lines, readings = split_furigana(lines)
    # Cột chữ dọc gom riêng: gộp theo hàng sẽ nối các cột cạnh nhau từ trái sang (sai thứ tự).
    vertical = [ln for ln in lines if _is_vertical(ln)]
    if vertical:
        lines = [ln for ln in lines if not _is_vertical(ln)]
    wide: set[int] = set()  # các hàng "tên   giá trị"
    game = not reading and ink is not None
    # Các dòng mở đầu một ô trong nhật ký hội thoại: tên, lời.
    starts = {id(ln) for pair in speech_rows(lines) for ln in pair} if game else set()
    if game:
        starts |= grid_cells(lines) | dated_rows(lines)
    rows = merge_row_fragments(lines, wide=wide, starts=starts)
    sorted_lines = sorted(rows, key=lambda ln: (ln.rect.y, ln.rect.x))
    page = PageLayout(sorted_lines, _SENTENCE_END, leading) if reading else None
    chat = ChatLog(sorted_lines) if game else None
    split = _button_rows(sorted_lines) if game else set()
    blocks: list[_OpenBlock] = []
    for line in sorted_lines:
        target: _OpenBlock | None = None
        best_gap: int | None = None
        for block in blocks:
            if _belongs(
                block,
                line,
                max_gap_ratio,
                left_tol_ratio,
                page,
                ink,
                chat,
                wide,
                starts,
                split,
                readings,
            ):
                gap = line.rect.y - block.last.rect.bottom
                if best_gap is None or gap < best_gap:
                    target, best_gap = block, gap
        if target is None:
            blocks.append(_OpenBlock(lines=[line], rect=line.rect))
        else:
            target.lines.append(line)
            target.rect = target.rect.union(line.rect)

    result: list[TextBlock] = []
    if chat is not None:
        talk = [b for b in blocks if chat.opens(b.lines[0])]
        rest = [b for b in blocks if not chat.opens(b.lines[0])]
        if lang is not None:
            result, rest = _two_scripts(rest, lang)
        blocks = talk + [
            _OpenBlock(lines=part, rect=reduce(Rect.union, (ln.rect for ln in part)))
            for block in rest
            for part in split_items(block.lines, _airy(block.lines, readings))
        ]
    for block in blocks:
        block_lang = lang or next((ln.lang for ln in block.lines if ln.lang), None)
        text = join_lines([ln.text for ln in block.lines], block_lang)
        result.append(
            TextBlock(lines=tuple(block.lines), rect=block.rect, text=text, lang=block_lang)
        )
    result.sort(key=lambda b: (b.rect.y, b.rect.x))
    if vertical:
        result += _group_vertical(vertical, lang)
    if tilted:
        result += tilted
    if readings:
        result = cover_furigana(result, readings)
    if vertical or tilted or readings:
        result.sort(key=lambda b: (b.rect.y, b.rect.x))
    return result
