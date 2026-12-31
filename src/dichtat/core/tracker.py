"""Theo dõi vùng chữ qua các khung hình và chặn kết quả dịch lỗi thời (GT-B).

Mỗi khung hình, pipeline đưa danh sách TextBlock mới vào `RegionTracker.update()`.
Tracker ghép khối mới với vùng cũ theo độ chồng (IoU):
- Ghép được, chữ không đổi  -> giữ nguyên region_id, version và cả khung (trừ khi chữ dời
  chỗ thật), để chữ dịch không xê dịch theo sai số vài pixel của OCR.
- Ghép được, chữ đổi nhiều  -> giữ region_id, tăng version ngay (chuyển cảnh, câu thoại mới).
- Ghép được, chữ đổi chút ít -> chờ lần quét sau thấy lại đúng chữ đó mới tăng version. Nền
  động của game (hạt sáng, vệt sáng quét qua nút) làm OCR đọc lệch vài ký tự ở mỗi lần quét;
  trước đây mỗi lần lệch là một lần xoá bản dịch rồi dịch lại, chữ dịch chớp liên tục và bản
  dịch về tới nơi bị bỏ vì chữ "đã đổi". Khi chữ đổi chút ít thật, bản dịch cũ vẫn hiện tới
  khi có bản dịch mới.
- Không ghép được           -> vùng mới.
- Vùng cũ không còn thấy    -> nếu ảnh chỗ đó gần như không đổi thì coi là OCR sót, giữ lại;
  ảnh đổi hẳn (chữ biến mất) thì xoá ngay; còn lại đếm số khung vắng mặt, quá ngưỡng thì xóa.

Kết quả dịch trả về được kiểm tra bằng `accept()`: chỉ nhận khi vùng còn tồn tại
và version khớp version hiện tại. Nhờ vậy bản dịch cũ không bao giờ đè bản mới.
"""

from __future__ import annotations

import difflib
import math
import re
import threading
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum

from dichtat.context.heard_names import common_words
from dichtat.context.normalize import loose_key, normalize_text, number_marks
from dichtat.core.alignment import lines_align, row_count, row_rects
from dichtat.core.bullets import SOLID_MARKS
from dichtat.core.models import Rect, TextBlock, TextRegion, Translation


class Presence(Enum):
    """Ảnh tại chỗ một vùng chữ mà OCR lần này không thấy."""

    SAME = "same"  # gần như không đổi: OCR sót, chữ vẫn ở đó
    GONE = "gone"  # đổi hẳn: chữ đã biến mất
    CHANGED = "changed"  # đổi rõ nhưng chưa hẳn (nền động lướt qua, hoặc chữ vừa đi mất)
    UNSURE = "unsure"  # không có ảnh cũ để so


@dataclass(frozen=True, slots=True)
class TrackerUpdate:
    """Kết quả một lần update: vùng cần dịch, vùng đã biến mất, vùng đã thấy lần này."""

    changed: tuple[TextRegion, ...]
    removed: tuple[int, ...]
    seen: tuple[int, ...] = ()


# Hai chữ giống nhau từ mức này trở lên (so khóa lỏng) là "đổi chút ít": chờ xác nhận.
MINOR_CHANGE_RATIO = 0.7
ROW_ALIKE = 0.6  # ảnh cả vùng vẫn y cũ nên hàng đọc lại được lệch nhiều hơn thường
LOST_ROWS = 0.8  # khối còn không quá chừng này phần chữ của vùng thì coi là sót hàng
CLEAR_MIN = 3  # vùng có từ chừng này từ tiếng Anh thật thì mới so lần đọc nào hỏng hơn
WORSE_SEEN = 4  # lần đọc hỏng hơn mà lặp lại y hệt chừng này lần liền thì tin nó
_WORD = re.compile(r"[a-z]{2,}")
# Con số đứng riêng. Chữ số nằm trong chữ rác ("Dest±'0y") hay mở đầu bằng 0 ("01315") là OCR đọc
# hỏng, không phải chỉ số vừa đổi.
_NUMBER = re.compile(r"(?<!\w)(?:0|[1-9]\d*)(?!\w)")
MINOR_LINE_KEY = 8  # dòng ngắn hơn (khóa lỏng) không xét riêng: OCR lệch một chữ là đổi nửa dòng


# Ký tự OCR hay đọc lẫn nhau trên chữ game (nền động, phông cách điệu): Master Duel 24/12 đọc
# "LP 8000" lúc thành "LP BOOO", "ZS" thành "ts", làm bản dịch chớp 56 lần trong 6 phút.
_CONFUSABLE = str.maketrans({"o": "0", "b": "8", "s": "5", "i": "1", "l": "1", "z": "2", "t": "2"})
KNOWN_TEXTS_MAX = 6  # số chữ cũ (và bản dịch) mỗi vùng còn nhớ để OCR đọc lật lại thì hiện ngay
# Vùng cũ mà lần quét này OCR thấy chữ khác phủ từ chừng này diện tích trở lên: chữ cũ đã đi,
# dù ảnh thu nhỏ chỗ đó trông "như cũ" (đoạn văn nhiều dòng trông na ná nhau khi thu nhỏ).
COVERED_GONE = 0.5
# Đoạn chữ dài (khóa lỏng từ chừng này ký tự) đọc lại ở chỗ mới khác vài ký tự vẫn là cùng đoạn.
LONG_KEY = 30
# Vùng chỉ còn được giữ nhờ một mảnh chữ của nó: khối chữ khác (từ chừng này chữ cái, không phải
# mảnh của vùng) nằm trong khung vùng từ chừng này phần diện tích của khối thì vùng đã lỗi thời.
OTHER_TEXT_LETTERS = 3
OTHER_TEXT_INSIDE = 0.8
ABSORB_INSIDE = (
    0.8  # vùng cũ nằm trong khối vừa đọc từ chừng này diện tích: xem có phải mảnh của nó
)


def _same_row(a: Rect, b: Rect) -> bool:
    """Hai khung nằm trên cùng một hàng chữ (chồng nhau theo chiều dọc từ nửa chiều cao)."""
    return min(a.bottom, b.bottom) - max(a.y, b.y) >= 0.5 * min(a.h, b.h)


def ocr_key(text: str) -> str:
    """Khóa lỏng coi các ký tự OCR hay lẫn là một: "LP BOOO" và "LP 8000" cùng khóa."""
    return loose_key(text).translate(_CONFUSABLE)


def known_key(text: str) -> str:
    """Khóa của chữ một vùng từng mang: khóa lỏng, kèm dấu của con số nếu có."""
    return f"{loose_key(text)}\u241f{number_marks(text)}"


def same_reading(a: str, b: str) -> bool:
    """Hai lần đọc cùng một dòng chữ: chỉ khác dấu câu hay ký tự OCR hay lẫn. "ATK +5" và "ATK -5"
    thì không: chỉ số đổi ngay tại chỗ, giữ bản dịch cũ là sai giá trị."""
    return ocr_key(a) == ocr_key(b) and number_marks(a) == number_marks(b)


# Biểu tượng cạnh nhãn (nút Solo có hình người) lúc OCR đọc thành một ký tự lạ, lúc không: vết
# Master Duel 24/12, 'I SOLO' <-> 'SOLO' làm khung đổi qua lại 3 lần. Khung hai cách đọc trùng nhau
# từ mức này trở lên thì coi là cùng nhãn.
ICON_FLIP_IOU = 0.5
ROLL_ROWS = 2  # hộp phụ đề chạy chữ có hai dòng


def icon_affix(longer: str, shorter: str) -> bool:
    """`longer` là `shorter` cộng thêm một ký tự lẻ (không phải chữ số) ở đầu hoặc cuối, cách bởi
    khoảng trắng: thường là biểu tượng OCR đọc nhầm thành chữ. Phần chung phải có từ 3 chữ cái."""
    a, b = longer.split(), shorter.split()
    if len(a) != len(b) + 1 or sum(ch.isalpha() for ch in shorter) < 3:
        return False
    for extra, rest in ((a[0], a[1:]), (a[-1], a[:-1])):
        if len(extra) == 1 and not extra.isdigit() and ocr_key(" ".join(rest)) == ocr_key(shorter):
            return True
    return False


def is_minor_change(old: str, new: str, new_lines: Sequence[str] = ()) -> bool:
    """Chữ mới chỉ khác chữ cũ chút ít: OCR đọc lệch vài ký tự, hoặc thêm/bớt một phần
    (OCR lúc gộp lúc tách hai dòng gần nhau, chữ đang hiện dần từng ký tự).

    new_lines: các dòng của chữ mới. Khối nhiều dòng mà có một dòng thay hẳn câu khác thì không
    phải đổi chút ít, dù phần còn lại giống hệt: game_sim 25/12, mô tả hai dòng đổi dòng đầu
    ("Learn the story of each archetype" thành "Clear gates to earn more rewards"), tỉ lệ giống
    0,74 nên bản dịch cũ nằm lại 2,75 s."""
    a, b = loose_key(old), loose_key(new)
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    if len(new_lines) >= 2:
        for line in new_lines:
            key = loose_key(line)
            if len(key) >= MINOR_LINE_KEY and not fuzzy_contains(key, a):
                return False
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= MINOR_CHANGE_RATIO


def _half_inside(rect: Rect, box: Rect) -> bool:
    common = rect.intersection(box)
    return common is not None and 2 * common.area >= rect.area


def _clear_words(text: str) -> int:
    common = common_words()
    return sum(1 for w in _WORD.findall(text.lower()) if w in common)


def _worse_reading(region: TextRegion, block: TextBlock) -> bool:
    """Lần đọc này là chữ của vùng nhưng hỏng hơn: ít từ tiếng Anh thật hơn ("If you control no
    face-up cards" thành "if you cont roi no cal"). Đọc ra y hệt nhiều lần liền thì tin là chữ đã
    đổi; đọc hỏng thì mỗi lần một khác. Con số khác đi thì không xét: chỉ số vừa đổi."""
    old, new = region.source_text, block.text
    clear = _clear_words(old)
    if clear < CLEAR_MIN or _clear_words(new) >= clear or same_reading(old, new):
        return False
    if not set(_NUMBER.findall(new)) <= set(_NUMBER.findall(old)):
        return False
    a, b = loose_key(old), loose_key(new)
    matcher = difflib.SequenceMatcher(None, b, a, autojunk=False)
    if not b or sum(m.size for m in matcher.get_matching_blocks()) < ROW_ALIKE * len(b):
        return False
    if known_key(region.worse_text or "") == known_key(new):
        region.worse_count += 1
    else:
        region.worse_text, region.worse_count = new, 1
    return region.worse_count < WORSE_SEEN


def _joined_items(region: TextRegion, pieces: Sequence[TextBlock]) -> bool:
    """Vùng là lời dẫn dính với mục "● ..." (lần quét đầu chỉ thấy một dấu), giờ đọc rời ra được."""
    own = region.source_text.lstrip()
    return len(pieces) > 1 and any(
        b.text[:1] in SOLID_MARKS and own[:1] != b.text[:1] and b.text[:1] in own for b in pieces
    )


def _lost_rows(region: TextRegion, block: TextBlock, blocks: Sequence[TextBlock]) -> bool:
    """Khối chỉ là vài hàng của vùng nhiều hàng: phần còn lại OCR lần này không đọc được.

    Khối khác cũng nằm trong vùng thì phần còn lại vẫn đọc được: vùng đang gộp nhầm, để tách ra."""
    if region.rows < 2 or not block.lines or row_count(block.lines) >= region.rows:
        return False
    if any(b is not block and _half_inside(b.rect, region.rect) for b in blocks):
        return False
    own, key = loose_key(region.source_text), loose_key(block.text)
    return 2 <= len(key) <= LOST_ROWS * len(own) and fuzzy_contains(key, own, ROW_ALIKE)


def fuzzy_contains(small: str, big: str, share: float = 0.8) -> bool:
    """Khóa lỏng `small` nằm trong `big`, cho phép OCR đọc lệch vài ký tự."""
    if not small:
        return True
    if small in big:
        return True
    sm = difflib.SequenceMatcher(None, small, big, autojunk=False)
    return sum(b.size for b in sm.get_matching_blocks()) >= share * len(small)


def similar_long(a: str, b: str) -> bool:
    """Hai khóa lỏng dài là cùng một đoạn chữ đọc lệch vài ký tự (OCR đọc lại đoạn văn vừa cuộn).
    So bộ 4 ký tự liền nhau (nhanh với đoạn 2.000 ký tự, difflib thì chậm)."""
    if len(a) < LONG_KEY or len(b) < LONG_KEY or min(len(a), len(b)) < 0.85 * max(len(a), len(b)):
        return False
    ga = {a[i : i + 4] for i in range(len(a) - 3)}
    gb = {b[i : i + 4] for i in range(len(b) - 3)}
    return len(ga & gb) >= 0.7 * len(ga | gb)


def holds_text(big: str, small: str) -> bool:
    """Khóa lỏng `big` chứa chữ `small` (cho phép đọc lệch). Đoạn dài so bộ 4 ký tự cho nhanh."""
    if not small or small in big:
        return True
    if len(small) < LONG_KEY:
        return fuzzy_contains(small, big)
    gs = {small[i : i + 4] for i in range(len(small) - 3)}
    gb = {big[i : i + 4] for i in range(len(big) - 3)}
    return len(gs & gb) >= 0.8 * len(gs)


def covered_by_other_text(region: TextRegion, blocks: Iterable[tuple[Rect, str]]) -> float:
    """Phần vùng bị các khối chữ KHÁC phủ: theo diện tích cộng dồn, hoặc theo chiều cao (hợp các
    dải dòng của khối nằm trong bề ngang vùng; dòng cuối đoạn ngắn làm diện tích nhỏ đi dù chữ đã
    phủ kín chiều cao). Khối có chứa chữ của vùng (OCR gộp hai nút gần nhau) không tính."""
    own = loose_key(region.source_text)
    rr = region.rect
    total = 0
    spans: list[tuple[int, int]] = []
    for rect, key in blocks:
        inter = rr.intersection(rect)
        if inter is None or holds_text(key, own):
            continue
        total += inter.area
        if inter.w >= 0.5 * min(rect.w, rr.w):
            spans.append((inter.y, inter.bottom))
    rows = 0
    end = rr.y
    for top, bottom in sorted(spans):
        top = max(top, end)
        if bottom > top:
            rows += bottom - top
            end = bottom
    return min(1.0, max(total / max(1, rr.area), rows / max(1, rr.h)))


def overlap(a: Rect, b: Rect) -> float:
    """Phần chồng nhau so với khung nhỏ hơn (1.0 = khung nhỏ nằm trọn trong khung lớn)."""
    inter = a.intersection(b)
    if inter is None:
        return 0.0
    return inter.area / max(1, min(a.area, b.area))


def rect_moved(old: Rect, new: Rect, tight: bool = False) -> bool:
    """Chữ không đổi mà khung dời chỗ thật (cuộn danh sách, cửa sổ con trượt vào).

    Dời thật thì hai mép cùng dịch về một phía quá sai số. Khung chỉ to ra hay nhỏ lại chút ít
    (OCR lúc ôm thêm vệt sáng, dấu câu cuối dòng, lúc không) là sai số OCR: giữ khung cũ để chữ
    dịch không nhảy. Khung to/nhỏ gấp đôi trở lên thì khung cũ đọc sai (nút hai dòng mới đọc
    được một dòng): lấy khung mới.

    `tight`: lần đọc lại ngay sau khi chữ vừa dời (menu vừa trượt xong): sai số nhỏ hơn để
    khung che khớp đúng chỗ chữ dừng. Còn lại sai số lớn để chữ dịch đứng yên.
    """
    tol = max(4.0, (0.15 if tight else 0.3) * min(old.h, new.h))
    dx0, dx1 = new.x - old.x, new.right - old.right
    dy0, dy1 = new.y - old.y, new.bottom - old.bottom
    shift_x = abs(dx0) > tol and abs(dx1) > tol and dx0 * dx1 > 0
    shift_y = abs(dy0) > tol and abs(dy1) > tol and dy0 * dy1 > 0
    resized = abs(new.h - old.h) > 0.5 * max(old.h, new.h) or abs(new.w - old.w) > 0.5 * max(
        old.w, new.w
    )
    return shift_x or shift_y or resized


class RegionTracker:
    def __init__(
        self, iou_threshold: float = 0.3, max_missed_frames: int = 2, confirm_minor: int = 2
    ) -> None:
        if not 0.0 < iou_threshold <= 1.0:
            raise ValueError("iou_threshold phải nằm trong (0, 1]")
        if max_missed_frames < 0:
            raise ValueError("max_missed_frames không được âm")
        if confirm_minor < 1:
            raise ValueError("confirm_minor phải >= 1")
        self._iou_threshold = iou_threshold
        self._max_missed = max_missed_frames
        self._confirm_minor = confirm_minor
        self._regions: dict[int, TextRegion] = {}
        self._next_id = 1
        self._lock = threading.Lock()

    # ----- đọc trạng thái -----
    def regions(self) -> list[TextRegion]:
        with self._lock:
            return sorted(self._regions.values(), key=lambda r: (r.rect.y, r.rect.x))

    def get(self, region_id: int) -> TextRegion | None:
        with self._lock:
            return self._regions.get(region_id)

    def pending_rects(self) -> list[Rect]:
        """Khung các vùng đang chờ xác nhận (chữ đổi chút ít, hoặc lần trước OCR không thấy):
        lần quét sau phải đọc lại kể cả khi ảnh chỗ đó không đổi. Nếu không, chữ đổi thật sẽ
        không bao giờ được nhận, và bản dịch của chữ đã mất nằm lại mãi khi màn hình đứng yên."""
        with self._lock:
            out = []
            for r in self._regions.values():
                if r.rolling or (r.pending_text is None and r.missed_frames <= 0 and not r.fresh):
                    continue
                rect = r.rect
                if r.pending_text is not None and r.pending_rect is not None:
                    # Đọc cả chỗ khối chờ xác nhận nằm: đoạn văn đang lộ dần ở mép dưới (mô phỏng
                    # đọc web 24/12) được đọc thêm dòng, mà lần xác nhận chỉ đọc khung cũ nên
                    # thấy lại đúng chữ cũ, xoá chờ: phần sau của đoạn không bao giờ được dịch.
                    p = r.pending_rect
                    x0, y0 = min(rect.x, p.x), min(rect.y, p.y)
                    rect = Rect(
                        x0, y0, max(rect.right, p.right) - x0, max(rect.bottom, p.bottom) - y0
                    )
                out.append(rect)
            return out

    def clear(self) -> list[int]:
        """Xóa toàn bộ vùng (khi tắt Game Translator). Trả về id đã xóa."""
        with self._lock:
            removed = list(self._regions)
            self._regions.clear()
            return removed

    # ----- cập nhật theo khung hình -----
    def update(
        self,
        blocks: Iterable[TextBlock],
        scanned_areas: Sequence[Rect] | None = None,
        presence: Callable[[TextRegion], Presence] | None = None,
        doubtful: Collection[int] = (),
    ) -> TrackerUpdate:
        """Ghép khối mới với vùng cũ.

        `scanned_areas`: nếu chỉ OCR một phần màn hình (các vùng thay đổi), chỉ những vùng
        cũ chạm vào các phần đó mới bị coi là vắng mặt. Vùng ở chỗ khác giữ nguyên.
        None = đã quét toàn bộ.
        `presence`: xem ảnh tại chỗ một vùng cũ mà OCR không thấy (None = không xem).
        `doubtful`: vùng không chắc còn ở chỗ cũ (trang vừa cuộn mà vùng không dời theo được):
        không được giữ lại nhờ khối mới "là một mảnh" của nó, OCR không thấy lại thì bỏ.
        """
        blocks = list(blocks)
        read = [(b.rect, loose_key(b.text)) for b in blocks if normalize_text(b.text)]
        with self._lock:
            changed: list[TextRegion] = []
            matched: set[int] = set()
            removed_now: list[int] = []
            candidates = [r for r in self._regions.values() if not r.rolling]

            unplaced: list[TextBlock] = []
            paired: list[tuple[TextRegion, TextBlock, Rect]] = []  # kèm khung trước đó
            parts: dict[int, list[TextBlock]] = {}  # vùng -> các khối chỉ là mảnh chữ của nó
            for block in blocks:
                key = normalize_text(block.text)
                if not key:
                    continue
                region = self._best_match(block.rect, candidates, matched)
                if region is None:
                    kept = self._regroup(
                        block, candidates, removed_now, matched, doubtful, parts, presence
                    )
                    if kept is not None:
                        # OCR lúc gộp lúc tách các dòng gần nhau: khối này chỉ là các vùng đã có
                        # gộp lại, hoặc một mảnh của vùng đã có. Giữ nguyên các vùng cũ.
                        for r in kept:
                            r.missed_frames = 0
                            r.fresh = r.sliding = False
                            matched.add(r.region_id)
                        continue
                    unplaced.append(block)
                    continue
                if presence is not None and _lost_rows(region, block, blocks):
                    if presence(region) is Presence.SAME:
                        # OCR lần này sót hàng, ảnh cả vùng vẫn y cũ: giữ vùng.
                        region.missed_frames = 0
                        region.pending_text, region.pending_count = None, 0
                        region.fresh = region.sliding = False
                        matched.add(region.region_id)
                        continue
                if (
                    presence is not None
                    and _worse_reading(region, block)
                    and presence(region) is Presence.SAME
                ):
                    # Ảnh vẫn y cũ mà chữ đọc ra hỏng hơn: giữ chữ và khung của lần đọc tốt.
                    region.missed_frames = 0
                    region.fresh = region.sliding = False
                    matched.add(region.region_id)
                    continue
                paired.append((region, block, region.rect))
                tight = region.sliding
                region.fresh = region.sliding = False
                if self._apply(region, block, tight):
                    changed.append(region)
                region.missed_frames = 0
                matched.add(region.region_id)

            for region, block, old_rect in paired:
                self._absorb(region, block, old_rect, candidates, matched, removed_now)

            for block in unplaced:
                # Chữ cũ dời chỗ (menu trượt vào, danh sách cuộn): dời luôn vùng cũ cùng chữ,
                # giữ bản dịch, thay vì tạo vùng mới trong khi bản dịch ở chỗ cũ còn nằm lại.
                # Chỉ xét vùng lần này không ghép được khối nào: hai nút "OK" cùng hiện thì mỗi
                # nút đã ghép với khung của nó, không bị dời nhầm.
                region = self._moved_text(block, candidates, matched, removed_now)
                if region is not None:
                    region.rect, region.tilt = block.rect, block.tilt
                    region.pending_text, region.pending_count = None, 0
                    region.fresh = region.sliding = True  # có thể còn trượt: đọc lại chỗ dừng
                else:
                    region = self._add(block)
                    changed.append(region)
                region.missed_frames = 0
                matched.add(region.region_id)

            for rid, pieces in parts.items():
                # Vùng chỉ còn được giữ nhờ một mảnh chữ của nó, mà trong khung vùng lại có chữ
                # khác hẳn: một dòng của đoạn OCR gộp đã đổi (cảnh game giả 24/12: tiêu đề và hai
                # dòng mô tả gộp một vùng, một dòng đổi thì bản dịch cũ của cả đoạn nằm lại 4,5 s
                # cạnh bản dịch dòng mới). Bỏ vùng cũ; các mảnh còn đúng thành vùng mới.
                region = self._regions.get(rid)
                if region is None or not (
                    _joined_items(region, pieces) or self._holds_other_text(region, blocks, pieces)
                ):
                    continue
                del self._regions[rid]
                removed_now.append(rid)
                matched.discard(rid)
                for block in pieces:
                    fresh = self._add(block)
                    changed.append(fresh)
                    matched.add(fresh.region_id)

            removed: list[int] = list(removed_now)
            for region in candidates:
                if region.region_id in matched or region.region_id in removed_now:
                    continue
                if region.region_id in doubtful:
                    del self._regions[region.region_id]
                    removed.append(region.region_id)
                    continue
                if scanned_areas is not None and not any(
                    area.intersection(region.rect) is not None for area in scanned_areas
                ):
                    continue
                if covered_by_other_text(region, read) >= COVERED_GONE:
                    # Chỗ đó giờ là chữ khác (trang đã cuộn đi, cảnh đã đổi): bỏ ngay vùng cũ,
                    # không tin ảnh thu nhỏ (laptop 24/12: đoạn văn cũ nằm đè 7 giây sau cuộn).
                    del self._regions[region.region_id]
                    removed.append(region.region_id)
                    continue
                seen = presence(region) if presence is not None else Presence.UNSURE
                if seen is Presence.SAME:
                    region.missed_frames = 0
                    region.fresh = region.sliding = False
                    matched.add(region.region_id)
                    continue
                region.missed_frames += 1
                # Ảnh chỗ đó đã đổi rõ mà hai lần đọc liền không thấy chữ: chữ đã đi (nền động
                # làm OCR sót một lần thì lần sau vẫn thấy lại).
                limit = 2 if seen is Presence.CHANGED else self._max_missed + 1
                if seen is Presence.GONE or region.missed_frames >= limit:
                    del self._regions[region.region_id]
                    removed.append(region.region_id)

            return TrackerUpdate(
                changed=tuple(changed), removed=tuple(removed), seen=tuple(sorted(matched))
            )

    def roll(
        self, region_id: int | None, rect: Rect, text: str, partial: bool, lang: str | None = None
    ) -> TextRegion:
        """Đặt lời mới cho hộp phụ đề chạy chữ (tạo vùng nếu chưa có). Bản dịch của lời trước vẫn
        hiện tới khi lời mới có bản dịch: lời mới thường là câu đó dài thêm."""
        with self._lock:
            region = self._regions.get(region_id) if region_id is not None else None
            if region is None:
                region = self._add(TextBlock((), rect, text, lang))
                region.rolling, region.fresh = True, False
                region.rows = ROLL_ROWS
            else:
                region.stale_text = region.display_text
                region.source_text = text
                region.version += 1
                region.translated_text = None
                region.draft = False
            region.rect, region.partial = rect, partial
            return region

    def _add(self, block: TextBlock) -> TextRegion:
        region = TextRegion(
            region_id=self._next_id,
            rect=block.rect,
            source_text=block.text,
            lang=block.lang,
            align=lines_align(block.lines),
            rows=row_count(block.lines),
            row_rects=row_rects(block.lines, block.rect),
            tilt=block.tilt,
        )
        self._next_id += 1
        self._regions[region.region_id] = region
        return region

    def _absorb(
        self,
        region: TextRegion,
        block: TextBlock,
        old_rect: Rect,
        candidates: list[TextRegion],
        matched: set[int],
        removed_now: list[int],
    ) -> None:
        """`region` vừa nhận chữ của `block`. Vùng cũ khác nằm trong khối đó, chữ cũng nằm trong chữ
        của khối, là một dòng của nó: lần quét trước OCR đọc mỗi dòng một vùng, nay gộp cả câu.
        Không bỏ thì vùng thừa còn mãi (ảnh chỗ đó không đổi, chữ không phải "chữ khác") và nằm dưới
        bản dịch cả câu. Trong lúc chờ bản dịch cả câu, ghép bản dịch cũ của các dòng để hiện tạm:
        game_sim 25/12, cảnh "play": phụ đề hai dòng mất bản dịch dòng dưới 2,75 s."""
        if ocr_key(region.source_text) != ocr_key(block.text):
            return  # còn chờ xác nhận, hoặc giữ chữ cũ
        key = loose_key(block.text)
        shown = [(old_rect.y, region.stale_text)]
        for r in candidates:
            if r is region or r.region_id in matched or r.region_id in removed_now:
                continue
            inter = r.rect.intersection(block.rect)
            if inter is None or inter.area < ABSORB_INSIDE * r.rect.area:
                continue
            own = loose_key(r.source_text)
            # Hàng đầu của chính mục "● ..." này thì bỏ luôn: không có lần quét nào nữa để gộp sau,
            # hai bản dịch sẽ nằm đè nhau (laptop 31/12, mô tả lá bài, khoảng 4 s).
            same_item = r.source_text[:1] in SOLID_MARKS and r.source_text[:1] == block.text[:1]
            if region.needs_translation and r.display_text is None and not same_item:
                continue  # cả hai chưa có gì để hiện: bản dịch của dòng này có thể đang về
            if 2 <= len(own) < len(key) and holds_text(key, own):
                # Mẩu cùng hàng là nửa từ OCR đọc vỡ ('Mi' + 'Ions' của 'Missions', laptop 25/12):
                # bỏ vùng nhưng không ghép bản dịch của nó, ghép ra chữ vô nghĩa.
                if not _same_row(r.rect, old_rect):
                    shown.append((r.rect.y, r.display_text))
                del self._regions[r.region_id]
                removed_now.append(r.region_id)
        if len(shown) > 1 and region.translated_text is None:
            shown.sort(key=lambda line: line[0])
            region.stale_text = " ".join(text for _, text in shown if text) or None

    @staticmethod
    def _holds_other_text(
        region: TextRegion, blocks: Sequence[TextBlock], pieces: Sequence[TextBlock]
    ) -> bool:
        """Trong khung `region` có khối chữ không thuộc vùng (không phải mảnh của nó, cũng không
        chứa trọn nó) và đủ dài để không phải mẩu OCR vụn."""
        own = loose_key(region.source_text)
        for block in blocks:
            if any(block is p for p in pieces):
                continue
            if sum(ch.isalpha() for ch in block.text) < OTHER_TEXT_LETTERS:
                continue
            key = loose_key(block.text)
            if not key or holds_text(key, own) or fuzzy_contains(key, own):
                continue
            inter = region.rect.intersection(block.rect)
            if inter is not None and inter.area >= OTHER_TEXT_INSIDE * block.rect.area:
                return True
        return False

    @staticmethod
    def _moved_text(
        block: TextBlock,
        candidates: list[TextRegion],
        matched: set[int],
        removed_now: list[int],
    ) -> TextRegion | None:
        """Vùng cũ chưa ghép được có cùng chữ (so lỏng) với khối mới: chữ đó đã dời chỗ.
        Đoạn dài thì cho lệch vài ký tự (OCR đọc lại đoạn văn ở chỗ mới hiếm khi giống hệt).
        Nhiều vùng cùng chữ thì lấy vùng gần nhất."""
        key = loose_key(block.text)
        if len(key) < 2:
            return None
        cx, cy = block.rect.x + block.rect.w / 2, block.rect.center_y
        best: TextRegion | None = None
        best_d = math.inf
        for r in candidates:
            if r.region_id in matched or r.region_id in removed_now:
                continue
            other = loose_key(r.source_text)
            if other != key and not similar_long(other, key):
                continue
            d = math.hypot(r.rect.x + r.rect.w / 2 - cx, r.rect.center_y - cy)
            if d < best_d:
                best, best_d = r, d
        return best

    def _regroup(
        self,
        block: TextBlock,
        candidates: list[TextRegion],
        removed_now: list[int],
        matched: set[int],
        doubtful: Collection[int] = (),
        parts: dict[int, list[TextBlock]] | None = None,
        presence: Callable[[TextRegion], Presence] | None = None,
    ) -> list[TextRegion] | None:
        """Khối mới không ghép được theo độ chồng: xem nó có đè lên các vùng đã có không.

        - Khối là các vùng cũ gộp lại, hoặc là một mảnh của một vùng cũ: trả về các vùng cũ đó
          (giữ nguyên, không tạo vùng mới chồng lên làm hai bản dịch đè nhau). Khối có thêm
          nhiều chữ mà vùng cũ không có (nút hai dòng 'Cannot / Dismantle' trước chỉ đọc được
          'Dismantle') thì không phải gộp: vùng cũ là mảnh đọc thiếu, thay bằng khối mới.
        - Khối là chữ khác đè lên chỗ vùng cũ (chuyển cảnh, mở menu): xoá ngay các vùng cũ bị
          đè (bản dịch cũ biến mất ngay, không nằm lại chờ đếm khung vắng mặt), trả về None.
        - Không đè lên vùng nào: None.

        `parts`: ghi lại khối nào chỉ là một mảnh của vùng nào (để xét vùng đó còn đúng không).
        """
        key = loose_key(block.text)
        hits = [
            r
            for r in candidates
            if r.region_id in self._regions
            and r.region_id not in removed_now
            and r.region_id not in doubtful
            and overlap(r.rect, block.rect) >= 0.5
        ]
        if not hits:
            return None
        real = [r for r in hits if len(loose_key(r.source_text)) >= 2]
        if len(key) < 2:
            # Mẩu OCR vụn (hạt sáng đọc thành "●", "1") trên chữ đã có: bỏ mẩu này, giữ chữ.
            return [] if real else None
        if real:
            covered = sum(len(loose_key(r.source_text)) for r in real)
            if covered >= 0.75 * len(key) and all(
                fuzzy_contains(loose_key(r.source_text), key) for r in real
            ):
                return real
            # Khối là mảnh đọc lệch của vùng: chỉ tin khi ảnh chỗ vùng chưa đổi hẳn. fuzzy_contains
            # cộng mẩu khớp rải rác nên chữ ngắn nào cũng "nằm trong" đoạn văn dài (laptop 25/12:
            # 'CHAPTER XIV' giữ đoạn văn đã cuộn đi, bản dịch nằm sai chỗ gần 6 s).
            part_of = [
                r
                for r in real
                if key in loose_key(r.source_text)
                or (
                    fuzzy_contains(key, loose_key(r.source_text))
                    and (presence is None or presence(r) is not Presence.GONE)
                )
            ]
            if part_of:
                if parts is not None:
                    parts.setdefault(part_of[0].region_id, []).append(block)
                return part_of[:1]
        for r in hits:
            if r.region_id in matched:  # vùng vừa thấy chữ của nó ở lần quét này: giữ
                continue
            inter = r.rect.intersection(block.rect)
            if inter is None or inter.area < 0.5 * r.rect.area:
                continue  # khối mới chỉ chạm một góc vùng cũ: để vùng cũ tự xét vắng mặt
            del self._regions[r.region_id]
            removed_now.append(r.region_id)
        return None

    def remove(self, region_ids: Iterable[int]) -> list[int]:
        """Xoá các vùng (chữ đã biến mất). Trả về id thật sự đã xoá."""
        with self._lock:
            out = [rid for rid in region_ids if self._regions.pop(rid, None) is not None]
            return out

    def _apply(self, region: TextRegion, block: TextBlock, tight: bool = False) -> bool:
        """Cập nhật vùng đã ghép được với khối mới. True nếu chữ đổi (cần dịch lại).

        `tight`: lần đọc lại đầu tiên sau khi vùng vừa dời chỗ (xem rect_moved)."""
        if same_reading(block.text, region.source_text):
            # Cùng chữ, chỉ khác ở ký tự OCR hay đọc lẫn: giữ chữ và bản dịch đang có.
            region.pending_text, region.pending_count = None, 0
            region.align = region.align or lines_align(block.lines)
            if rect_moved(region.rect, block.rect, tight=tight):
                region.rect, region.tilt = block.rect, block.tilt
            return False
        if (
            icon_affix(block.text, region.source_text)
            and region.rect.iou(block.rect) >= ICON_FLIP_IOU
        ):
            # Lần này OCR đọc cả biểu tượng cạnh nhãn thành chữ: giữ nguyên chữ, khung, bản dịch.
            # (Chiều ngược lại, vùng đang mang ký tự lạ mà nay đọc sạch, đi đường "đổi chút ít"
            # bên dưới: thấy hai lần thì đổi sang chữ sạch, từ đó cách đọc kèm ký tự lạ bị bỏ qua.)
            region.pending_text, region.pending_count = None, 0
            return False
        read = [ln.text for ln in block.read or block.lines]
        if is_minor_change(region.source_text, block.text, read):
            if region.pending_text is not None and known_key(region.pending_text) == known_key(
                block.text
            ):
                region.pending_count += 1
            else:
                region.pending_text, region.pending_count = block.text, 1
            region.pending_rect = block.rect
            if region.pending_count < self._confirm_minor:
                return False
            # Đổi chút ít thật: giữ bản dịch cũ trên màn hình tới khi có bản dịch mới.
            if not region.needs_translation and region.translated_text:
                region.stale_text = region.translated_text
        else:
            region.stale_text = None
        region.source_text = block.text
        region.lang = block.lang
        region.align = lines_align(block.lines)
        region.rows = row_count(block.lines)
        region.row_rects = row_rects(block.lines, block.rect)
        region.rect, region.tilt = block.rect, block.tilt
        region.version += 1
        region.translated_text = None
        region.draft = False
        region.pending_text, region.pending_count = None, 0
        known = region.known.get(known_key(block.text))
        if known is not None:
            # OCR đọc lật về chữ vùng này từng có: dùng lại bản dịch ngay, không chớp.
            region.translated_text, region.translated_version = known, region.version
            region.stale_text = None
        return True

    def _best_match(
        self, rect: Rect, candidates: list[TextRegion], taken: set[int]
    ) -> TextRegion | None:
        best: TextRegion | None = None
        best_iou = self._iou_threshold
        for region in candidates:
            if region.region_id in taken:
                continue
            score = region.rect.iou(rect)
            if score >= best_iou:
                best, best_iou = region, score
        return best

    # ----- stale guard -----
    def accept(self, result: Translation, draft: bool = False, refine: bool = False) -> bool:
        """Ghi bản dịch nếu còn hợp lệ. Trả về False khi kết quả đã lỗi thời.

        draft: bản nháp của bộ dịch nhanh; không ghi đè bản dịch thật đã có của cùng chữ.
        refine (cùng draft): bản nháp mới thay bản nháp cũ của cùng chữ (đoạn dài dịch dần từng
        nhóm câu), vẫn không đè bản dịch thật."""
        with self._lock:
            region = self._regions.get(result.region_id)
            if region is None:
                return False
            if region.rolling and region.shown_version < result.version < region.version:
                if not region.needs_translation:
                    return False
                # Phụ đề chạy chữ: lời đã dài thêm trong lúc dịch, bản dịch này vẫn mới hơn bản
                # đang hiện. Bỏ nó thì lúc người nói nhanh không câu nào kịp hiện.
                region.stale_text, region.shown_version = result.text, result.version
                return True
            if region.version != result.version:
                return False
            if draft and not (region.needs_final if refine else region.needs_translation):
                return False  # đã có bản dịch (thật hoặc nháp) cho chữ này
            region.translated_text = result.text
            region.translated_version = region.shown_version = result.version
            region.draft = draft
            region.stale_text = None
            if not draft:
                key = known_key(region.source_text)
                region.known.pop(key, None)
                region.known[key] = result.text
                while len(region.known) > KNOWN_TEXTS_MAX:
                    region.known.pop(next(iter(region.known)))
            return True
