"""Tách danh sách khỏi câu bị ngắt dòng trong game.

Menu, nhật ký nhặt đồ, danh sách nhiệm vụ có các dòng thẳng lề, sát nhau, cùng cỡ, cùng màu, y hệt
một câu thoại ngắt làm nhiều dòng. Gom chung thì "获得治疗草药" và "获得生锈的钥匙" thành một câu.
Hình dạng không đủ để phân biệt nên phải xem cả chữ. Ý tưởng xét dấu hiệu "câu còn dở" và "nhãn
ngắn" lấy từ RefraTranslator (Apache-2.0) và Transcreen (MIT); luật ở đây viết lại.

Nghi ngờ thì giữ nguyên cả câu: câu thoại bị xé mất nghĩa nhiều hơn hai món đồ dính nhau.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from dichtat.context.ui_words import UI_WORDS
from dichtat.core.models import OcrLine
from dichtat.core.page_layout import text_units

_END = re.compile(r"[.!?…。！？][\"'”’」』)\]»）】]*$")
# Dấu cuối dòng cho biết câu còn tiếp.
_OPEN_END = re.compile(r"[,、，;；・:：\-‐—–(（「『“\[【&+/]$")
_INNER_MARK = re.compile(r"[.!?]\s|[\"“”]")
_COMMA = re.compile(r"[,，、]")
_KANA = re.compile(r"[\u3040-\u30ff]")
_HAN = re.compile(r"[\u3400-\u9fff]")
_HANGUL = re.compile(r"[\uac00-\ud7a3]")
_NUMBER_END = re.compile(r"[\d%％]$")

# Trợ từ, đuôi nối cuối dòng: câu chưa xong. Danh từ, động từ đứng cuối món đồ thì không có.
_JA_OPEN = re.compile(r"(?:[はがをにでともへの]|から|まで|より|ので|けど|って|という|[てい]た)$")
_ZH_OPEN = re.compile(
    r"(?:[的了着在是和与把被给向从对让使但而或就都也很]"
    r"|以后|以前|时候|因为|如果|所以)$"
)
_KO_OPEN = re.compile(
    r"(?:[은는이가을를에의로와과도고서며면지게던한된할]|에서|에게|부터|까지|처럼|다는|라는|다고|라고|지만|는데)$"
)
_LATIN_OPEN = re.compile(
    r"\b(?:a|an|the|of|to|in|on|at|by|for|from|with|and|or|but|as|is|are|was|were|be|been|has|have|"
    r"had|will|would|can|could|should|may|must|do|does|did|not|that|which|who|when|if|than|then|"
    r"my|your|his|her|its|our|their|this|these|those|i|you|he|she|it|we|they|so|because|into|"
    r"about|over|under|near|after|before|all|any|some|no|very)$",
    re.IGNORECASE,
)

# Mục menu hay gặp, đuôi trông như trợ từ.
_JA_MENU = re.compile(r"(?:はじめ|始め|最初|つづき|続き|途中)から$")

# Từ thứ hai hay gặp của một nhãn nút hai từ: "Item / Shop", "Event / Quests".
_LABEL_HEADS = frozenset(
    "shop store settings options quests missions menu list data mode deck pack story battle map "
    "rewards".split()
)

NARROW_UNITS = 6.0  # hộp thoại không hẹp đến mức mỗi dòng chưa tới sáu chữ
# Chỗ trống phải dư thêm chừng này chữ mới nói được "từ sau còn vừa dòng trước": hai dòng thì
# chắc hơn, ba dòng trở lên đã có thêm bằng chứng.
SPARE_UNITS = (2.0, 1.0)
# Khoảng cách hai dòng, tính theo bề ngang một chữ: câu thoại ít khi giãn tới mức này. Chữ Hàn hẹp
# hơn chữ Hán cùng cỡ chừng một phần mười.
SPARSE_STEP = {"ko": 2.1}
SPARSE_STEP_COMMON = 1.9
ALIGN_SLACK = 0.35  # lề lệch nhau quá chừng này lần chiều cao dòng thì không phải thẳng lề
MENU_STEP = 1.3  # hai dòng của một nhãn nút sát nhau hơn thế, tính theo chiều cao dòng
MAX_ITEM_WORDS = 5  # mục menu tiếng Anh ít khi dài hơn


def _script(text: str) -> str:
    if _HANGUL.search(text):
        return "ko"
    if _KANA.search(text):
        return "ja"
    return "zh" if _HAN.search(text) else "latin"


def _goes_on(prev: str, cur: str, script: str) -> bool:
    """Chữ cho thấy `cur` nối tiếp câu dở ở `prev`."""
    if _OPEN_END.search(prev):
        return True
    if _END.search(prev):
        return False
    if _END.search(cur):
        return True  # dòng dưới kết câu mà dòng trên thì chưa: cùng một câu
    if script == "latin":
        return cur[:1].islower() or _LATIN_OPEN.search(prev) is not None
    if script == "ko":
        return len(prev) > 1 and " " in prev and _KO_OPEN.search(prev) is not None
    if script == "zh":
        return _ZH_OPEN.search(prev) is not None
    return _JA_OPEN.search(prev) is not None and _JA_MENU.search(prev) is None


def _same_frame(a: str, b: str, script: str) -> bool:
    """Hai dòng cùng một khuôn: "获得…", "…を手に入れた", "Obtained …", "Attack 120"."""
    if a == b:
        return True
    if _NUMBER_END.search(a) and _NUMBER_END.search(b):
        return True
    if script in ("latin", "ko"):
        wa, wb = a.split(), b.split()
        if min(len(wa), len(wb)) < 2:
            return False
        if script == "latin":
            return wa[0] == wb[0] and wa[0][:1].isupper() and len(wa[0]) >= 4
        return wa[0] == wb[0] or wa[-1] == wb[-1]
    return a[:2] == b[:2] or a[-2:] == b[-2:]


def _shouting(text: str) -> bool:
    """Dòng viết hoa toàn bộ: chữ hoa đầu dòng không còn cho biết đó là mục mới."""
    return " " in text and text.isupper()


def _flush(lines: Sequence[OcrLine]) -> bool:
    """Các dòng thẳng một lề (trái hay phải). Nhãn nút ngắt dòng thì căn giữa: "CARD / DECODER"."""
    slack = ALIGN_SLACK * min(ln.rect.h for ln in lines)
    left = [ln.rect.x for ln in lines]
    right = [ln.rect.x + ln.rect.w for ln in lines]
    return min(max(left) - min(left), max(right) - min(right)) <= slack


def _title_like(text: str) -> bool:
    """Ngắn như một mục menu, không có dấu câu hay ngoặc kép ở giữa."""
    return len(text.split()) <= MAX_ITEM_WORDS and not _INNER_MARK.search(text)


def split_items(lines: Sequence[OcrLine]) -> list[list[OcrLine]]:
    """Chia một khối đã gom theo hình dạng thành các mục; không phải danh sách thì trả về nguyên."""
    whole = [list(lines)]
    if len(lines) < 2:
        return whole
    texts = [ln.text.strip() for ln in lines]
    units = [text_units(t) for t in texts]
    script = _script("".join(texts))
    if min(units) <= 0:
        return whole
    pairs = list(zip(texts, texts[1:], strict=False))
    size = sorted(ln.rect.w / u for ln, u in zip(lines, units, strict=True))[len(lines) // 2]
    steps = [b.rect.y - a.rect.y for a, b in zip(lines, lines[1:], strict=False)]
    sparse = min(steps) >= SPARSE_STEP.get(script, SPARSE_STEP_COMMON) * size
    room = max(ln.rect.w for ln in lines)
    ends = [_END.search(t) is not None for t in texts]
    if all(ends):
        # Các câu trả lời để chọn. Hai câu trọn sát nhau vẫn có thể là một lời thoại.
        return [[ln] for ln in lines] if sparse or len(lines) >= 3 else whole
    flush = _flush(lines)
    if _is_menu(lines, texts, flush):
        return [[ln] for ln in lines]
    if any(_goes_on(a, b, script) for a, b in pairs) or any(ends):
        return whole
    if script != "latin" and any(_COMMA.search(t) for t in texts):
        return whole  # tên món đồ, mục menu không có dấu phẩy
    if script == "latin" and not all(t[:1].isupper() or t[:1].isdigit() for t in texts):
        return whole
    several = len(lines) >= 3
    # Nhãn nút hay ngắt thành hai, ba dòng hẹp căn giữa; menu căn giữa thì thường dài hơn.
    rows = flush or len(lines) >= 4
    spare = SPARE_UNITS[several]
    # Dòng cuối chỉ có một từ thì từ đó có thể đang hiện dần ("FOR" của "FOREST"): không xét.
    typing = script in ("latin", "ko") and " " not in texts[-1]
    fits = any(
        a.rect.w + (text_units(_first_word(b)) + spare) * size <= room
        for a, b in list(zip(lines, texts[1:], strict=False))[: -1 if typing else None]
    )
    if (
        sparse
        or fits
        or (
            script == "latin"
            and several
            and (rows or max(units) >= NARROW_UNITS)
            and all(map(_title_like, texts))
            and not any(_shouting(t) for t in texts)
        )
        # Tiếng Anh hai dòng hẹp thì chịu: "Cannot / Dismantle" và "Items / Skills" trông như nhau.
        or (max(units) < NARROW_UNITS and rows and (several or script != "latin"))
        or any(_same_frame(a, b, script) for a, b in pairs)
    ):
        return [[ln] for ln in lines]
    return whole


def _is_menu(lines: Sequence[OcrLine], texts: Sequence[str], flush: bool) -> bool:
    """Các dòng là tên mục menu có trong bảng chữ giao diện ("Continue / Options / Quit")."""
    known = sum(_menu_word(t) for t in texts)
    if _menu_word(" ".join(texts)) or _menu_word("".join(texts)):
        return False  # "New / Game": một nhãn ngắt dòng
    if len(lines) >= 3:
        return 2 * known > len(lines) and all(map(_title_like, texts))
    if texts[1].lower() in _LABEL_HEADS and " " not in texts[0]:
        return False
    # Hai dòng căn giữa sát nhau có thể là một nhãn nút ("Item / Shop"): phải cách nhau rõ hơn.
    step = lines[1].rect.y - lines[0].rect.y
    apart = step >= MENU_STEP * max(ln.rect.h for ln in lines)
    return known == len(lines) and (flush or apart)


def _menu_word(text: str) -> bool:
    return " ".join(text.split()).lower() in UI_WORDS


def _first_word(text: str) -> str:
    return text[:2] if _script(text[:1]) in ("zh", "ja") else text.split(maxsplit=1)[0]
