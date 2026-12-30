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
# Giá trị hay gặp ở cuối dòng của bảng cài đặt.
_CHOICE_END = re.compile(
    r"(?:\b(?:On|Off|Enabled|Disabled|High|Medium|Low|Fast|Slow|Normal)|オン|オフ|有効|無効"
    r"|켜기|끄기|켜짐|꺼짐|사용|사용 안 함|높음|보통|낮음|빠름|느림|开启|关闭|開啟|關閉)$"
)

# Trợ từ, đuôi nối cuối dòng: câu chưa xong. Danh từ, động từ đứng cuối món đồ thì không có.
_JA_OPEN = re.compile(r"(?:[はがをにでともへの]|から|まで|より|ので|けど|って|という|[てい]た)$")
_ZH_OPEN = re.compile(
    r"(?:[的了着在是和与把被给向从对让使但而或就都也很]"
    r"|以后|以前|时候|因为|如果|所以)$"
)
_KO_OPEN = re.compile(
    r"(?:[은는이가을를에의로와과도고서며면지게던한된할]|에서|에게|부터|까지|처럼|다는|라는|다고|라고|지만|는데)$"
)
# Danh từ hay gặp trong menu có đuôi trông như trợ từ "도".
_KO_NOUN = re.compile(r"(?:속도|지도|난이도|강도|온도|정도|밀도|태도|인도|각도)$")
_LATIN_OPEN = re.compile(
    r"\b(?:a|an|the|of|to|in|on|at|by|for|from|with|and|or|but|as|is|are|was|were|be|been|has|have|"
    r"had|will|would|can|could|should|may|must|do|does|did|not|that|which|who|when|if|than|then|"
    r"my|your|his|her|its|our|their|this|these|those|i|you|he|she|it|we|they|so|because|into|"
    r"about|over|under|near|after|before|all|any|some|no|very)$",
    re.IGNORECASE,
)

# Dòng chỉ số: "Attack +24", "暴击率 +8%", "Find the wagon 0/1", "2,400", có thể mở đầu bằng gạch.
_FACT = re.compile(
    r"(?:[-–—•·*・]\s*)?(?P<label>.*?)\s*[:：]?\s*"
    r"(?P<value>[+\-−–±×x]?\d[\d,.]*(?:\s?/\s?\d[\d,.]*)?\s?(?:[%％]|[x×]\s?\d[\d,.]*|[A-Za-z]{1,3}\b)?)"
)
_FACT_MARK = re.compile(r"^[+\-−±]|/|[%％]$")  # dấu cộng trừ, phần trăm, tiến độ "3/8"
_FACT_UNITS = 14.0  # tên chỉ số, mục nhiệm vụ dài nhất
# Tên chỉ số không kết thúc bằng trợ từ hay giới từ: "敵の防御力を 20%", "damage by 20%" là câu văn.
_JA_LABEL_OPEN = re.compile(r"[はがをにでともへの]$")
_ZH_LABEL_OPEN = re.compile(r"[的了着在是和与把被给向从对为至到成降加升]$|造成|恢复|提高|减少|增加")
_KO_LABEL_OPEN = re.compile(r"[은는이가을를에의로와과]$")

# "Cost: 40 MP", "冷却时间：12秒": dấu hai chấm cho biết chắc đây là dòng chỉ số.
# Trước dấu hai chấm là số thì đó là giờ: "at 3:00".
_COLON_FACT = re.compile(r"[^:：]*[^\s\d:：]\s*[:：]\s*[+\-−–]?\d[\d,.]*\s?[^\s\d.,!?。！？]{0,4}")

# Dấu đầu dòng của danh sách. OCR hay đọc "•" thành dấu chấm, "■" thành "☑" hay chữ số.
_BULLET = re.compile(r"(?:[•●○◦■□▪▶►◆◇★☆※☑・·ㆍ*]\s*|[-–—－.]\s*(?=\D))(?=\S)")
_ORDINAL = re.compile(r"\(?(\d{1,2})[.)、]\s*(?=[^\d\s])")
_HANGING = 0.5  # dòng ngắt xuống lùi vào hơn dấu đầu dòng ít nhất chừng này lần chiều cao dòng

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
SHORT_UNITS = 8.0  # cột từ bốn tên món đồ trở lên, không tên nào dài hơn
# Khoảng cách hai dòng, tính theo bề ngang một chữ: câu thoại ít khi giãn tới mức này. Chữ Hàn hẹp
# hơn chữ Hán cùng cỡ chừng một phần mười.
# Dòng mở đầu ngắn hơn chừng này lần dòng rộng nhất là tên, độ hiếm của món đồ, không phải dòng đầu
# của câu: câu thì chỉ ngắt khi đã gần đầy dòng.
PARAGRAPH_SPARE = 0.15  # dòng cuối đoạn ngắn hơn dòng rộng nhất ít nhất chừng này
HEADING_SHARE = 0.5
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


def _is_fact(text: str) -> bool:
    """Dòng chỉ số: tên ngắn rồi tới số, hoặc chỉ có số."""
    found = _FACT.fullmatch(text)
    if found is None or text_units(text) > _FACT_UNITS:
        return False
    label = found["label"].strip()
    if not label:
        return True
    if not any(ch.isalpha() for ch in label) or _END.search(label) or _COMMA.search(label):
        return False
    script = _script(label)
    if script == "latin":
        return label[0].isupper() and _LATIN_OPEN.search(label) is None
    return {"ko": _KO_LABEL_OPEN, "zh": _ZH_LABEL_OPEN}.get(script, _JA_LABEL_OPEN).search(
        label
    ) is None


def _sure_fact(text: str) -> bool:
    """Dòng chỉ số có tên và dấu cộng trừ, phần trăm hay tiến độ: một mình cũng đủ chắc. Số đứng
    trơ trọi ("20%") có thể là phần cuối của câu nên không tính."""
    if _COLON_FACT.fullmatch(text) and text_units(text) <= _FACT_UNITS:
        return True
    found = _FACT.fullmatch(text)
    return (
        found is not None
        and _is_fact(text)
        and found["label"].strip() != ""
        and _FACT_MARK.search(found["value"]) is not None
    )


def _goes_on(prev: str, cur: str, script: str) -> bool:
    """Chữ cho thấy `cur` nối tiếp câu dở ở `prev`."""
    if _OPEN_END.search(prev):
        return True
    if _END.search(prev):
        return False
    if _END.search(cur):
        return True  # dòng dưới kết câu mà dòng trên thì chưa: cùng một câu
    if script == "latin":
        found = _LATIN_OPEN.search(prev)
        # "Subtitles On": chữ hoa giữa dòng là giá trị, không phải giới từ.
        opens = found is not None and (found[0] == "I" or not found[0].istitle())
        return cur[:1].islower() or opens
    if script == "ko":
        return (
            len(prev) > 1
            and " " in prev
            and _KO_OPEN.search(prev) is not None
            and _KO_NOUN.search(prev) is None
        )
    if script == "zh":
        return _ZH_OPEN.search(prev) is not None
    return _JA_OPEN.search(prev) is not None and _JA_MENU.search(prev) is None


def _same_frame(a: str, b: str, script: str) -> bool:
    """Hai dòng cùng một khuôn: "获得…", "…を手に入れた", "Obtained …", "Attack 120"."""
    if a == b:
        return True
    if any(end.search(a) and end.search(b) for end in (_NUMBER_END, _CHOICE_END)):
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


def _cut_between(lines: Sequence[OcrLine], i: int, room: int, flush: bool) -> bool:
    """Chỗ giữa dòng i và i + 1 chắc chắn là ranh giới, dù các dòng khác là một câu dài: ô mô tả
    món đồ có tên, độ hiếm, lời mô tả rồi tới các dòng chỉ số, tất cả cùng cỡ, cùng màu."""
    prev, cur = lines[i].text.strip(), lines[i + 1].text.strip()
    if _OPEN_END.search(prev):
        return False
    ended = _END.search(prev) is not None
    if (_is_fact(cur) or _sure_fact(cur)) and (ended or _is_fact(prev) or _sure_fact(cur)):
        return ended or not _goes_on(prev, "", _script(prev))
    if _is_fact(prev) or _sure_fact(prev):
        # Sau dòng chỉ số: mục nhiệm vụ kế tiếp, hay lời mô tả.
        return _sure_fact(prev) and not cur[:1].islower()
    if ended or not flush or lines[i].rect.w > HEADING_SHARE * room:
        return False
    size = lines[i].rect.w / max(1.0, text_units(prev))
    if room - lines[i].rect.w < (text_units(_first_word(cur)) + SPARE_UNITS[0]) * size:
        return False  # từ sau dài, câu phải ngắt sớm
    script = _script(prev + cur)
    if script == "latin" and not (prev[:1].isupper() and cur[:1].isupper()):
        return False
    return not _goes_on(prev, "", script)


def _paragraph_end(lines: Sequence[OcrLine], i: int, room: int) -> bool:
    """Dòng i hết câu và còn thừa chỗ cho từ đầu của dòng sau: hết một đoạn trong thư, trong bài
    viết. Chỉ dùng sau ít nhất hai dòng, đoạn một dòng có khung quá hẹp cho bản dịch."""
    prev, cur = lines[i].text.strip(), lines[i + 1].text.strip()
    if _END.search(prev) is None or _OPEN_END.search(prev) or cur[:1].islower():
        return False
    size = lines[i].rect.w / max(1.0, text_units(prev))
    spare = room - lines[i].rect.w
    return spare >= max(PARAGRAPH_SPARE * room, (text_units(_first_word(cur)) + 2) * size)


def _bullet_starts(lines: Sequence[OcrLine]) -> list[int]:
    """Các dòng mở đầu một mục có gạch, chấm hay số thứ tự ở đầu; rỗng nếu không phải danh sách."""
    marked = [i for i, ln in enumerate(lines) if _BULLET.match(ln.text.strip())]
    if len(marked) == 1:
        # OCR chỉ đọc được một dấu: sau nó còn ít nhất hai mục đã hết câu ở cuối dòng.
        more = [ln for ln in lines[marked[0] : -1] if _END.search(ln.text.strip())]
        marked = marked if len(more) >= 2 else []
    if not marked:
        numbers = {
            i: int(found[1])
            for i, ln in enumerate(lines)
            if (found := _ORDINAL.match(ln.text.strip()))
        }
        marked = list(numbers)
        if len(marked) < 2 or any(
            numbers[b] != numbers[a] + 1 for a, b in zip(marked, marked[1:], strict=False)
        ):
            return []
    h = min(ln.rect.h for ln in lines)
    lefts = sorted(lines[i].rect.x for i in marked)
    edge = lefts[len(lefts) // 2]
    if lefts[-1] - lefts[0] > ALIGN_SLACK * h:
        return []  # chữ căn giữa: hai người nói trong một phụ đề, hay dấu gạch nối câu
    # OCR hay bỏ sót dấu đầu dòng: dòng sau một câu đã hết, dòng sát lề khi các dòng ngắt xuống đều
    # lùi vào, cũng mở mục mới.
    hanging = any(ln.rect.x - edge >= _HANGING * h for ln in lines[marked[0] :])
    out = []
    for i, line in enumerate(lines):
        flush = abs(line.rect.x - edge) <= ALIGN_SLACK * h
        ended = i > marked[0] and _END.search(lines[i - 1].text.strip()) is not None
        if i in marked or ended or (flush and hanging and i > marked[0]):
            out.append(i)
    return out


def split_items(lines: Sequence[OcrLine], airy: bool = False) -> list[list[OcrLine]]:
    """Chia một khối đã gom theo hình dạng thành các mục; không phải danh sách thì trả về nguyên.

    airy: giữa các dòng có furigana, nên dòng giãn rộng không còn là dấu hiệu của danh sách.
    """
    if starts := _bullet_starts(lines):
        cuts = [*starts, len(lines)]
        head = [split_items(lines[: starts[0]], airy)] if starts[0] else []
        return sum(head, []) + [list(lines[a:b]) for a, b in zip(cuts, cuts[1:], strict=False)]
    items = _split_list(lines, airy)
    if len(lines) < 2 or len(items) > 1:
        return items
    room, flush = max(ln.rect.w for ln in lines), _flush(lines)
    parts = [[lines[0]]]
    for i, line in enumerate(lines[1:]):
        if _cut_between(lines, i, room, flush) or (
            flush and len(parts[-1]) >= 2 and _paragraph_end(lines, i, room)
        ):
            parts.append([line])
        else:
            parts[-1].append(line)
    return [item for part in parts for item in _split_list(part, airy)]


def _split_list(lines: Sequence[OcrLine], airy: bool = False) -> list[list[OcrLine]]:
    """Chia khi cả khối là một danh sách: mọi dòng đều là mục riêng."""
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
    sparse = not airy and min(steps) >= SPARSE_STEP.get(script, SPARSE_STEP_COMMON) * size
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
    left_over = [
        room - a.rect.w - text_units(_first_word(b)) * size
        for a, b in list(zip(lines, texts[1:], strict=False))[: -1 if typing else None]
    ]
    # Một chỗ dư rõ ràng, hoặc nhiều chỗ cùng dư chút ít trong một cột tên ngắn.
    short = len(lines) >= 4 and max(units) <= SHORT_UNITS
    fits = any(x >= spare * size for x in left_over) or (
        short and sum(x >= 0 for x in left_over) >= 2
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
