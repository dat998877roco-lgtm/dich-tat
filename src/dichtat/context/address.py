"""Xưng hô giữa hai người đang nói chuyện, khi đã biết câu nào của ai (nghe giọng).

Tiếng Nhật, Hàn, Trung, Anh thường không nói rõ "tôi" là mẹ hay con, nên dịch từng câu thì model
trên máy lẫn vai: lời mẹ thành "Tôi lo cho cậu đấy". Gắn nhãn "Người 1", "Người 2" vào câu cũng
không đỡ mấy. Cách dùng ở đây: có vài câu thì hỏi riêng model một lượt "hai người này xưng hô thế
nào", rồi mỗi câu gửi dịch kèm đúng từ người nói tự xưng và từ gọi người nghe.

Đo 25/12: 14 cuộc nói chuyện tự viết (Nhật, Hàn, Trung, Anh), gemma4 E2B, cho sẵn ai nói câu nào, tự
đọc và đếm. Từ câu thứ năm (đã hỏi xong), câu sai vai hoặc sai người: 35 trên 84 khi không biết ai
nói, 8 trên 84 khi làm cách này. Bốn câu đầu mỗi cuộc như cũ.

Chỉ dùng khi mấy câu gần nhất có đúng hai giọng: ba người trở lên thì không biết ai nói với ai.
"""

from __future__ import annotations

import re
from collections import deque
from collections.abc import Callable, Sequence

from dichtat.core.models import Address

# Từ được chọn. Để model viết tự do thì nó trả "Nhân viên", "Đồ đệ (hoặc học trò)".
WORDS = (
    *("tôi", "anh", "chị", "em", "con", "cháu", "bố", "mẹ", "ông", "bà", "cô", "chú", "bác"),
    *("bạn", "cậu", "tớ", "mình", "mày", "tao", "thầy", "sếp", "ta", "ngươi", "sư phụ", "đồ nhi"),
    *("huynh", "đệ", "tỷ", "muội", "ngài", "thần", "bệ hạ", "quý khách", "chỉ huy"),
)

# Người kia gọi mình bằng từ nào ở đây thì mình tự xưng bằng đúng từ đó.
_KIN = {"anh", "chị", "em", "con", "cháu", "bố", "mẹ", "ông", "bà", "cô", "chú", "bác", "thầy"}
_KIN |= {"huynh", "tỷ", "đệ", "muội"}
# Từ chỉ để gọi, không ai tự xưng -> người được gọi như vậy thường tự xưng là.
_CALLED_ONLY = {
    **dict.fromkeys(("ngài", "chỉ huy", "sếp", "quý khách"), "tôi"),
    **dict.fromkeys(("ngươi", "sư phụ", "bệ hạ"), "ta"),
    **{"bạn": "mình", "cậu": "tớ", "mày": "tao"},
}
# Gọi người kia như vậy thì mình chỉ có thể là (từ đầu là từ hay gặp nhất).
_JUNIOR = {
    **{"bố": ("con",), "mẹ": ("con",), "sư phụ": ("con", "đồ nhi"), "thầy": ("em", "con")},
    **{"bệ hạ": ("thần", "con"), "huynh": ("đệ", "muội"), "tỷ": ("đệ", "muội")},
}


ADDRESS_SYSTEM = "Bạn là biên tập phụ đề phim, rành xưng hô tiếng Việt."
_WORD = {"type": "string", "enum": list(WORDS)}
_PERSON = {
    "type": "object",
    "properties": {"xung": _WORD, "goi": _WORD},
    "required": ["xung", "goi"],
    "additionalProperties": False,
}
ADDRESS_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "quan_he": {"type": "string"},
        "nguoi_1": _PERSON,
        "nguoi_2": _PERSON,
        "ro": {"type": "boolean"},
    },
    "required": ["quan_he", "nguoi_1", "nguoi_2", "ro"],
    "additionalProperties": False,
}


def build_address_message(lines: Sequence[tuple[int, str]]) -> str:
    """`lines`: (1 hoặc 2, câu gốc), cũ đến mới."""
    said = "\n".join(f"Người {who}: {text}" for who, text in lines)
    return (
        f"Hội thoại, hai người nhận ra bằng giọng nói:\n{said}\n\n"
        "Dịch hội thoại này sang tiếng Việt thì hai người xưng hô với nhau thế nào? Dựa vào từ họ "
        "gọi nhau, kính ngữ và nội dung. quan_he: Người 1 là gì của Người 2, vài chữ. Với mỗi "
        "người: xung là từ người đó tự xưng, goi là từ người đó gọi người kia. Hai chiều phải khớp "
        'nhau, ví dụ người này xưng "em" gọi "anh" thì người kia xưng "anh" gọi "em"; sếp xưng '
        '"tôi" gọi "cậu" thì nhân viên xưng "em" gọi "sếp". thầy chỉ dùng cho thầy giáo; cấp trên '
        "trong quân đội, công an là chỉ huy. ro: true khi lời nói có dấu hiệu rõ về quan hệ, "
        "false khi chỉ đoán."
    )


def _agree(a: tuple[str, str], b: tuple[str, str]) -> tuple[Address, Address]:
    """Sửa (xưng, gọi) của hai người cho khớp nhau. Tin từ dùng để gọi hơn từ tự xưng: lời gốc hay
    có tiếng gọi ("Dad", "師父", "오빠"), còn tự xưng thì toàn "I", "我", "나"."""
    (me1, you1), (me2, you2) = a, b
    if you2 in _JUNIOR:
        me2 = you1 = you1 if you1 in _JUNIOR[you2] else _JUNIOR[you2][0]
    if you1 in _JUNIOR:
        me1 = you2 = you2 if you2 in _JUNIOR[you1] else _JUNIOR[you1][0]

    def own(me: str, called: str, by: str) -> str:
        if called in _KIN and not (me == by == "tôi"):  # "tôi - ông", "tôi - cô": người lạ
            return called
        if called in ("sư phụ", "bệ hạ") and me == "tôi":
            return "ta"
        return _CALLED_ONLY.get(called, "tôi") if me in _CALLED_ONLY else me

    new1, new2 = own(me1, you2, me2), own(me2, you1, me1)
    return Address(new1, you1), Address(new2, you2)


def _teacher(word: str, relation: str) -> str:
    """Model hay dịch "sir" thành "thầy" dù đã dặn: chỉ giữ khi quan hệ nó tự ghi là thầy trò."""
    relation = relation.lower()
    if word != "thầy" or any(w in relation for w in ("thầy", "giáo", "học sinh", "sinh viên")):
        return word
    return "chỉ huy" if any(w in relation for w in ("chỉ huy", "quân", "lính")) else "sếp"


def parse_address(data: object) -> tuple[Address, Address] | None:
    """Trả lời của model -> cách nói của người 1 và người 2, đã sửa cho hai chiều khớp nhau. None
    khi model chỉ đoán, trả sai dạng, hoặc hai người trùng vai ("em" nói với "em")."""
    if not isinstance(data, dict) or data.get("ro") is not True:
        return None
    people = []
    for key in ("nguoi_1", "nguoi_2"):
        item = data.get(key)
        if not isinstance(item, dict):
            return None
        me, you = item.get("xung"), item.get("goi")
        if me not in WORDS or you not in WORDS:
            return None
        people.append((me, _teacher(you, str(data.get("quan_he", "")))))
    one, two = _agree(*people)
    if one.me == one.you or two.me == two.you:
        return None
    return one, two


# Model đã được dặn mà vẫn viết từ chung chung: thay bằng đúng từ. "chúng tôi", "cậu ấy" giữ nguyên.
_NEUTRAL_ME = re.compile(r"(?<!chúng )(?<!bọn )\b(?:tôi|tớ|tao)\b", re.IGNORECASE)
_NEUTRAL_YOU = re.compile(r"\b(?:cậu|mày)\b(?! (?:ấy|ta|bé|chủ|út|ruột|mợ)\b)", re.IGNORECASE)


def enforce(text: str, address: Address) -> str:
    """Bản dịch với "tôi", "cậu" đổi thành cách xưng hô đã biết của người nói."""

    def put(word: str) -> Callable[[re.Match[str]], str]:
        return lambda m: word[0].upper() + word[1:] if m[0][0].isupper() else word

    if address.me not in ("tôi", "tớ", "mình", "tao"):
        text = _NEUTRAL_ME.sub(put(address.me), text)
    if address.you not in ("cậu", "bạn", "mày"):
        text = _NEUTRAL_YOU.sub(put(address.you), text)
    return text


def _plain(found: tuple[Address, Address]) -> bool:
    """Cách xưng hô chung chung, không cho biết quan hệ gì."""
    return all(a.me in ("tôi", "tớ", "mình") and a.you in ("bạn", "cậu") for a in found)


class AddressBook:
    """Nhớ câu gần đây theo người nói, biết lúc nào nên hỏi, và giữ câu trả lời theo từng cặp."""

    WINDOW = 8  # xem chừng này câu gần nhất có mấy giọng
    ASK_LINES = 14  # gửi kèm câu hỏi tối đa chừng này câu: tiếng gọi "mẹ ơi" thường ở đầu cảnh
    FIRST_ASK = 4  # đủ chừng này câu của hai người thì hỏi lần đầu
    ASK_AGAIN = 6  # thêm chừng này câu thì hỏi lại: đầu cuộc nói chuyện dễ đoán sai
    ASK_SOON = 3  # lần trước model không chắc: hỏi lại sớm hơn
    MAX_ASKS = 3  # hỏi tối đa chừng này lần cho mỗi cặp
    MAX_AGE_S = 60.0  # câu cũ hơn không tính: đã sang cảnh khác

    def __init__(self) -> None:
        self._lines: deque[tuple[int, str, float]] = deque(maxlen=self.ASK_LINES)
        self._pairs: dict[tuple[int, int], tuple[Address, Address]] = {}
        self._last: dict[tuple[int, int], tuple[Address, Address] | None] = {}
        self._asks: dict[tuple[int, int], int] = {}
        self._new: dict[tuple[int, int], int] = {}

    def heard(self, speaker: int | None, text: str, now: float) -> None:
        if speaker is None:
            return
        self._lines.append((speaker, text, now))
        pair = self._pair(now)
        if pair is not None:
            self._new[pair] = self._new.get(pair, 0) + 1

    def _pair(self, now: float) -> tuple[int, int] | None:
        """Hai người đang nói chuyện; None khi một mình một giọng hoặc từ ba giọng."""
        near = list(self._lines)[-self.WINDOW :]
        who = [s for s, _, at in near if now - at <= self.MAX_AGE_S]
        if len(set(who)) != 2:
            return None
        a, b = sorted(set(who))
        return a, b

    def of(self, speaker: int | None, now: float) -> Address | None:
        """Cách nói của `speaker` lúc này, None khi chưa biết."""
        pair = self._pair(now)
        if speaker is None or pair is None or speaker not in pair:
            return None
        known = self._pairs.get(pair)
        return None if known is None else known[pair.index(speaker)]

    def question(self, now: float) -> tuple[tuple[int, int], list[tuple[int, str]]] | None:
        """(cặp, các câu) nên hỏi model lúc này, None khi chưa cần."""
        pair = self._pair(now)
        if pair is None or self._asks.get(pair, 0) >= self.MAX_ASKS:
            return None
        lines = [(s, t) for s, t, at in self._lines if now - at <= self.MAX_AGE_S and s in pair]
        if len(lines) < self.FIRST_ASK or any(sum(s == p for s, _ in lines) < 2 for p in pair):
            return None
        wait = self.ASK_AGAIN if self._last.get(pair) is not None else self.ASK_SOON
        if self._asks.get(pair, 0) and self._new.get(pair, 0) < wait:
            return None
        return pair, [(pair.index(s) + 1, t) for s, t in lines]

    def answer(self, pair: tuple[int, int], found: tuple[Address, Address] | None) -> bool:
        """Ghi câu trả lời. Đã có cách xưng hô thì chỉ đổi khi hai lần hỏi liền cùng nói khác: đổi
        qua đổi lại giữa cuộc nói chuyện còn khó đọc hơn một từ chưa sát. Đã biết là mẹ con, anh em
        thì không lùi về "tôi - cậu": đoạn sau chỉ thiếu tiếng gọi. True nếu vừa đổi."""
        self._asks[pair] = self._asks.get(pair, 0) + 1
        self._new[pair] = 0
        before = self._last.get(pair)
        self._last[pair] = found
        if found is None or found == self._pairs.get(pair):
            return False
        if pair in self._pairs and (found != before or _plain(found)):
            return False
        self._pairs[pair] = found
        return True
