"""Câu trả lời cụt tiếng Anh ("I have.", "She did.", "No, I can't.") dịch theo câu hỏi ngay trước.

Tiếng Anh trả lời bằng trợ động từ và bỏ phần còn lại. Dịch riêng thì "Have you woken the others?"
- "I have." thành "Tôi có.", "Is the king dead?" - "He is." thành "Anh ấy là."; model nhỏ được gửi
kèm câu trước cũng vậy. Tiếng Việt trả lời gọn theo đuôi câu hỏi: "...chưa?" thì "Rồi."/"Chưa.",
"...không?" thì "Có."/"Không.", "...à?" thì "Đúng vậy."/"Không.". Câu gọn như vậy vừa khung chữ
gốc và không phải chọn xưng hô.

Chỉ dùng khi câu ngay trước là câu hỏi có/không dùng đúng trợ động từ đó và bản dịch của nó có đuôi
nhận ra được. Còn lại trả None để model dịch như thường.
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable

from dichtat.core.models import Rect

_FAMILY = {"am": "be", "is": "be", "are": "be", "was": "was", "were": "was"}
_FAMILY |= {"do": "do", "does": "do", "did": "did", "have": "have", "has": "have", "had": "had"}
_FAMILY |= {w: w for w in ("can", "could", "will", "would", "should")}
_FAMILY |= {"could": "can", "would": "will"}  # "Could you...?" - "I can."
_NEGATIVE = {"cannot": "can", "can't": "can", "won't": "will"}
_NEGATIVE |= {f"{w}n't": w for w in _FAMILY if w not in ("am", "can", "will")}
_AUX = "|".join(sorted((*_NEGATIVE, *_FAMILY), key=len, reverse=True))

_REPLY = re.compile(
    r"(?:(?P<lead>yes|yeah|yep|no|nope|nah|of course|sure|certainly)[,.!]? )?"
    rf"(?P<who>i|you|he|she|it|we|they) (?:already |really |certainly |sure )?(?P<aux>{_AUX})"
    r"(?P<not> not)?(?:,? (?P<tail>sir|ma'am|my lord|my lady))?[.!…]*",
    re.IGNORECASE,
)
_BARE = re.compile(r"(?P<lead>yes|no)(?:,? (?P<tail>sir|ma'am|my lord|my lady))?[.!]+", re.I)
# Câu hỏi có/không: trợ động từ đứng đầu câu hoặc ngay sau tiếng gọi ("Captain, did you...?").
_QUESTION = re.compile(
    rf"(?:.*[.!?…,]\s+|(?:so|and|but|then|well) )?(?P<aux>{_AUX}) (?P<rest>[^.?!]+)\?+", re.I
)
# Câu kể: chủ ngữ là đại từ, trợ động từ liền sau (hoặc không có: "You sing all the time.").
_STATEMENT = re.compile(
    r"(?:(?:so|and|but|then|well|no|yes|yeah|oh|hey|look)[, ]+)?"
    r"(?P<who>i|you|he|she|it|we|they|this|that|there)"
    rf"(?:(?P<short>'(?:m|re|s|ll|ve|d))| (?P<aux>{_AUX}))?"
    r"(?P<not> (?:not|never))?(?P<rest> [^.?!]+)?[.!]+",
    re.IGNORECASE,
)
_SHORT = {
    "'m": ("be",), "'re": ("be",), "'s": ("be", "have"), "'ll": ("will",), "'ve": ("have",),
    "'d": ("will", "had"),
}  # fmt: skip
_PARTNER = {
    "i": ("you",), "you": ("i", "we"), "we": ("we", "you", "i"), "he": ("he",), "she": ("she",),
    "it": ("it",), "this": ("it",), "that": ("it", "he", "she"), "they": ("they",),
    "there": ("there", "it"), "these": ("they",), "those": ("they",),
}  # fmt: skip
# "I hope I helped you." - "You did.": người ta đáp vế sau, không phải "Đúng vậy."
_OPINION = re.compile(
    r"\W*(?:(?:so|and|but|well|no|yes|oh)[, ]+)?(?:i|you|he|she|we|they)(?:'d|'m)? "
    r"(?:just |really )?"
    r"(?:hope|think|bet|guess|thought|wish|wonder|know|said|say|told|heard|doubt|suppose|mean|"
    r"believe|figure|see|want|wanted|need|like|love|hate|afraid|sure|sorry)s?\b",
    re.IGNORECASE,
)
_SENTENCES = re.compile(r"(?<=[.!?…])\s+")
_DONT = re.compile(r"\W*(?:(?:please|just|now|and|so|but|\w+)[, ]+)?(?:don't|do not|never)\b", re.I)
_VI_ORDER = re.compile(
    r"(?:^|[.!?,] )(?:hãy|đừng|xin|làm ơn|cứ)\b|\b(?:đi|nhé|nào|giúp|với)[.!]*$", re.IGNORECASE
)
_CHOICE = re.compile(r"\bor\b", re.IGNORECASE)
_TAILS = {
    "sir": "thưa ngài", "my lord": "thưa ngài", "ma'am": "thưa bà", "my lady": "thưa tiểu thư",
}  # fmt: skip
_POSITIVE_LEADS = ("yes", "yeah", "yep", "of course", "sure", "certainly")
_NEUTRAL_LEADS = ("of course", "sure", "certainly")  # "Of course I wouldn't."

_VI_TAIL = r"(?:[ ,]+(?:hả|vậy|thế|nhỉ|ạ|đấy|đó|nữa|rồi|cơ))*\s*\?+[\"”]?$"
_VI_YET = re.compile(r"\bchưa" + _VI_TAIL, re.IGNORECASE)
_VI_RIGHT = re.compile(
    r"\b(?:phải không|đúng không|sao|à|hả|ư|nhỉ|phải chăng)" + _VI_TAIL, re.IGNORECASE
)
_VI_WHETHER = re.compile(r"\b(?:không|chứ|chăng)" + _VI_TAIL, re.IGNORECASE)
_VI_MAY = re.compile(r"\bcó thể\b.*\bkhông\b|\bđược (?:không|chứ)\b", re.IGNORECASE)
# "Can you hear me?": nghe được hay không, đáp "Có.", không phải xin phép.
_SENSES = re.compile(
    r"\b(?:hear|see|feel|smell|read|swim|speak|understand|remember|imagine|believe|sense|walk)\b",
    re.IGNORECASE,
)


def short_answer(reply: str, before: str, before_vi: str) -> str | None:
    """Câu đáp tiếng Việt, None khi `reply` không phải câu cụt đáp lại câu `before`."""
    reply = reply.strip().replace("’", "'")
    before = before.strip().replace("’", "'")
    if len(reply) > 40 or not before:
        return None
    bare = _BARE.fullmatch(reply)
    m = bare or _REPLY.fullmatch(reply)
    if m is None:
        return None
    lead = (m["lead"] or "").lower()
    said_yes = lead in _POSITIVE_LEADS
    if bare is not None:
        positive, aux, who = said_yes, "", ""
    else:
        aux, who = m["aux"].lower(), m["who"].lower()
        positive = aux not in _NEGATIVE and m["not"] is None
        if lead and lead not in _NEUTRAL_LEADS and said_yes != positive:
            return None  # "No, I will.": đáp lại ý khác, không phải câu ngay trước
    if before.endswith("?"):
        text = _to_question(before, before_vi.strip(), who, aux, positive)
    elif bare is None and before[-1] in ".!":
        text = _to_statement(before, before_vi.strip(), who, aux, positive, lead)
    else:
        text = None
    if text is None:
        return None
    tail = _TAILS.get((m["tail"] or "").lower())
    end = "!" if reply.endswith("!") else "."
    return f"{text}, {tail}{end}" if tail else text + end


def _family(aux: str) -> str:
    aux = aux.lower()
    return _FAMILY[_NEGATIVE.get(aux, aux)]


def _answers(asked: str, who: str) -> bool:
    """`who` trong câu đáp có đúng là người/vật mà câu trước nói tới không."""
    asked = asked.lower()
    if asked in _PARTNER:
        return who in _PARTNER[asked]
    return who in ("he", "she", "it", "they")  # "Is the king dead?" - "He is."


def _to_question(before: str, vi: str, who: str, aux: str, positive: bool) -> str | None:
    asked = _QUESTION.fullmatch(before)
    if asked is None or _CHOICE.search(asked["rest"]):
        return None
    family, words = _family(asked["aux"]), asked["rest"].split()
    if aux and (_family(aux) != family or not _answers(words[0], who)):
        return None
    negative = asked["aux"].lower() in _NEGATIVE or "not" in (w.lower() for w in words[:3])
    tag = len(words) == 1 and before[: asked.start("aux")].rstrip().endswith(",")
    if negative or tag:
        # "Don't you trust us?": "Có." dễ hiểu ngược, chỉ nhận câu có trợ động từ.
        if not aux:
            return None
        if not positive:
            return "Không"
        return "Đúng vậy" if tag or family in ("be", "was") else "Có chứ"
    if _VI_YET.search(vi):
        return "Rồi" if positive else "Chưa"
    if _VI_RIGHT.search(vi):
        return "Đúng vậy" if positive else "Không"
    if _VI_WHETHER.search(vi):
        if family == "should":
            return "Nên vậy" if positive else "Không nên"
        if family == "can" and _VI_MAY.search(vi) and not _SENSES.search(asked["rest"]):
            return "Được" if positive else "Không được"
        return "Có" if positive else "Không"
    return None


def _to_statement(
    before: str, vi: str, who: str, aux: str, positive: bool, lead: str
) -> str | None:
    last = _SENTENCES.split(before)[-1]
    family = _family(aux)
    if who in ("i", "we") and family == "will":  # "Don't fall asleep." - "I won't."
        if not positive and _DONT.match(last):
            return "Không đâu"
        if positive and _VI_ORDER.search(vi) and not _STATEMENT.fullmatch(last):
            return "Được"
    said = _STATEMENT.fullmatch(last)
    if said is None or not _answers(said["who"], who) or _OPINION.match(last):
        return None
    verb = (said["aux"] or said["short"] or "").lower()
    negative = verb in _NEGATIVE or said["not"] is not None
    if not verb:  # "You sing all the time." - "I do not."
        if family not in ("do", "did") or said["not"] or not said["rest"]:
            return None
    elif verb.startswith("'"):
        if family not in _SHORT[verb]:
            return None
    elif _family(verb) != family:
        return None
    if positive:
        if negative:
            return "Có chứ"
        return "Tất nhiên rồi" if lead in _NEUTRAL_LEADS else "Đúng vậy"
    if negative:  # "You wouldn't." - "Of course I wouldn't."
        return "Tất nhiên là không" if lead == "of course" else None
    return "Không đâu"


def is_short_reply(text: str) -> bool:
    text = text.strip().replace("’", "'")
    return len(text) <= 40 and bool(_REPLY.fullmatch(text) or _BARE.fullmatch(text))


class Exchange:
    """Nhớ vài câu vừa nói trên màn hình và chỗ của chúng, để biết câu đáp cụt đáp lại câu nào.

    Hai câu cùng một cuộc nói chuyện khi nằm cùng khung thoại hoặc sát trên dưới (phụ đề, chat) và
    cách nhau ít giây. Chữ ở góc khác của màn hình không tính.
    """

    def __init__(
        self, max_age_s: float = 15.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._said: deque[tuple[str, str, Rect, float]] = deque(maxlen=8)
        self._max_age_s = max_age_s
        self._clock = clock

    def clear(self) -> None:
        self._said.clear()

    def note(self, text: str, translated: str, rect: Rect) -> None:
        if not translated.strip() or any(t == text for t, *_ in self._said):
            return  # đọc lại câu cũ: giữ chỗ cũ của nó trong mạch thoại
        self._said.append((text, translated, rect, self._clock()))

    def before(self, text: str, rect: Rect) -> tuple[str, str] | None:
        """(câu ngay trước `text`, bản dịch), None khi không có câu nào gần đó vừa hiện."""
        now = self._clock()
        said = list(self._said)
        for i, (known, *_) in enumerate(said):
            if known == text:  # câu này đã hiện: đáp án phải như lần trước, không theo câu mới hơn
                now, said = said[i][3], said[:i]
                break
        for known, translated, where, at in reversed(said):
            if now - at > self._max_age_s:
                return None
            if _same_talk(where, rect):
                return known, translated
        return None


def _same_talk(a: Rect, b: Rect) -> bool:
    gap = max(a.y, b.y) - min(a.y + a.h, b.y + b.h)
    overlap = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
    return overlap > 0 and gap <= 2.5 * min(a.h, b.h)
