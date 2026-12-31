"""Xưng hô theo tiếng gọi có sẵn trong câu: "お兄ちゃん、助けて！" là em nói với anh.

Dịch từng câu thì bộ dịch hay rơi về "tôi", "ngươi" dù câu gốc gọi thẳng "Dad", "오빠", "师父".
Bộ dịch nháp còn lẫn vai: "Anh ơi, cứu anh!". Ở đây chỉ xét câu có tiếng gọi rõ ràng, đứng đầu hay
cuối câu và có dấu ngăn, nên biết chắc người nghe là ai và người nói tự xưng thế nào.

Hai chỗ dùng:
- `fix_called`: sửa trên bản dịch, cho mọi bộ dịch.
- `as_child`, `from_child`: cho bộ dịch nháp Nhật, Hàn. Model rất chắc tay với câu con nói với bố,
  nên thay tiếng gọi bằng "お父さん", dịch xong đổi "bố" thành "anh", "con" thành "em".

Ý tưởng xét tiếng gọi học từ khoale38/screen-translator (MIT); mã viết riêng.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import NamedTuple

from dichtat.context.pairs import BAN, CAU, MAX_CHARS, MAY, NGAI, NGUOI, TA, TOI, TWO_VOICES


class Call(NamedTuple):
    word: str  # tiếng gọi trong câu gốc
    start: int
    end: int
    you: str  # gọi người nghe
    me: str  # người nói tự xưng; "" = không biết


_DAD, _MOM = ("bố", "con"), ("mẹ", "con")
_GRANDPA, _GRANDMA = ("ông", "cháu"), ("bà", "cháu")
_BROTHER, _SISTER = ("anh", "em"), ("chị", "em")
_UNCLE, _AUNT = ("chú", "cháu"), ("cô", "cháu")
_MASTER, _SENIOR, _BOSS = ("sư phụ", "con"), ("tiền bối", "em"), ("sếp", "em")
# Bề trên gọi bề dưới. Không biết là bố hay mẹ nói nên tự xưng "ta"; với em thì giữ từ đang có.
_CHILD, _YOUNGER = ("con", "ta"), ("em", "")
_BELOW = ("con", "em", "đệ", "muội")

_TITLES: dict[str, dict[str, tuple[str, str]]] = {
    "en": {
        r"dad|daddy|papa|father": _DAD,
        r"mom|mum|mommy|mummy|mama|mother": _MOM,
        r"grandpa|grandfather": _GRANDPA,
        r"grandma|granny|grandmother": _GRANDMA,
        r"uncle": _UNCLE,
        r"aunt|auntie|aunty": _AUNT,
        r"son|my son|my child": _CHILD,
        r"big brother": _BROTHER,
        r"big sister|big sis": _SISTER,
        r"little brother|little sister|little bro|little sis": _YOUNGER,
    },
    "ja": {
        r"お?父(?:さん|ちゃん|様|上)|親父|パパ": _DAD,
        r"お?母(?:さん|ちゃん|様|上)|ママ": _MOM,
        r"お?(?:じい|爺|祖父)(?:ちゃん|さん|様)": _GRANDPA,
        r"お?(?:ばあ|婆|祖母)(?:ちゃん|さん|様)": _GRANDMA,
        r"お?(?:兄|にい)(?:ちゃん|さん|様|上)|兄貴": _BROTHER,
        r"お?(?:姉|ねえ)(?:ちゃん|さん|様|上)|姉貴": _SISTER,
        r"(?:おじ|叔父|伯父)(?:ちゃん|さん|様)": _UNCLE,
        r"(?:おば|叔母|伯母)(?:ちゃん|さん|様)": _AUNT,
        r"お?師匠(?:様|さま)?": _MASTER,
        r"先輩": _SENIOR,
        r"部長|課長": _BOSS,
        r"息子よ|娘よ|我が子よ": _CHILD,
        r"弟よ|妹よ": _YOUNGER,
    },
    "ko": {
        r"아빠|아버지|아버님": _DAD,
        r"엄마|어머니|어머님": _MOM,
        r"할아버지": _GRANDPA,
        r"할머니": _GRANDMA,
        r"오빠|형님|형": _BROTHER,
        r"언니|누나": _SISTER,
        r"아저씨|삼촌": _UNCLE,
        r"아줌마|아주머니|고모": _AUNT,
        r"이모": ("dì", "cháu"),
        r"스승님|사부님|사부": _MASTER,
        r"선배님|선배": _SENIOR,
        r"부장님|팀장님|과장님|대리님": _BOSS,
        r"아들아|아들|딸아|딸|얘야|애야|아가": _CHILD,
        r"동생아": _YOUNGER,
    },
    "zh": {
        r"爸爸|老爸|爸|父亲|父親|爹爹|爹": _DAD,
        r"妈妈|媽媽|老妈|老媽|妈|媽|母亲|母親|娘亲|娘親|娘": _MOM,
        r"爷爷|爺爺|外公": _GRANDPA,
        r"奶奶|外婆": _GRANDMA,
        r"哥哥|大哥|二哥|三哥|哥|学长|學長": _BROTHER,
        r"姐姐|大姐|二姐|姐|姊姊|学姐|學姐": _SISTER,
        r"叔叔|大叔": _UNCLE,
        r"阿姨": ("dì", "cháu"),
        r"舅舅": ("cậu", "cháu"),
        r"师父|師父|师尊|師尊": _MASTER,
        r"师兄|師兄|大师兄|大師兄": ("huynh", ""),
        r"师姐|師姐|大师姐|大師姐": ("tỷ", ""),
        r"老公": ("anh", "em"),
        r"老婆": ("em", "anh"),
        r"经理|經理": _BOSS,
        r"儿子|兒子|女儿|女兒|闺女|閨女|孩子|乖孩子|傻孩子|徒儿|徒兒": _CHILD,
        r"弟弟|妹妹|小弟|小妹": _YOUNGER,
        r"师弟|師弟|小师弟|小師弟": ("đệ", ""),
        r"师妹|師妹|小师妹|小師妹": ("muội", ""),
        r"姑姑": _AUNT,
        r"伯伯|伯父": ("bác", "cháu"),
        r"小姐|姑娘": ("cô", ""),
    },
}

# Lời đệm hay đứng trước tiếng gọi: "Hey, Dad,", "ごめん、お姉ちゃん".
_LEAD = {
    "en": r"(?:hey|oh|no|yes|yeah|look|please|sorry|thanks|thank you|hi|hello|okay|ok|but|and|well|"
    r"so|wait|come on)[,!.\s]+",
    "ja": r"(?:ねえ|ねぇ|あの|あ|え|はい|うん|でも|もう|おい|さあ)[、,！!？?…\s]+",
    "ko": r"(?:네|응|야|아|저기|근데|그런데|아니|자)[,!?.…\s]+",
    "zh": r"(?:喂|啊|哎|嗯|好|不|是|对不起|對不起|谢谢|謝謝)[，,！!？?…\s]+",
}
# Phụ đề Hàn thường bỏ dấu phẩy: "오빠 나 잊었어?". "오빠 친구" là bạn của anh, không phải gọi.
_KO_GOES_ON = (
    r"(?=\s(?:나|난|저|전|내가|제가|나도|저도|너무|왜|어디|뭐|빨리|이거|지금|잠깐|잠깐만|우리|같이|미안|"
    r"고마워|제발|괜찮아|안|여기)(?:[\s,.!?]|$))"
)
_KO_SAID = r"(?<=[요해야지어아다까니자워네게래마][\s])"

_QUOTE = r"[\s\"'“”‘’«»「」『』（）()\-–—…・]*"
_LABEL = r"(?:[^\s:：]{1,16}(?: [^\s:：]{1,16})?\s?[:：]\s?)?"  # "Yuki: Dad, ..."


def _patterns(lang: str) -> list[tuple[re.Pattern[str], tuple[str, str]]]:
    found = []
    for words, pair in _TITLES[lang].items():
        words = "|".join(sorted(words.split("|"), key=len, reverse=True)) if lang != "ja" else words
        after = r"(?=\s*[,，、!！?？…~～]|\.{2,}|[.。]\s*\S)"
        before = (
            r"(?<=[,，、]\s)" if lang == "en" else r"(?<=[,，、。!！?？])\s?|(?<=[,，、!！?？]\s)"
        )
        if lang == "ko":
            after, before = f"(?:{after}|{_KO_GOES_ON})", f"{before}|{_KO_SAID}"
        head = rf"^{_LABEL}{_QUOTE}(?:{_LEAD[lang]})?(?P<a>{words}){after}"
        tail = rf"(?:{before})(?P<b>{words})(?=[.。!！?？…~～\"”」』)\s]*$)"
        found.append((re.compile(f"{head}|{tail}", re.IGNORECASE), pair))
    return found


_PATTERNS = {lang: _patterns(lang) for lang in _TITLES}
_ALONE = {
    lang: re.compile(
        rf"(?:^|[,，、!！])\s*(?:{'|'.join(titles)})(?=\s*[,，、!！.。?？])", re.IGNORECASE
    )
    for lang, titles in _TITLES.items()
}
_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
_HANGUL = re.compile(r"[가-힣]")
_HAN = re.compile(r"[㐀-鿿]")


def _lang(text: str) -> str:
    if _HANGUL.search(text):
        return "ko"
    if _KANA.search(text):
        return "ja"
    return "zh" if _HAN.search(text) else "en"


# Lời thoại Nhật hay nằm trọn trong một cặp 「」: vẫn là một người nói.
_WRAPPED = re.compile(r"^\s*[\"“「『](?P<body>[^\"“”「」『』]+)[\"”」』]\s*$")


def _two_voices(text: str) -> bool:
    m = _WRAPPED.match(text)
    return bool(TWO_VOICES.search(m["body"] if m else text))


def find_call(source: str) -> Call | None:
    """Tiếng gọi người nghe trong câu gốc; None khi không có, không chắc, hay gọi hai người."""
    if len(source) > MAX_CHARS or _two_voices(source):
        return None
    lang = _lang(source)
    if len({m[0].strip(" ,，、!！").lower() for m in _ALONE[lang].finditer(source)}) > 1:
        return None  # "Mom, Dad, ..."
    found: Call | None = None
    for pattern, (you, me) in _PATTERNS[lang]:
        m = pattern.search(source)
        if m is None:
            continue
        if found is not None:
            return None
        group = "a" if m["a"] else "b"
        found = Call(m[group], *m.span(group), you, me)
    return found


_SENTENCE_END = re.compile(r"(?<![.…])[.!?]\s+(?=\S)")  # "Tôi... tôi không biết" là một câu


def _leads(source: str, call: Call) -> bool:
    """Tiếng gọi mở đầu lời nói (kể cả sau lời đệm), không phải đứng ở cuối."""
    return bool(re.search(r"\w", source[call.end :]))


def _put(word: str) -> Callable[[re.Match[str]], str]:
    return lambda m: word[0].upper() + word[1:] if m[0][0].isupper() else word


# Model có thể chọn từ khác cùng nghĩa: đã viết "Cha ơi" thì gọi tiếp là "cha".
_SAME = {
    "bố": ("bố", "cha", "ba", "phụ thân"),
    "mẹ": ("mẹ", "má"),
    "chú": ("chú", "bác", "cậu", "dượng"),
    "cô": ("cô", "dì", "bác", "thím", "bà"),
}


# HachimiMT học truyện mạng nên để nguyên tiếng gọi Hán Việt; phim và game đời nay nghe rất lạ.
_HAN_VIET = {
    you: re.compile(rf"(?<!\w)(?:{words})(?!\w)", re.IGNORECASE)
    for you, words in {
        "anh": "đại ca|ca ca|ca|học trưởng|lão công",
        "em": "lão bà",
        "chị": "tỷ tỷ|tỷ|học tỷ",
        "chú": "thúc thúc",
        "cậu": "cữu cữu",
        "ông": "gia gia|ngoại công",
        "bà": "nãi nãi|ngoại bà",
        "mẹ": "nương",
    }.items()
}


def _chosen(you: str, text: str) -> str:
    for word in _SAME.get(you, ()):
        if re.search(rf"(?<!\w){word}(?=\s*(?:ơi|à|ạ|[,.!?…]|$))", text, re.IGNORECASE):
            return word
    return you


def fix_called(source: str, text: str) -> str:
    """Bản dịch của câu có tiếng gọi: "tôi", "ngươi" chung chung đổi thành đúng vai."""
    call = find_call(source)
    if call is None or _two_voices(text):
        return text
    # "Thank you. You're welcome, Dad.": tiếng gọi ở cuối chỉ chắc cho câu cuối, câu trước có thể
    # là của người kia.
    at = 0
    if not _leads(source, call):
        at = max((m.end() for m in _SENTENCE_END.finditer(text)), default=0)
    before, text = text[:at], text[at:]
    chinese = _lang(source) == "zh"
    if chinese and call.you in _HAN_VIET:
        text = _HAN_VIET[call.you].sub(_put(call.you), text)
        text = re.sub(rf"^(\W*{call.you}),", r"\1 ơi,", text, count=1, flags=re.IGNORECASE)
    # "ta" ở đây là một mình người nói, không phải "chúng ta"
    old = chinese or call.you == "sư phụ" or bool(NGUOI.search(text))
    if call.me:
        text = TOI.sub(_put(call.me), text)
        if old:
            text = TA.sub(_put(call.me), text)
    you = _chosen(call.you, text)
    wrong = [NGUOI, MAY]
    if you != "cậu":
        wrong.append(CAU)
    if _lang(source) != "en":  # "you" tiếng Anh còn là "người ta nói chung"
        wrong += [BAN, NGAI]
    elif call.you in _BELOW:
        wrong.append(BAN)
    for pattern in wrong:
        text = pattern.sub(_put(you), text)
    return before + text


_FATHER = {"ja": "お父さん", "ko": "아빠"}
_FATHER_VI = re.compile(r"(?<!\w)(?:bố|cha|ba(?=\s*(?:ơi|à|[,.!?])))(?!\w)", re.IGNORECASE)
# "con" đứng trước danh từ là loại từ: "con chó", "con đường".
_CHILD_VI = re.compile(
    r"(?<!các )(?<!đứa )(?<!trẻ )(?<!bọn )(?<!những )(?<!một )(?<!hai )(?<!mấy )\bcon\b"
    r"(?! (?:số|đường|người|tàu|thuyền|dao|sông|suối|mắt|tim|tin|dấu|đập|phố|cái|cháu|chó|mèo|"
    r"chim|cá|gà|vịt|lợn|heo|bò|trâu|ngựa|dê|cừu|hổ|sói|gấu|khỉ|voi|rắn|rồng|thỏ|chuột|cáo|"
    r"quái|quỷ|ma|thú|vật|búp|rối|bài|bạc|mồi|robot|nhện|ong|bướm|muỗi|ruồi|này|đó|kia|ấy)\b)",
    re.IGNORECASE,
)
_FAMILY_VI = re.compile(
    r"(?<!\w)(?:(?:bố|cha|ba) (?:mẹ|con)|con (?:trai|gái|cái)|(?:các|bọn|những|đứa) con)(?!\w)",
    re.IGNORECASE,
)


def as_child(source: str) -> str | None:
    """Câu gốc Nhật, Hàn với tiếng gọi đổi thành tiếng gọi bố; None khi không cần đổi."""
    lang = _lang(source)
    call = find_call(source) if lang in _FATHER else None
    if call is None or call.you in ("bố", "mẹ", "ông", "bà", *_BELOW):  # model tự dịch đúng
        return None
    if any(re.search(words, source) for words, pair in _TITLES[lang].items() if pair is _DAD):
        return None
    return source[: call.start] + _FATHER[lang] + source[call.end :]


def from_child(source: str, text: str) -> str | None:
    """Bản dịch của câu từ `as_child`, đổi về đúng vai; None khi model không dịch như lời con."""
    call = find_call(source)
    if call is None or _FAMILY_VI.search(text) or not _FATHER_VI.search(text):
        return None
    text = _FATHER_VI.sub(_put(call.you), _CHILD_VI.sub(_put(call.me), text))
    if call.you in ("anh", "chị", "chú", "cô", "dì"):  # "Anh, em..." -> "Anh ơi, em..."
        text = re.sub(rf"^(\W*{call.you}),", r"\1 ơi,", text, count=1, flags=re.IGNORECASE)
    return text
