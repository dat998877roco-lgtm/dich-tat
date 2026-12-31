"""Giữ một cặp xưng hô trong mỗi câu dịch.

Model nhỏ chạy trên máy hay trộn hai cặp trong một câu (gemma4 E2B, đo 25/12): "Tôi có thể, nhưng
ngươi phải mang ba vảy rồng đến cho ta", hoặc tâu với vua mà gọi "ngươi". Sửa trên bản dịch, không
gọi model thêm. Ý tưởng dò cặp lệch học từ NhatJiroC/vietgame-localizer (MIT); mã viết riêng.

Chỉ sửa khi chắc: câu có lời dẫn trong ngoặc kép hoặc hai người nói ("- A. - B.") thì để nguyên.
"""

from __future__ import annotations

import re
from collections.abc import Callable

MAX_CHARS = 200  # đoạn dài là lời kể, không phải một câu thoại


def _word(body: str) -> re.Pattern[str]:
    return re.compile(rf"(?<!\w)(?:{body})(?!\w)", re.IGNORECASE)


# "chúng tôi", "bầy tôi" không phải tự xưng một mình; "con ngươi", "lông mày" là bộ phận mặt.
TOI = _word(r"(?<!chúng )(?<!bọn )(?<!bề )(?<!bầy )(?<!vua )tôi(?! tớ\b)|tớ(?<!tôi tớ)")
TA = _word(
    r"(?<!chúng )(?<!bọn )(?<!người )(?<!hắn )(?<!anh )(?<!chị )(?<!cô )(?<!ông )(?<!bà )(?<!cậu )"
    r"(?<!gã )(?<!lão )(?<!nước )(?<!dân )(?<!quân )(?<!phe )ta"
)
_TAO = _word("tao")
NGUOI = _word(r"(?<!con )ngươi")
MAY = _word(r"(?<!lông )(?<!chân )(?<!đôi )(?<!cau )(?<!ăn )mày(?! râu\b)")
BAN = _word(
    r"(?<!người )(?<!kết )(?<!làm )(?<!đồng )(?<!tình )(?<!những )(?<!một )(?<!hai )bạn"
    r"(?! (?:bè|gái|trai|thân|học|đời|đồng|của|cũ|tốt)\b)"
)
CAU = _word(r"cậu(?! (?:ấy|ta|bé|chủ|út|ruột|mợ)\b)")
NGAI = _word(r"ngài(?! ấy\b)")

TWO_VOICES = re.compile(
    r"[\"“”‘«»「」『』]|(?:^|\s)'\S|(?:^|\s)[-–—]\s*\S.*\s[-–—]\s*\S|[.!?…]\s*[-–—]\s*\w", re.DOTALL
)
# Câu gốc nói "we", "let's": "ta" có thể là "chúng ta" ("Ta đi thôi"), đừng đổi.
_WE = re.compile(r"\b(?:we|us|our|ours|let's|lets)\b|我们|私たち|우리", re.IGNORECASE)
_FIRST_PERSON = re.compile(r"\b(?:I|me|my|mine|myself)\b|[私俺僕我朕]|[나내저제]", re.IGNORECASE)

# Tiếng gọi người đang nghe. "Her Majesty", "You are my queen" không phải tiếng gọi vua.
_END = r"\s*(?:[,.!?…]|-|$)"
_KING = re.compile(
    rf"\byour majesty\b|(?:^|[,.!?…]\s*)(?:yes |no |oh |o )?my (?:king|queen|liege){_END}"
    r"|(?:^|[、。，,！？!?\s])(?:国王|女王)?陛下(?=[、。，,！？!?…\s]|$)"
    r"|(?:^|[,.!?\s])폐하(?=[,.!?…\s]|$)",
    re.IGNORECASE,
)
_LORD = re.compile(
    rf"\byour (?:grace|highness|excellency|honou?r)\b"
    rf"|(?:^|[,.!?…]\s*)(?:yes |no )?(?:my lord|milord|m'lord|sir){_END}",
    re.IGNORECASE,
)


def _put(word: str) -> Callable[[re.Match[str]], str]:
    return lambda m: word[0].upper() + word[1:] if m[0][0].isupper() else word


def _swap(text: str, word: str, *patterns: re.Pattern[str]) -> str:
    for pattern in patterns:
        text = pattern.sub(_put(word), text)
    return text


def fix_pairs(source: str, text: str) -> str:
    """Bản dịch với cặp xưng hô khớp nhau, hoặc y nguyên khi không chắc."""
    if len(source) > MAX_CHARS or TWO_VOICES.search(source) or TWO_VOICES.search(text):
        return text
    ta = () if _WE.search(source) else (TA,)
    if _KING.search(source):
        # "Ngài sẽ không hối hận đâu, bệ hạ": đã có tiếng gọi rồi thì không lặp lại.
        you = "ngài" if "bệ hạ" in text.lower() else "bệ hạ"
        text = _swap(text, you, NGUOI, MAY, BAN, CAU, NGAI)
        return _swap(text, "thần", TOI, *ta, _TAO)
    if _LORD.search(source):
        text = _swap(text, "ngài", NGUOI, MAY, BAN, CAU)
        return _swap(text, "tôi", *ta, _TAO)
    if NGUOI.search(text):
        if _TAO.search(text):
            return _swap(text, "mày", NGUOI)
        return _swap(text, "ta", TOI)
    if MAY.search(text):
        return _swap(text, "tao", TOI, *ta)
    if ta and BAN.search(text) and TA.search(text) and _FIRST_PERSON.search(source):
        return _swap(text, "tôi", TA)
    return text
