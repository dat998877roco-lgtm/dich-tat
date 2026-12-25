"""Câu nghe được đã hết ý chưa, để nối mẩu bị cắt giữa chừng rồi dịch lại cả câu (nghe giọng).

Bộ cắt câu ngắt ở chỗ lặng 0,4-0,7 giây hoặc khi câu dài quá 8 giây, nên câu dài bị chia thành mẩu.
Dịch từng mẩu thì cụt: "CEO công ty đã từng nói." rồi "Lúc công ty mới thành lập...". Không nhìn dấu
chấm được: SenseVoice đặt dấu chấm cuối mọi mẩu. Bộ này nhìn chữ ở hai bên chỗ cắt.

Ý nối mẩu trước khi dịch theo Preygle/realtime-subtitles (MIT); luật viết riêng cho app.

Đo 25/12 trên giọng đọc thật (FLEURS dev, CC BY 4.0, 60 đoạn mỗi tiếng Nhật, Hàn, Trung, Anh), nhận
chữ bằng SenseVoice, dịch bằng gemma4 E2B:
- 126 trên 240 đoạn bị cắt thành mẩu. App nối lại 112 trên 145 chỗ cắt giữa câu, không nối nhầm chỗ
  nào trong 12 chỗ đã hết câu;
- 42 đoạn app nối, tự đọc: 31 đoạn có câu cụt khi dịch từng mẩu, 3 đoạn khi dịch cả câu.
Chưa đo hội thoại thật. Hai người mà không biết ai nói (bộ dịch trên mạng) thì có thể nối nhầm.
"""

from __future__ import annotations

import re

MAX_GAP_S = 1.0  # hai mẩu cách nhau lâu hơn thì coi là hai câu
MAX_PIECES = 3  # nối dài mãi thì bản dịch ra chậm, phụ đề đầy màn hình
MAX_CHARS = 300  # chữ Trung, Nhật, Hàn tính gấp đôi

_END = " \t\n.。．!！?？…、，,;；:：\"'”’」』）)"
_COMMA = re.compile(r"[、，,;；:：]\s*$")

# Tiếng Nhật, Hàn: động từ đứng cuối câu, nên hết câu thì đuôi chữ dễ nhận. Không phải đuôi đó là
# còn dở (danh từ, trợ từ, thể "te").
_JA_END = re.compile(
    r"(?:ます|ました|ません|です|でした|だ|だった|ない|なかった|た|だろう|でしょう|よう|ください|"
    r"[るうくすつぬむぶぐ]|い|よ|ね|な|か|わ|ぞ|ぜ|さ|の|もの|こと|って|じゃん|ん|あ|え|お|っ|ー)$"
)
_JA_OPEN = re.compile(r"(?:[はがをにへとてでしばやも]|ので|から|けど|けれど|ながら|たら|なら)$")
_KO_END = re.compile(r"[다요까죠지네어아군래자니냐걸게야해라줘봐돼데구나마려]$")
_KO_OPEN = re.compile(r"(?:는데|은데|ㄴ데|인데|지만|[면며고서])$")
# Tiếng Anh: từ không thể đứng cuối câu, từ mở đầu phần còn lại của câu trước.
_EN_OPEN = set(
    "a an the of to and or but nor for with from into onto as than if because although though "
    "while when where which who whose that my your his her its our their such every some any "
    "between among per by at during until unless whether including".split()
)
_EN_GOES_ON = set("or and but which who whose that than because to of with from into by as".split())
# Trợ động từ đứng cuối hay là câu trả lời ngắn đã trọn trong hội thoại ("Sure it was.", "Yes I
# can."): chỉ coi là còn dở khi mẩu đã dài. Laptop 25/12, --voice-dialogue-test: "Sure it was." bị
# nối với "See you later.", "Sure." với câu hỏi mới "Which numbers exactly?".
_EN_AUX = set(
    "is are was were be been being am can could will would should must may might has had".split()
)
_EN_AUX_MIN_WORDS = 5
_EN_ASK = set("what which who whose where when why how".split())
# Tiếng Trung: chữ không thể đứng cuối câu, chữ mở đầu phần còn lại của câu trước.
_ZH_OPEN = re.compile(
    r"(?:[的和与及或把被对向从在是为给让使将但而且并跟比等]|因为|所以|如果|虽然|例如|比如|或者|或者说|"
    r"包括|表示|认为|觉得|以及|通过|关于|有许多|有很多|一些)$"
)
_ZH_GOES_ON = re.compile(r"(?:[的和与及或而但并也才被称]|例如|以及|以至|或者|能够|从而|分为|底部)")


def join_pieces(text: str, after: str, language: str | None) -> str:
    """Hai mẩu thành một câu: bỏ dấu câu bộ nhận giọng tự đặt ở chỗ cắt."""
    space = "" if language in ("ja", "zh", "yue") else " "
    return text.rstrip(_END) + space + after.strip()


def fits(text: str, pieces: int) -> bool:
    """Câu đã nối còn đủ ngắn để dịch và hiện một lượt."""
    wide = sum(1 for ch in text if ch >= "\u1100")
    return pieces <= MAX_PIECES and len(text) + wide <= MAX_CHARS


def unfinished(text: str, after: str, language: str | None) -> bool:
    """`text` còn dở và `after` nói tiếp nó. Chỉ gọi với hai mẩu cùng người nói, cách nhau ngắn."""
    if not text.strip() or not after.strip():
        return False
    if _COMMA.search(text):
        return True
    said, rest = text.rstrip(_END), after.strip()
    if not said:
        return False
    if language == "ja":
        return bool(_JA_OPEN.search(said)) or not _JA_END.search(said)
    if language == "ko":
        return bool(_KO_OPEN.search(said)) or not _KO_END.search(said)
    if language in ("zh", "yue"):
        return bool(_ZH_OPEN.search(said) or _ZH_GOES_ON.match(rest))
    if language == "en":
        words = re.split(r"\s+", said.lower())
        first = re.split(r"[\s,]+", rest.lower())[0]
        if words[-1] in _EN_OPEN:
            return True
        if words[-1] in _EN_AUX:
            return len(words) >= _EN_AUX_MIN_WORDS
        if first in _EN_ASK and rest.endswith("?"):
            return False  # câu hỏi mới: "Sure." rồi "Which numbers exactly?"
        return first in _EN_GOES_ON
    return False
