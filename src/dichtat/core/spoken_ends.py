"""Chỗ hết câu trong lời nói tiếng Nhật, Hàn không có dấu câu (phụ đề YouTube tự tạo).

Hai tiếng này đặt động từ ở cuối câu với đuôi lịch sự rất dễ nhận: です, ます, 습니다, 어요. Dò
đuôi thì không cần model; model tốt cho hai tiếng này nặng từ 37 tới hơn 400 MB. Đo trong máy ảo
31/12/2026, bản nháp Firefox: tiếng Hàn (53 đoạn FLEURS, văn viết) BLEU 23,3 -> 26,1; tiếng Nhật
(100 đoạn diễn thuyết) điểm gần như không đổi nhưng câu không còn bị cắt giữa chừng.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

# Đuôi câu, rồi trợ từ cuối câu nếu có. Theo sau là が, から, けど, と... thì câu còn nối tiếp.
_JA_END = re.compile(
    r"(?:です|ます|でした|ました|ません|ませんでした|でしょう|ましょう|ください|下さい)"
    r"(?P<ask>か(?!ら))?(?:よね|ねえ|ね|よ|な(?!ぜ|ん|の|ど)|わ)?"
    r"(?!でした|が|から|けど|けれど|けども|ので|のに|のは|のが|のを|のも|のと|し(?!か)|と|って|たら|れば"
    r"|ゆえ|ものの|か|よ|ね|ん|く|こと|よう|ー|、|。|$)"
)
# Hết một vế: "..., nên ...", "... nhưng ...". Chỉ dùng khi câu dài quá phải ngắt.
_JA_PAUSE = re.compile(
    r"(?:(?:です|ます|でした|ました|ません|ない|[たるいうくすむ])(?:が|けれども|けれど|けど|から|ので|のに|し)"
    r"|れば|たら|ながら|ために)(?=[^、。\u3040-\u309f])"
)
_KO_ASK = re.compile(r"(?:[가-힣]니까|까요|나요|가요|을까|ㄹ까)$")
_KO_END = re.compile(r"(?:니다|시다|[가-힣]요|[가-힣]죠|[었았했였겠있없]다|한다|된다|이다|[는]다)$")
_KO_PAUSE = re.compile(
    r"(?:지만|는데|은데|인데|니까|면서|어서|아서|해서|으며|하며|하고|했고|었고|았고|이고|라면|다면|으면|하면|되면)$"
)
_KO_NOT = re.compile(
    r"(?:필요|중요|주요|수요|개요|소요|강요|동요|가요|민요|아니요|하고요|그리고요|보다|마다|바다|다다)$"
)


def _is_formal_ask(word: str) -> bool:
    """Đuôi hỏi "합니까"; "하니까" là "vì": trước 니까 phải có phụ âm cuối ㅂ."""
    if not word.endswith("니까") or len(word) < 3:
        return False
    code = ord(word[-3]) - 0xAC00
    return 0 <= code < 11172 and code % 28 == 17


def japanese_ends(words: Sequence[str]) -> list[str]:
    """`words`: từng chữ như core/rolling.tokens cắt; mảnh Latin là một từ."""
    out = [""] * len(words)
    owner = [i for i, w in enumerate(words) for _ in w]
    text = "".join(words)
    for m in _JA_PAUSE.finditer(text):
        out[owner[m.end() - 1]] = "、"
    for m in _JA_END.finditer(text):
        out[owner[m.end() - 1]] = "？" if m["ask"] else "。"
    return out


def korean_ends(words: Sequence[str]) -> list[str]:
    out = []
    for word in words:
        if _is_formal_ask(word) or (_KO_ASK.search(word) and not word.endswith("니까")):
            out.append("?")
        elif _KO_PAUSE.search(word):
            out.append(",")
        elif _KO_END.search(word) and not _KO_NOT.search(word):
            out.append(".")
        else:
            out.append("")
    return out


SPOKEN_ENDS: dict[str, Callable[[Sequence[str]], list[str]]] = {
    "ja": japanese_ends,
    "ko": korean_ends,
}
