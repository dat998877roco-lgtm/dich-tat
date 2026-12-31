"""Câu đáp rất ngắn ("네.", "왜?", "好。", "Stop.") có đáng tin không.

Câu đáp ngắn hay bị mất ở hai chỗ: câu chỉ một chữ Hán, Hàn, Nhật bị coi là câu bịa, và tiếng ngắn
hơn 250 ms bị coi là tiếng động. Bỏ hẳn hai ngưỡng ấy thì tiếng gõ, tiếng súng thành phụ đề. Đo
trên 1.000 đoạn tiếng động (31/12/2026), SenseVoice bịa ra gần như chỉ mấy tiếng đệm ("Yeah.",
"うん。", "嗯。", "哦。"), hoặc chữ khác mà nó không chắc. Nên chỉ nhận khi máy rất chắc và đó không
phải tiếng đệm.

Ý "ngưỡng 250 ms làm mất はい, うん" lấy từ báo cáo đo của ishiki-emo/mojicast (MIT); mã tự viết.
"""

from __future__ import annotations

import unicodedata

SURE = -0.3  # độ chắc (logprob) thấp hơn thì không tin
SURE_HAN = -0.2  # một chữ Hán: tiếng động từng ra "是。" -0,28, "对。" -0,29

_FILLER_WORDS = frozenset("yeah oh uh ah um hmm mm mhm huh eh the you i a okay ok".split())
_FILLER_CHARS = frozenset("うんあはーぁぅへ아어음으오흠하허흐그嗯啊哦唉呃哎哼呵嘿喔噢呀切")


def is_sure_reply(text: str, logprob: float, short: bool = False) -> bool:
    """Câu một chữ, hoặc câu nghe từ một tiếng rất ngắn (`short`), có phải lời thật không."""
    letters = [ch for ch in unicodedata.normalize("NFKC", text).lower() if ch.isalpha()]
    if not letters or logprob < SURE:
        return False
    if all(ch in _FILLER_CHARS for ch in letters):
        return False
    latin = all("a" <= ch <= "z" for ch in letters)
    if latin:
        return len(letters) > 1 and "".join(letters) not in _FILLER_WORDS
    if len(letters) == 1 and "\u4e00" <= letters[0] <= "\u9fff":
        return not short and logprob >= SURE_HAN
    return True
