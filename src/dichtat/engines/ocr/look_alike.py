"""Chữ Nhật nhìn giống hệt nhau: chọn lại theo chữ đứng cạnh.

一 (số một) và ー (dấu kéo dài), へ và ヘ, 力 (sức) và カ, 口 (miệng) và ロ chỉ khác nhau vài điểm
ảnh, có phông vẽ y như nhau. Model đọc từng ô ảnh nên hay chọn nhầm: "入力" thành "入カ", "ヘビ"
(rắn) thành "へビ", "一つ" thành "ーつ", và bản dịch sai theo. Chữ hai bên thường đủ cho biết là chữ
nào; không đủ thì giữ nguyên.

Vài cặp khác (し đọc thành レ, 自 thành 目, 功 thành 切) không viết được thành quy tắc: hỏi bảng đếm
cụm chữ của char_sense.py xem chữ nào hợp với hai bên hơn hẳn. Chỉ xét đúng chiều model hay đọc
nhầm. Thử nhiều cặp hơn (か/が, っ/つ, ポ/ボ) thì số câu đúng và tên riêng bị hỏng nhiều hơn số câu
sửa được.

Ý và một phần quy tắc theo hàm `mend` của Aashay-Git/yumemiru (MIT), crates/core/src/text.rs.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache

from dichtat.engines.ocr.char_sense import CharTable, table_for

log = logging.getLogger(__name__)

_HIRA = "ぁ-ゖ"
_KATA = "ァ-ヺー"
_KANJI = "一-鿿々"

# Dư một chữ Latin sau dấu hết câu: viền nền bên phải dòng đọc thành "w", "W", "D".
_STRAY_END = re.compile(rf"(?<=[{_HIRA}{_KATA}{_KANJI}][。！？!?])\s?[wWDi]$")

_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), to)
    for pattern, to in (
        # 一声一つ: sau chữ Hán không có dấu kéo dài.
        (rf"(?<=[{_KANJI}])ー(?=[{_KANJI}ぁ-ゖ、。])", "一"),
        # 彼女は一財産: sau trợ từ (không phải tiếng kêu "はー" đầu câu) là số một.
        (rf"(?<=[{_HIRA}{_KATA}{_KANJI}][はがをにでともの])ー(?=[{_KANJI}ァ-ヺ])", "一"),
        (r"(?<=[はがをにでともなんたるいてし])ー(?=つ(?![っー]))", "一"),
        (r"^ー(?=[度番人つ緒言歩瞬体切気般部方])", "一"),
        # スト一リー: giữa hai chữ katakana là dấu kéo dài.
        (r"(?<=[ァ-ヺ])一(?=[ァ-ヺー])", "ー"),
        # このべッド, 彼女はへビを: sau trợ từ là đầu một từ katakana.
        (r"(?<=[はがをのもにでと、])べ(?=[ァ-ヺー])", "ベ"),
        (r"(?<=[はがをのもにでと、])ぺ(?=[ァ-ヺー])", "ペ"),
        (r"(?:(?<=[がを、])|(?<=[^は]は)|(?<=[^も]の))へ(?=[ァ-ヺ])", "ヘ"),
        # 入カ, 人ロ, 人エ: sau chữ Hán, không có katakana theo sau.
        (rf"(?<=[{_KANJI}])カ(?![{_KATA}所月国年条村町])", "力"),
        (rf"(?<=[{_KANJI}])ロ(?![{_KATA}])", "口"),
        (rf"(?<=[{_KANJI}])エ(?![{_KATA}])", "工"),
        # 第ニ, 十ニ. Sau chữ Hán khác thì ニ có thể là trợ từ trong lời máy móc ("電源ニ切替").
        (rf"(?<=[第十百千万])ニ(?![{_KATA}])", "二"),
        # プログラ厶, 力メラ: chữ Hán lọt vào giữa từ katakana.
        (r"(?<=[ァ-ヺー])力(?=[ァ-ヺー])", "カ"),
        (r"(?<=[ァ-ヺー])口(?=[ァ-ヺー])", "ロ"),
        (r"(?<=[ァ-ヺー])工(?=[ァ-ヺー])", "エ"),
        (r"(?<=[ァ-ヺー])二(?=[ァ-ヺー])", "ニ"),
    )
)

_TO_KATA = str.maketrans("へべぺり", "ヘベペリ")
_TO_HIRA = str.maketrans("ヘベペリ", "へべぺり")
_TWINS = re.compile("[へべぺりヘベペリ]")


def _twin(m: re.Match[str]) -> str:
    text, at = m.string, m.start()
    before, after = text[at - 1 : at], text[at + 1 : at + 2]
    kata_before = bool(re.match(rf"[{_KATA}]", before))
    kata_after = bool(re.match(rf"[{_KATA}]", after))
    word_before = bool(re.match(rf"[{_HIRA}{_KANJI}]", before))
    if kata_before and kata_after:
        if m[0] == "へ":  # カナダへスキーに: trợ từ
            return m[0]
        return m[0].translate(_TO_KATA)
    if not kata_before and not kata_after and (word_before or re.match(rf"[{_HIRA}]", after)):
        return m[0].translate(_TO_HIRA)
    if kata_after and not word_before and after != "ー":  # "へー", "べー" là tiếng kêu
        return m[0].translate(_TO_KATA)
    return m[0]


# Chữ model đọc ra -> chữ có thể mới đúng.
_MISREAD = {
    "レ": "し",
    "目": "自",
    "切": "功",
    "持": "特",
    "莓": "苺",
    "ー": "一",
    "べ": "ベ",
    "力": "カ",
}
_CLEARLY = 4.0  # chữ kia phải hợp hơn e^4, khoảng 55 lần


@lru_cache(maxsize=1)
def _table() -> CharTable | None:
    try:
        return table_for("ja")
    except (OSError, KeyError, ValueError) as e:
        log.warning("Không nạp được bảng cụm chữ tiếng Nhật: %s", e)
        return None


def _by_table(text: str) -> str:
    table = _table() if any(c in _MISREAD for c in text) else None
    if table is None:
        return text
    space = table.code(" ")
    codes = [space, space, *(table.code(c) for c in text), space, space]
    out = list(text)

    def fit(at: int) -> float:
        """Chữ ở `at` hợp với hai chữ trước và hai chữ sau nó tới đâu."""
        return sum(table.fit(*codes[k - 2 : k + 1]) for k in range(at, at + 3))

    for i, char in enumerate(text):
        other = _MISREAD.get(char)
        if other is None or table.code(other) < 0:
            continue
        if char == "レ" and re.match(rf"[{_KATA}]", text[i - 1 : i]):  # キレた, ズレている
            continue
        if char == "力" and not re.match(r"[ァ-ヺ]", text[i + 1 : i + 2]):  # 力いっぱい
            continue
        at = i + 2
        kept, before = codes[at], fit(at)
        codes[at] = table.code(other)
        if fit(at) - before > _CLEARLY:
            out[i] = other
        else:
            codes[at] = kept
    return "".join(out)


def fix_look_alikes(text: str) -> str:
    """Một dòng chữ Nhật vừa đọc, với các chữ nhìn giống nhau đã chọn lại."""
    text = _STRAY_END.sub("", text)
    for pattern, to in _RULES:
        text = pattern.sub(to, text)
    return _by_table(_TWINS.sub(_twin, text))
