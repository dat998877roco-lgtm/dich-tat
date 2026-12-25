"""Bỏ tiếng ngập ngừng, nói lắp trong lời nói trước khi dịch.

Người nói thật hay ngắc ngứ: "I I think we, we should, uh, we should leave". Model nhỏ chép cả
chỗ lặp và "ừm, ờ" vào phụ đề: "Tôi, tôi nghĩ...", "Ngươi ngươi ngươi đừng qua đây!".
Ý tưởng từ subglass (vadym-mykhalchuk, MIT, `asr/stabilizer.py`,
chỉ có tiếng Anh); mã và luật cho tiếng Nhật, Hàn, Trung viết riêng.

Chỉ bỏ khi chắc là ngập ngừng. Lặp để nhấn mạnh ("No, no!", "빨리, 빨리!") thì giữ: phần lặp chỉ
bị bỏ khi câu còn nói tiếp ngay sau nó. Từ vừa là tiếng đệm vừa có nghĩa ("그", "その", "那个")
chỉ bỏ khi câu có dấu hiệu ngập ngừng khác.
"""

from __future__ import annotations

import re

# Chỗ ngắt giữa hai lần nói, tiếng Anh: "I don't, I mean, I don't know".
_PAUSE = r"(?:\s*(?:,|\.{2,}|…+|-|—|–)+\s*(?:(?:i mean|you know),\s*)?|\s+)"
_GAP = "\ue000"  # chỗ vừa bỏ một tiếng đệm
_CJK_PAUSE = rf"[,，、…{_GAP}]+\s*(?=\S)"
_START = rf"(?:(?<=^)|(?<=[,，、。.!?！？…\s{_GAP}]))"  # đầu câu, sau dấu câu hay khoảng trắng
_CLAUSE = rf"(?:(?<=^)|(?<=[,，、。.!?！？…{_GAP}])|(?<=[,.!?…-] ))"  # đầu một vế câu
_GAP_COMMA = re.compile(rf"[,，、]\s*{_GAP}+")
_JA = "ぁ-ゖァ-ヺー一-鿿々"

# --- tiếng Anh ---
# "UM", "ER" viết hoa là chữ tắt; "Uh-huh" là câu trả lời.
_EN_FILLER = re.compile(
    r"(?P<before>,|\.{3}|…)?\s*(?<![\w-])(?:[Uu]h+m*|[Uu]m+|[Ee]rm?)(?![\w-]|\s+huh)"
    r"(?P<after>,|\.{3}|…)?"
)
# Từ hay bị nói lặp lúc nghĩ. Không có "no", "so", "very", "please"...: lặp là nhấn mạnh.
_HEADS = (
    r"(?:i|we|you|he|she|it|they|the|a|an|and|but|to|of|in|on|at|for|with|if|my|your|his|our|"
    r"their|this|these|those|was|were|are|am|do|did|does|can|could|would|should|will|what|how|why|"
    r"who|where|when|there|(?:i|we|you|he|she|it|they|let|what|there|that|who)['’](?:s|m|re|ve|ll|d)|"
    r"don['’]t|didn['’]t|can['’]t|because|just|maybe|before|after|from|about|or)"
)
_EN_HEAD_LAST = re.compile(rf"\b(?:{_HEADS}|that|so)$", re.IGNORECASE)
# "tries and tries and tries" là cố ý.
_EN_REPEAT = re.compile(
    rf"\b({_HEADS}|(?!(?:and|or)\b){_HEADS}(?:\s+[\w'’]+){{1,3}}?)(?:{_PAUSE}\1)+(?=\s+[\w'’])",
    re.IGNORECASE,
)
# "the server is, is down". Không có dấu phẩy thì có thể đúng ngữ pháp ("what it is is ...").
# "the address is, is there ..." là câu hỏi mới.
_EN_IS = re.compile(
    r"\b(is|had|that),\s+(?=\1\s+(?!(?:there|it|he|she|this|that)\b)[\w'’])", re.IGNORECASE
)
# "W-what", "I-I", "Th-that's". Hai chữ thì chỉ phụ âm kép: "re-read", "co-coordinate" là từ thật.
_EN_STUTTER = re.compile(r"\b([a-z]|th|sh|ch|wh|ph)(?:-\1)*-(?=\1)", re.IGNORECASE)

_EN_NEW_SENTENCE = re.compile(r"(?<=[a-z][.!?] )[a-z]")  # "... Uh, you know what?"

# --- tiếng Nhật ---
_JA_FILLER = re.compile(
    rf"{_START}(?:え[ーえ]*っ?と[ーね]*|え[ー〜]+|あの[ーう〜]+|うー*んと[ーね]*|そのー+|んー+と?)"
    rf"{_CJK_PAUSE}"
)
_JA_SOFT = re.compile(rf"{_START}(?:あの|その|なんていうか){_CJK_PAUSE}")
# "ま、待って", "な、何を": tiếng gọi "な、君も" (này, cậu) thì giữ.
_JA_COMMON = re.compile(rf"{_START}(?:ま、(?=待)|な、(?=何))")
# "う、嘘": tiếng đầu của chữ Hán. Không có あ, え, お, で, と, ね, よ, ま, な: hay là
# tiếng gọi, cảm thán, từ nối.
_JA_ONSET = re.compile(
    rf"{_START}[いうかきくけこしすせそたちつてにぬのひふへみむもやゆらりるれろわ"
    rf"がぎぐげござじずだどばびぶべぼ]、(?=[一-鿿])"
)

# --- tiếng Hàn ---
_KO_FILLER = re.compile(rf"{_START}(?:으?음+|어+){_CJK_PAUSE}")
_KO_SOFT = re.compile(rf"{_START}(?:그|저|저기|막|뭐지|뭐랄까|그게){_CJK_PAUSE}")
_KO_ONSET = re.compile(rf"{_CLAUSE}([가-힣]){_CJK_PAUSE}(?=([가-힣])\s?[가-힣])")
_KO_EMPHASIS = frozenset("아니 아뇨 안돼 제발 그래 네 예 빨리 워 노 가자 자 야 와 아 어 오".split())

# --- tiếng Trung ---
_ZH_FILLER = re.compile(rf"{_START}[嗯呃额]+{_CJK_PAUSE}")
_ZH_SOFT = re.compile(rf"{_START}(?:那个|这个|那個|這個|就是说|就是說|就是)+{_CJK_PAUSE}")
_ZH_DOUBLE = re.compile(r"([我你您他她它])\1+(?=[一-鿿])")


def _repeat(chars: str, longest: int, gap: str = "") -> re.Pattern[str]:
    """Cụm mở đầu một vế, nói lại rồi nói tiếp: "敵が、敵が後ろ". Phải bắt đầu vế: "毎日、日記"
    không phải nói lặp."""
    return re.compile(
        rf"{_CLAUSE}([{chars}]{{1,{longest}}})((?:{_CJK_PAUSE}\1)*){_CJK_PAUSE}(?=\1{gap}[{chars}])"
    )


_REPEAT = {"ja": _repeat(_JA, 8), "ko": _repeat("가-힣", 6, r"\s?"), "zh": _repeat("一-鿿", 5)}
_FILLER = {"ja": (_JA_FILLER, _JA_COMMON, _JA_ONSET), "ko": (_KO_FILLER,), "zh": (_ZH_FILLER,)}
_SOFT = {"ja": _JA_SOFT, "ko": _KO_SOFT, "zh": _ZH_SOFT}


_COUNTING = re.compile(r"[一二三四五六七八九十百千万]+$")  # "十、十一、十二"


def _drop_repeat(m: re.Match[str]) -> str:
    """Nói ba lần liền một từ dài ("チン、チン、チン") hay từ nhấn mạnh thì là cố ý: giữ."""
    word, more = m.groups()
    meant = (more and len(word) > 1) or word in _KO_EMPHASIS or _COUNTING.match(word)
    return m[0] if meant else ""


def _korean_onset(m: re.Match[str]) -> str:
    """ "사, 살려": âm tiết nói lắp thiếu phụ âm cuối. Cùng phụ âm đầu và nguyên âm."""
    a, b = (divmod(ord(ch) - 0xAC00, 28) for ch in m.groups())
    return "" if a[0] == b[0] and a[1] == 0 and m[1] not in _KO_EMPHASIS else m[0]


def _drop_filler(m: re.Match[str]) -> str:
    """Sau "to", "the", "I'll"... thì nối liền ("need to, um, find"); chỗ khác giữ dấu phẩy."""
    if m["before"] and m["after"] and not _EN_HEAD_LAST.search(m.string[: m.start()]):
        return ", "
    return " "


def _english(text: str) -> str:
    out = _EN_FILLER.sub(_drop_filler, text)
    out = _EN_IS.sub("", _EN_STUTTER.sub("", out))
    for _ in range(3):  # "I was, I was, we were, we were"
        new = _EN_REPEAT.sub(r"\1", out)
        if new == out:
            break
        out = new
    if out == text:
        return text
    out = " ".join(out.split()).strip(", ")
    if text.rstrip().endswith(("...", "…")) and out[-1:].isalnum():
        out += "..."  # "Look, uh..."
    out = _EN_NEW_SENTENCE.sub(lambda m: m[0].upper(), out)
    return out[:1].upper() + out[1:] if text[:1].isupper() else out


def _cjk(text: str, lang: str) -> str:
    out = text
    for pattern in _FILLER[lang]:
        out = pattern.sub(_GAP, out)
    out = _REPEAT[lang].sub(_drop_repeat, out)
    if lang == "zh":
        out = _ZH_DOUBLE.sub(r"\1", out)
    elif lang == "ko":
        out = _KO_ONSET.sub(_korean_onset, out)
    if out == text:
        return text
    # Có ngập ngừng thật: "그", "その", "那个" đứng riêng cũng là tiếng đệm.
    out = _REPEAT[lang].sub(_drop_repeat, _SOFT[lang].sub(_GAP, out))
    # Dấu phẩy trước tiếng đệm chỉ là chỗ ngừng: "역이, 그, 어디예요?" -> "역이 어디예요?".
    out = _GAP_COMMA.sub(" " if lang == "ko" else "", out)
    return out.replace(_GAP, "").strip()


def clean_speech(text: str, lang: str | None) -> str:
    """Lời nói đã bỏ tiếng ngập ngừng. Bỏ xong mà không còn chữ nào ("Um...") thì giữ nguyên."""
    code = (lang or "").split("-")[0].lower()
    if code == "en":
        out = _english(text)
    elif code in _REPEAT:
        out = _cjk(text, code)
    else:
        return text
    return out if any(ch.isalnum() for ch in out) else text
