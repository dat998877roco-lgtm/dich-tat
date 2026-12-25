"""Chuẩn hóa văn bản trước khi so sánh hoặc tạo khóa cache."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
# Ký tự vô hình hay lẫn trong chữ model trả về: zero-width, BOM, gạch nối mềm, điều khiển hướng.
# Nhiều phông vẽ chúng thành ô vuông hoặc làm lệch dấu.
_INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff]")
_CTRL = re.compile("[\x00-\x08\x0b-\x1f\x7f]")


def normalize_text(text: str) -> str:
    """NFKC + gộp khoảng trắng + bỏ khoảng trắng hai đầu.

    NFKC đưa chữ toàn khổ (Ａ, １) về dạng thường, giúp OCR các font game khác nhau
    vẫn ra cùng một khóa. Không đổi hoa/thường vì "Party" và "party" có thể khác nghĩa
    trong giao diện game.
    """
    return _WS.sub(" ", unicodedata.normalize("NFKC", text)).strip()


def loose_key(text: str, fold_case: bool = True) -> str:
    """Khóa so sánh lỏng: chỉ giữ chữ và số, bỏ dấu phụ, không phân biệt hoa thường.

    Dùng để nhận ra cùng một dòng chữ game qua các lần OCR: nền động (hạt sáng, vệt sáng
    quét qua nút) làm OCR đọc lệch dấu câu, khoảng trắng hay thêm dấu lạ ("archetype" thành
    "archėty'pe", "and earn" thành "and,earn"). fold_case=False giữ hoa thường (bộ nhớ dịch
    phụ: "Party" và "party" có thể khác nghĩa).
    """
    decomposed = unicodedata.normalize("NFKD", text)
    if fold_case:
        decomposed = decomposed.casefold()
    return "".join(ch for ch in decomposed if ch.isalnum() and unicodedata.category(ch) != "Mn")


# Bỏ dấu nháy đi thì thành từ khác: "we're" và "were", "I'll" và "ill".
_OTHER_WORD = re.compile(
    r"\b(?:we['’](?:re|ll|d)|(?:i|he|she)['’](?:ll|d)|it['’]s|won['’]t)\b", re.IGNORECASE
)
_SIGNED = re.compile(r"(?<![\w.)%\]])([+\-−–])\s?(?=[\d.]*\d)")
_IN_NUMBER = re.compile(r"(?<=\d)[.,:/](?=\d)")
_VOICED = {"\u3099", "\u309a"}  # dấu của が, ぱ


def meaning_key(text: str) -> str:
    """Khóa so sánh lỏng cho bộ nhớ dịch: như loose_key (giữ hoa thường) nhưng giữ những dấu làm
    đổi nghĩa. loose_key bỏ hết dấu nên "Damage -5" lấy nhầm bản dịch của "Damage +5", "行くの。"
    của "行くの？", "パス" của "バス". Ý học từ wew571/Live-Trans (Apache-2.0); mã viết riêng.
    """
    t = unicodedata.normalize("NFKC", text)
    asks = "?" in t
    t = _OTHER_WORD.sub(lambda m: re.sub("['’]", "\ue000", m[0]), t)
    t = _SIGNED.sub(lambda m: "\ue001" if m[1] == "+" else "\ue002", t)
    t = _IN_NUMBER.sub("\ue003", t)
    kept = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", t)
        if ch in _VOICED
        or "\ue000" <= ch <= "\ue003"
        or (ch.isalnum() and unicodedata.category(ch) != "Mn")
    )
    # "行きますか。" và "行きますか？" cùng là câu hỏi.
    return kept + "?" if asks and kept and not kept.endswith("か") else kept


_DECIMAL = re.compile(r"(?<=\d)[.,](?=\d{1,2}(?!\d))")


def number_marks(text: str) -> str:
    """Các dấu làm đổi giá trị con số, theo thứ tự: "+5" và "-5", "1.5" và "15" khác nhau. Dấu
    ngăn hàng nghìn ("1,000") không tính: OCR đọc sót thì giá trị vẫn vậy."""
    t = unicodedata.normalize("NFKC", text)
    t = _SIGNED.sub(lambda m: "\ue001" if m[1] == "+" else "\ue002", t)
    t = _DECIMAL.sub("\ue003", t)
    # Chữ số giữ chỗ cho dấu: "+1 2" khác "1 +2".
    return "".join(ch if "\ue001" <= ch <= "\ue003" else "0" for ch in t if _keeps(ch)).rstrip("0")


def _keeps(ch: str) -> bool:
    return ch.isdigit() or "\ue001" <= ch <= "\ue003"


def clean_display_text(text: str) -> str:
    """Chữ bản dịch trước khi hiện: NFC, bỏ ký tự vô hình/điều khiển, giữ xuống dòng.

    NFC gộp dấu rời (a + dấu sắc ghép) thành chữ dựng sẵn "á": phông chỉ cần chữ dựng sẵn,
    không phụ thuộc phông có đặt đúng vị trí dấu ghép hay không (lỗi dấu lệch, dấu chồng).
    """
    t = _INVISIBLE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    t = _CTRL.sub(" ", unicodedata.normalize("NFC", t))
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in t.split("\n")]
    return "\n".join(ln for ln in lines if ln)


# Lỗi model hay mắc trong cụm từ cố định (gặp khi chấm bản dịch 24/12: "đàn gãy tai trâu",
# "một tên trúng hai đích"), chủ yếu dấu hỏi/ngã. Chỉ gồm cụm sai không bao giờ đúng trong
# tiếng Việt, so khớp nguyên cụm.
_VI_SPELLING = {
    "đàn gãy tai trâu": "đàn gảy tai trâu",
    "một tên trúng hai đích": "một mũi tên trúng hai đích",
    "suy nghỉ": "suy nghĩ",
    "ngẫm nghỉ": "ngẫm nghĩ",
    "nghỉ ngợi": "nghĩ ngợi",
    "nghĩ ngơi": "nghỉ ngơi",
    "sẳn sàng": "sẵn sàng",
    "sẳn lòng": "sẵn lòng",
    "rỏ ràng": "rõ ràng",
    "kỷ lưỡng": "kỹ lưỡng",
    "dử dội": "dữ dội",
    "mãi mải": "mãi mãi",
    "mải mãi": "mãi mãi",
    "mải mải": "mãi mãi",
    "bỡ ngở": "bỡ ngỡ",
    "bở ngỡ": "bỡ ngỡ",
    "lỗ mảng": "lỗ mãng",
    "dổ dành": "dỗ dành",
    "vĩnh viển": "vĩnh viễn",
    "giử gìn": "giữ gìn",
    "sữa chữa": "sửa chữa",
    "sửa chửa": "sửa chữa",
}
_VI_SPELLING_RE = re.compile(
    r"(?<!\w)("
    + "|".join(re.escape(k) for k in sorted(_VI_SPELLING, key=len, reverse=True))
    + r")(?!\w)",
    re.IGNORECASE,
)


def fix_vi_spelling(text: str) -> str:
    """Sửa vài lỗi chính tả hỏi/ngã chắc chắn sai, giữ kiểu viết hoa của chữ gốc."""

    def repl(m: re.Match[str]) -> str:
        found = m.group(0)
        right = _VI_SPELLING[found.lower()]
        if found.isupper():
            return right.upper()
        return right[0].upper() + right[1:] if found[0].isupper() else right

    return _VI_SPELLING_RE.sub(repl, text)


def _starts_sentence(source: str) -> bool:
    """Chữ gốc mở đầu như một câu: chữ hoa (Latinh), hoặc chữ Trung/Nhật/Hàn (không có hoa)."""
    for ch in source.strip():
        if ch.isalpha():
            return ch.isupper() or not (ch.islower() or ch.isupper())
        if ch.isdigit():
            return False
    return False


def fix_sentence_case(source: str, text: str) -> str:
    """Viết hoa chữ đầu bản dịch khi chữ gốc mở đầu như một câu mà model viết thường.

    Model nhỏ (Ollama) đôi khi trả "cậu làm vậy..." cho câu gốc tiếng Trung. Không đụng tới chữ
    gốc mở đầu bằng chữ thường hay số ("iPhone", "km/h", "x2").
    """
    if not text or not _starts_sentence(source):
        return text
    for i, ch in enumerate(text):
        if ch.isalpha():
            return text[:i] + ch.upper() + text[i + 1 :] if ch.islower() else text
        # Chỉ bỏ qua ngoặc kép, mở ngoặc tròn, gạch đầu dòng; ngoặc vuông thường là phím/nhãn.
        if not (ch.isspace() or ch in "\"'“‘«(「『-—–…"):
            return text
    return text


# Số chú thích kiểu Wikipedia "[1]", "[12]" và dạng OCR đọc nhầm "[l", "[I]".
# Không đụng tới "[E]", "[Space]"... vì game dùng để chỉ phím bấm.
# Số chú thích kiểu Wikipedia: [1], [12], OCR đọc sai thành [l / [I], ngoặc toàn
# chiều của trang Trung/Nhật ［1］, [注 1]. Chỉ bỏ khi theo sau là khoảng trắng, dấu câu,
# chú thích khác hoặc hết dòng, để không đụng phím trong game như [E], [Space].
_FN_BODY = r"(?:\d{1,3}|[lI|]\d?|\d[lI|]|citation needed|注\s?\d{1,3})"
_FN_AFTER = r"\s.,;:!?)\[［。，、；：！？）」』"
_FOOTNOTE = re.compile(
    # Đủ hai ngoặc: theo sau còn được là chữ Nhật/Trung (trang CJK viết liền, "概要[1]と")
    rf"[\[［]{_FN_BODY}[\]］](?=[{_FN_AFTER}\]\u3040-\u30ff\u4e00-\u9fff]|$)"
    # OCR mất ngoặc đóng ("[l"): chỉ khi theo sau là khoảng trắng, dấu câu hoặc hết dòng
    rf"|[\[［]{_FN_BODY}(?=[{_FN_AFTER}]|$)",
    re.IGNORECASE,
)


_EMPTY_BRACKETS = re.compile(r"\[\s*\]")  # chú thích nhỏ OCR không đọc được số: "[ ]"


def strip_footnotes(text: str) -> str:
    """Bỏ số chú thích trước khi dịch để chúng không bị chép vào bản dịch."""
    out = _EMPTY_BRACKETS.sub("", _FOOTNOTE.sub("", text))
    return re.sub(r"[ \t]{2,}", " ", out).strip() if out != text else text
