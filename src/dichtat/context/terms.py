"""Thuật ngữ kiếm hiệp, tiên hiệp có cách gọi tiếng Việt cố định (âm Hán Việt đã quen dùng).

Model nhỏ chạy trên máy (Ollama gemma4:e2b) hay dịch sai các từ này: "Senior Brother" thành
"Huynh trưởng", để nguyên "Tang Clan" (chấm trên laptop 24/12). Gemini dịch đúng sẵn. Khi chữ
gốc có thuật ngữ trong bảng, app gửi kèm cách gọi quen dùng để model dùng đúng.

Chỉ ghi từ không đổi nghĩa theo ngữ cảnh: không có "Master", "Elder", "弟子" đứng riêng (quá
chung), không có từ Hàn (사형 vừa là "sư huynh" vừa là "tử hình"). Từ điển của hồ sơ game luôn
được ưu tiên: thuật ngữ trùng khóa với từ điển thì không gửi.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Chữ Hán: so khớp nguyên cụm (giản thể và phồn thể ghi riêng nếu khác chữ).
TERMS_ZH: dict[str, str] = {
    "师兄": "sư huynh",
    "師兄": "sư huynh",
    "师弟": "sư đệ",
    "師弟": "sư đệ",
    "师姐": "sư tỷ",
    "師姐": "sư tỷ",
    "师妹": "sư muội",
    "師妹": "sư muội",
    "师父": "sư phụ",
    "師父": "sư phụ",
    "师尊": "sư tôn",
    "師尊": "sư tôn",
    "师叔": "sư thúc",
    "師叔": "sư thúc",
    "掌门": "chưởng môn",
    "掌門": "chưởng môn",
    "长老": "trưởng lão",
    "長老": "trưởng lão",
    "宗主": "tông chủ",
    "宗门": "tông môn",
    "宗門": "tông môn",
    "前辈": "tiền bối",
    "前輩": "tiền bối",
    "道友": "đạo hữu",
    "江湖": "giang hồ",
    "武林": "võ lâm",
    "内力": "nội lực",
    "內力": "nội lực",
    "轻功": "khinh công",
    "輕功": "khinh công",
    "丹田": "đan điền",
    "真气": "chân khí",
    "真氣": "chân khí",
    "炼气": "Luyện Khí",
    "煉氣": "Luyện Khí",
    "练气": "Luyện Khí",
    "練氣": "Luyện Khí",
    "筑基": "Trúc Cơ",
    "築基": "Trúc Cơ",
    "金丹": "Kim Đan",
    "元婴": "Nguyên Anh",
    "元嬰": "Nguyên Anh",
    "灵石": "linh thạch",
    "靈石": "linh thạch",
    "少林": "Thiếu Lâm",
    "武当": "Võ Đang",
    "武當": "Võ Đang",
    "峨眉": "Nga Mi",
    "华山": "Hoa Sơn",
    "華山": "Hoa Sơn",
    "丐帮": "Cái Bang",
    "丐幫": "Cái Bang",
    "唐门": "Đường Môn",
    "唐門": "Đường Môn",
    "魔教": "Ma giáo",
}

# Tiếng Anh (bản dịch tiếng Anh của truyện, game Trung/Hàn): không phân biệt hoa thường, nguyên
# từ, nhận cả số nhiều thêm "s".
TERMS_EN: dict[str, str] = {
    "Senior Brother": "sư huynh",
    "Junior Brother": "sư đệ",
    "Senior Sister": "sư tỷ",
    "Junior Sister": "sư muội",
    "Martial Uncle": "sư thúc",
    "Sect Master": "chưởng môn",
    "Sect Leader": "chưởng môn",
    "Grand Elder": "đại trưởng lão",
    "Inner Disciple": "đệ tử nội môn",
    "Outer Disciple": "đệ tử ngoại môn",
    "Dantian": "đan điền",
    "Jianghu": "giang hồ",
    "Murim": "võ lâm",
    "Qi Refining": "Luyện Khí",
    "Foundation Establishment": "Trúc Cơ",
    "Core Formation": "Kết Đan",
    "Golden Core": "Kim Đan",
    "Nascent Soul": "Nguyên Anh",
    "Spirit Stone": "linh thạch",
    "Shaolin": "Thiếu Lâm",
    "Wudang": "Võ Đang",
    "Emei": "Nga Mi",
    "Huashan": "Hoa Sơn",
    "Mount Hua Sect": "Hoa Sơn phái",
    "Beggar Sect": "Cái Bang",
    "Beggars' Sect": "Cái Bang",
    "Beggars Sect": "Cái Bang",
    "Tang Clan": "Đường Môn",
    "Tang Sect": "Đường Môn",
    "Demonic Cult": "Ma giáo",
}


def _en_pattern(term: str) -> re.Pattern[str]:
    words = [re.escape(w) for w in term.split()]
    return re.compile(r"(?<![A-Za-z])" + r"\s+".join(words) + r"s?(?![A-Za-z])", re.IGNORECASE)


_EN_PATTERNS = [(src, _en_pattern(src), vi) for src, vi in TERMS_EN.items()]


def find_terms(texts: Iterable[str], skip: Iterable[str] = (), limit: int = 8) -> list[str]:
    """Thuật ngữ trong bảng xuất hiện trong texts, dạng "gốc => tiếng Việt".

    skip: khóa từ điển của hồ sơ (so không phân biệt hoa thường); thuật ngữ trùng thì bỏ, vì
    từ điển của hồ sơ là bắt buộc dùng và có thể dịch khác.
    """
    joined = "\n".join(texts)
    if not joined.strip():
        return []
    skipped = {s.strip().casefold() for s in skip}
    found: list[str] = []
    seen: set[str] = set()

    def add(src: str, vi: str) -> None:
        line = f"{src} => {vi}"
        if src.casefold() not in skipped and line not in seen:
            seen.add(line)
            found.append(line)

    for src, vi in TERMS_ZH.items():
        if src in joined:
            add(src, vi)
    if re.search(r"[A-Za-z]", joined):
        for src, pattern, vi in _EN_PATTERNS:
            if pattern.search(joined):
                add(src, vi)
    return found[:limit]
