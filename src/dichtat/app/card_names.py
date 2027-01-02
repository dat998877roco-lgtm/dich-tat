"""Giữ nguyên tên lá bài khi dịch chữ Master Duel qua cổng XUnity.

Chữ lá bài tiếng Anh luôn đặt tên lá hay tên nhóm bài trong ngoặc kép ("Dark Magician"), nên
phần đó không cần danh sách. Cả dòng là tên lá thì phải có danh sách: đọc từ tệp cards.cdb
(SQLite) người dùng tải về máy; tên bài thuộc Konami nên không kèm trong mã nguồn.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Callable, Container, Iterable
from pathlib import Path

_QUOTED = re.compile('"([^"\n]{2,80})"|“([^”\n]{2,80})”')


_WAYS = {
    "synchro": "Synchro",
    "xyz": "Xyz",
    "fusion": "Fusion",
    "ritual": "Ritual",
    "pendulum": "Pendulum",
    "link": "Link",
    "special": "đặc biệt",
    "normal": "thường",
    "tribute": "hiến tế",
}
# Tên riêng và cụm của Master Duel mà model nhanh tách ra dịch từng chữ ("BẬC THẦY DUEL", "đánh giá
# Duel", "2 URs đảm bảo"). Chỉ dùng cho chữ màn hình, hiệu ứng lá bài đi đường card_phrases.
_KEPT: tuple[tuple[str, Callable[[re.Match[str]], str]], ...] = (
    (r"Yu-Gi-Oh!(?: (?i:MASTER DUEL)| Trading Card Game| Duel Links)?", lambda m: m[0]),
    (r"(?:MASTER DUEL|Master Duel)|Duel Links|Trading Card Game", lambda m: m[0]),
    (
        r"\((\d+(?:\+\d+)?) (UR|SR)s?( or higher)? (?i:guaranteed)\)",
        lambda m: f"(Chắc chắn có {m[1]} {m[2]}{' trở lên' if m[3] else ''})",
    ),
    (
        r"Mate & (\d+) (UR|SR)s? Guaranteed Bundles?",
        lambda m: f"Bundle Mate & chắc chắn có {m[1]} {m[2]}",
    ),
    (r"(\d+(?:\+\d+)?) (UR|SR)s? Guaranteed", lambda m: f"chắc chắn có {m[1]} {m[2]}"),
    (r"Mate Bundles?", lambda m: "Bundle Mate"),
    (r"Mates?", lambda m: "Mate"),
    (r"Duel Field Bundles?", lambda m: "Bundle sân Duel"),
    (r"Duel Fields?", lambda m: "sân Duel"),
    (r"Happy New Year!", lambda m: "Chúc mừng năm mới!"),
    (r"Rankings and Ratings", lambda m: "hạng và điểm"),
    (
        r"[Tt]he higher your [Rr]ank, the more [Rr]ewards you can earn",
        lambda m: "hạng càng cao, phần thưởng càng nhiều",
    ),
    (
        rf"({'|'.join(w.capitalize() for w in _WAYS)}) Summon (?:[Aa]nimations?)",
        lambda m: f"hiệu ứng động Triệu hồi {_WAYS[m[1].lower()]}",
    ),
    (
        rf"({'|'.join(w.capitalize() for w in _WAYS)}) Summon(?:ing|s)?",
        lambda m: f"Triệu hồi {_WAYS[m[1].lower()]}",
    ),
    (r"Rating Duels?", lambda m: "Duel tính điểm"),
    (r"Ranked Duels?", lambda m: "Duel xếp hạng"),
    (r"MD Proficiency Test", lambda m: "bài kiểm tra trình độ MD"),
    (r"Manga-Style Card Collection Bundles?", lambda m: "Bundle bộ sưu tập lá bài kiểu manga"),
    (r"[Cc]ard Collection Bundles?", lambda m: "Bundle bộ sưu tập lá bài"),
    (r"[Bb]undles?", lambda m: "Bundle"),
    (r"Grade", lambda m: "Grade"),
    (r"([Nn]ew )?[Ss]upport [Cc]ards?", lambda m: f"lá bài hỗ trợ{' mới' if m[1] else ''}"),
    (r"(\d+) day\(s\) left", lambda m: f"còn {m[1]} ngày"),
    (r"keep Dueling", lambda m: "tiếp tục Duel"),
)
_KEPT_RE = re.compile(r"(?<![\w-])(?:" + "|".join(f"(?:{p})" for p, _ in _KEPT) + r")(?![\w-])")
_KEPT_EACH = tuple((re.compile(p), vi) for p, vi in _KEPT)


def _kept(text: str) -> str:
    return next(vi(m) for p, vi in _KEPT_EACH if (m := p.fullmatch(text)))


def load_names(cdb: Path) -> frozenset[str]:
    """Tên lá bài trong tệp cards.cdb. Chưa có hay hỏng tệp thì trả tập rỗng."""
    try:
        db = sqlite3.connect(f"{cdb.resolve().as_uri()}?mode=ro", uri=True)
        try:
            rows = db.execute("select name from texts").fetchall()
        finally:
            db.close()
    except (sqlite3.Error, OSError):
        return frozenset()
    return frozenset(name.strip() for (name,) in rows if isinstance(name, str) and name.strip())


def translate_keeping_names(
    text: str,
    translate: Callable[[str], str],
    names: Container[str] = frozenset(),
    screen: bool = False,
) -> str:
    """Bản dịch của `text`, tên lá bài giữ nguyên tiếng Anh.

    Tên trong ngoặc kép được thay bằng mã ngắn trước khi dịch. Model làm rơi hay đổi mã thì dịch
    lại nguyên câu: thà dịch cả tên còn hơn hiện mã. `screen`: chữ màn hình Master Duel, giữ cả
    các cụm của game (_KEPT).
    """
    if text.strip() in names:
        return text
    found: list[str] = []

    def mask(m: re.Match[str]) -> str:
        found.append(m.group(1) or m.group(2))
        return f'"ZX{len(found)}"'

    terms: set[int] = set()

    def keep(m: re.Match[str]) -> str:
        found.append(_kept(m[0]))
        terms.add(len(found))
        return f'"ZX{len(found)}"'

    masked = _QUOTED.sub(mask, text)
    if screen:
        masked = _KEPT_RE.sub(keep, masked)
    if not found:
        return translate(text)
    out = translate(masked)
    codes = [f"ZX{i}" for i in range(1, len(found) + 1)]
    if any(
        len(re.findall(rf"{code}(?!\d)", out, re.I)) != masked.count(f'"{code}"') for code in codes
    ):
        return translate(text)
    if terms:  # cụm thay bằng mã thì bỏ luôn dấu ngoặc kép của mã

        def term(m: re.Match[str]) -> str:
            if int(m[1]) not in terms:
                return m[0]
            vi = found[int(m[1]) - 1]
            return (
                vi[:1].upper() + vi[1:] if re.search(r"(?:^|[.!?\]])\s*$", out[: m.start()]) else vi
            )

        out = re.sub(r'["“”]?ZX(\d+)(?!\d)["“”]?', term, out, flags=re.I)
    return re.sub(
        r"ZX(\d+)(?!\d)",
        lambda m: found[int(m[1]) - 1] if 0 < int(m[1]) <= len(found) else m[0],
        out,
        flags=re.I,
    )


def escape_line(text: str) -> str:
    return text.replace("\\", "\\\\").replace("=", "\\=").replace("\n", "\\n").replace("\r", "\\r")


def xunity_preload(names: Iterable[str], words: dict[str, str] | None = None) -> str:
    """Nội dung tệp dịch sẵn cho XUnity (BepInEx/Translation/vi/Text/*.txt): chữ có trong tệp
    hiện ngay, không gửi qua cổng. Tên lá bài dịch thành chính nó; `words` là chữ giao diện.

    XUnity hiểu "//" là chú thích, "#" đầu dòng là chỉ thị, "r:"/"sr:" là luật regex: bỏ qua.
    """
    table = {name: name for name in names}
    table.update(words or {})
    lines = [
        f"{escape_line(k)}={escape_line(v)}"
        for k, v in sorted(table.items())
        if k and v and "//" not in k + v and not k.startswith(("#", "r:", "sr:"))
    ]
    return "".join(line + "\n" for line in lines)
