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
    text: str, translate: Callable[[str], str], names: Container[str] = frozenset()
) -> str:
    """Bản dịch của `text`, tên lá bài giữ nguyên tiếng Anh.

    Tên trong ngoặc kép được thay bằng mã ngắn trước khi dịch. Model làm rơi hay đổi mã thì dịch
    lại nguyên câu: thà dịch cả tên còn hơn hiện mã.
    """
    if text.strip() in names:
        return text
    found: list[str] = []

    def mask(m: re.Match[str]) -> str:
        found.append(m.group(1) or m.group(2))
        return f'"ZX{len(found)}"'

    masked = _QUOTED.sub(mask, text)
    if not found:
        return translate(text)
    out = translate(masked)
    codes = [f"ZX{i}" for i in range(1, len(found) + 1)]
    if any(
        len(re.findall(rf"{code}(?!\d)", out, re.I)) != masked.count(f'"{code}"') for code in codes
    ):
        return translate(text)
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
