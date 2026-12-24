"""SQLite: cache dịch và lịch sử (TR-03, TR-04).

Một kết nối cho mỗi luồng (sqlite3 không cho dùng chung kết nối giữa luồng
khi check_same_thread=True). Ghi được bọc trong transaction.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS translation_cache (
    cache_key   TEXT PRIMARY KEY,
    source_text TEXT NOT NULL,
    translated  TEXT NOT NULL,
    model       TEXT NOT NULL,
    created_at  REAL NOT NULL,
    hits        INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS user_corrections (
    profile_name TEXT NOT NULL,
    source_norm  TEXT NOT NULL,
    corrected    TEXT NOT NULL,
    updated_at   REAL NOT NULL,
    PRIMARY KEY (profile_name, source_norm)
);
CREATE TABLE IF NOT EXISTS history (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_name TEXT NOT NULL,
    source_text  TEXT NOT NULL,
    translated   TEXT NOT NULL,
    created_at   REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_created ON history(created_at DESC);
CREATE TABLE IF NOT EXISTS learned_names (
    profile_name TEXT NOT NULL,
    source       TEXT NOT NULL,
    target       TEXT NOT NULL,
    hits         INTEGER NOT NULL DEFAULT 0,
    created_at   REAL NOT NULL,
    PRIMARY KEY (profile_name, source)
);
"""


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    entry_id: int
    profile_name: str
    source_text: str
    translated: str
    created_at: float


class Database:
    def __init__(self, path: str | Path) -> None:
        self._path = str(path)
        if self._path != ":memory:":
            Path(self._path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        # ":memory:" tạo DB riêng cho mỗi kết nối, nên với :memory: dùng một kết nối chung.
        self._shared: sqlite3.Connection | None = None
        self._shared_lock = threading.Lock()
        if self._path == ":memory:":
            self._shared = sqlite3.connect(":memory:", check_same_thread=False)
        with self._tx() as conn:
            conn.executescript(_SCHEMA)
            conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )

    def _conn(self) -> sqlite3.Connection:
        if self._shared is not None:
            return self._shared
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self._path, timeout=5.0)
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = conn
        return conn

    class _Tx:
        def __init__(self, db: Database) -> None:
            self._db = db

        def __enter__(self) -> sqlite3.Connection:
            if self._db._shared is not None:
                self._db._shared_lock.acquire()
            self._conn = self._db._conn()
            return self._conn

        def __exit__(self, exc_type, exc, tb) -> None:
            try:
                if exc_type is None:
                    self._conn.commit()
                else:
                    self._conn.rollback()
            finally:
                if self._db._shared is not None:
                    self._db._shared_lock.release()

    def _tx(self) -> Database._Tx:
        return Database._Tx(self)

    # ----- cache -----
    def cache_get(self, cache_key: str) -> str | None:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT translated FROM translation_cache WHERE cache_key = ?", (cache_key,)
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE translation_cache SET hits = hits + 1 WHERE cache_key = ?", (cache_key,)
            )
            return str(row[0])

    def cache_put(self, cache_key: str, source_text: str, translated: str, model: str) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO translation_cache"
                "(cache_key, source_text, translated, model, created_at, hits)"
                " VALUES (?, ?, ?, ?, ?, 0)",
                (cache_key, source_text, translated, model, time.time()),
            )

    # ----- bản sửa của người dùng: luôn ưu tiên hơn cache và model -----
    def correction_get(self, profile_name: str, source_norm: str) -> str | None:
        with self._tx() as conn:
            row = conn.execute(
                "SELECT corrected FROM user_corrections WHERE profile_name = ? AND source_norm = ?",
                (profile_name, source_norm),
            ).fetchone()
            return None if row is None else str(row[0])

    def correction_put(self, profile_name: str, source_norm: str, corrected: str) -> None:
        if not corrected.strip():
            raise ValueError("Bản sửa không được rỗng")
        with self._tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO user_corrections"
                "(profile_name, source_norm, corrected, updated_at) VALUES (?, ?, ?, ?)",
                (profile_name, source_norm, corrected, time.time()),
            )

    # ----- lịch sử -----
    # ----- tên riêng tự nhớ -----
    def names_load(self, profile_name: str) -> dict[str, str]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT source, target FROM learned_names WHERE profile_name = ?",
                (profile_name,),
            ).fetchall()
        return {src: dst for src, dst in rows}

    def names_add(self, profile_name: str, source: str, target: str, cap: int = 500) -> bool:
        """Nhớ tên mới (tên đã nhớ thì giữ cách viết cũ). Quá `cap` tên thì bỏ tên ít dùng nhất.
        Trả về True nếu là tên mới."""
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO learned_names"
                "(profile_name, source, target, hits, created_at) VALUES (?, ?, ?, 0, ?)",
                (profile_name, source, target, time.time()),
            )
            added = cur.rowcount > 0
            if added:
                conn.execute(
                    "DELETE FROM learned_names WHERE profile_name = ? AND source IN ("
                    " SELECT source FROM learned_names WHERE profile_name = ?"
                    " ORDER BY hits DESC, created_at DESC LIMIT -1 OFFSET ?)",
                    (profile_name, profile_name, cap),
                )
        return added

    def names_used(self, profile_name: str, sources: list[str]) -> None:
        if not sources:
            return
        with self._tx() as conn:
            conn.executemany(
                "UPDATE learned_names SET hits = hits + 1 WHERE profile_name = ? AND source = ?",
                [(profile_name, s) for s in sources],
            )

    def names_clear(self, profile_name: str | None = None) -> int:
        with self._tx() as conn:
            if profile_name is None:
                cur = conn.execute("DELETE FROM learned_names")
            else:
                cur = conn.execute(
                    "DELETE FROM learned_names WHERE profile_name = ?", (profile_name,)
                )
            return cur.rowcount

    def history_add(self, profile_name: str, source_text: str, translated: str) -> None:
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO history(profile_name, source_text, translated, created_at)"
                " VALUES (?, ?, ?, ?)",
                (profile_name, source_text, translated, time.time()),
            )

    def history_recent(self, limit: int = 50) -> list[tuple[str, str, str]]:
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT profile_name, source_text, translated FROM history"
                " ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [(str(a), str(b), str(c)) for a, b, c in rows]

    def history_search(self, query: str = "", limit: int = 200) -> list[HistoryEntry]:
        """Lịch sử mới nhất trước; query tìm trong chữ gốc và bản dịch, không phân biệt hoa thường.

        Lọc bằng Python (casefold) vì LIKE của SQLite chỉ bỏ qua hoa thường với chữ ASCII,
        không đúng với tiếng Việt ("CẦU" phải khớp "cầu"). Lịch sử đã được dọn còn tối đa
        vài chục nghìn dòng nên vẫn nhanh.
        """
        q = query.strip().casefold()
        limit = max(1, limit)
        out: list[HistoryEntry] = []
        with self._tx() as conn:
            cur = conn.execute(
                "SELECT id, profile_name, source_text, translated, created_at FROM history"
                " ORDER BY id DESC"
            )
            for a, b, c, d, e in cur:
                if q and q not in str(c).casefold() and q not in str(d).casefold():
                    continue
                out.append(HistoryEntry(int(a), str(b), str(c), str(d), float(e)))
                if len(out) >= limit:
                    break
        return out

    def history_update(self, entry_id: int, translated: str) -> None:
        with self._tx() as conn:
            conn.execute("UPDATE history SET translated = ? WHERE id = ?", (translated, entry_id))

    def history_prune(self, keep: int) -> int:
        """Xoá lịch sử cũ, giữ `keep` dòng mới nhất. Trả về số dòng đã xoá."""
        if keep < 0:
            raise ValueError("keep phải >= 0")
        with self._tx() as conn:
            cur = conn.execute(
                "DELETE FROM history WHERE id NOT IN"
                " (SELECT id FROM history ORDER BY id DESC LIMIT ?)",
                (keep,),
            )
            return max(0, cur.rowcount)

    def history_clear(self) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM history")
