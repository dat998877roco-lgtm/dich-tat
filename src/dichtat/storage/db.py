"""SQLite: cache dịch và lịch sử (TR-03, TR-04).

Một kết nối cho mỗi luồng (sqlite3 không cho dùng chung kết nối giữa luồng
khi check_same_thread=True). Ghi được bọc trong transaction.
"""

from __future__ import annotations

import sqlite3
import threading
import time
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
"""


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
