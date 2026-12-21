"""Khóa cache dịch (TR-03).

Khóa = SHA-256 của: văn bản đã chuẩn hóa, ngôn ngữ nguồn, ngôn ngữ đích,
hồ sơ game, phiên bản từ điển, tên model. Sửa từ điển -> tăng glossary_version
-> khóa đổi -> bản dịch cũ tự hết hiệu lực mà không cần xóa cache.
"""

from __future__ import annotations

import hashlib
import json

from dichtat.context.normalize import normalize_text


def make_cache_key(
    text: str,
    *,
    target_lang: str,
    source_lang: str | None,
    profile_name: str,
    glossary_version: int,
    model: str,
) -> str:
    payload = {
        "t": normalize_text(text),
        "src": source_lang or "auto",
        "tgt": target_lang,
        "p": profile_name,
        "g": glossary_version,
        "m": model,
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
