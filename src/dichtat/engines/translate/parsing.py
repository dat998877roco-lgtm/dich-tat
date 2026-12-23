"""Đọc JSON bản dịch dùng chung cho mọi model: {"translations": [{"id": int, "text": str}]}."""

from __future__ import annotations

import json

from dichtat.engines.translate.base import TranslationError


def parse_translations(raw: str, expected_ids: set[int]) -> dict[int, str]:
    """Đọc JSON trả về, bỏ id lạ và bản dịch rỗng."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise TranslationError("Phản hồi JSON không hợp lệ.") from e
    items = data.get("translations") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise TranslationError("Phản hồi thiếu trường translations.")
    out: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        rid, txt = item.get("id"), item.get("text")
        if isinstance(rid, int) and rid in expected_ids and isinstance(txt, str) and txt.strip():
            out[rid] = txt
    return out
