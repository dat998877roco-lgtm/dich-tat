"""Đọc JSON bản dịch dùng chung cho mọi model: {"translations": [{"id": int, "text": str}]}.

Model có thể kèm "names": [{"src": tên gốc, "vi": cách đã viết}] (tên riêng mới gặp), để app
nhớ và giữ cách viết thống nhất ở các lượt sau.
"""

from __future__ import annotations

import json

from dichtat.engines.translate.base import TranslationError

MAX_NAMES = 20  # mỗi lượt nhận tối đa chừng này tên


class Translations(dict):
    """dict id -> bản dịch, kèm `names`: [(tên gốc, tên đã dịch)] model đề nghị nhớ.

    Đi cùng kết quả (không để trên bộ dịch) nên hai lượt dịch chạy song song không lẫn nhau.
    """

    def __init__(self, items=(), names: list[tuple[str, str]] | None = None) -> None:  # noqa: ANN001
        super().__init__(items)
        self.names: list[tuple[str, str]] = list(names or [])


def _names(data: dict) -> list[tuple[str, str]]:
    items = data.get("names")
    if not isinstance(items, list):
        return []
    out: list[tuple[str, str]] = []
    for item in items[:MAX_NAMES]:
        if not isinstance(item, dict):
            continue
        src, vi = item.get("src"), item.get("vi")
        if isinstance(src, str) and isinstance(vi, str) and src.strip() and vi.strip():
            out.append((src.strip(), vi.strip()))
    return out


# Bản dịch lẫn phần vỏ câu trả lời: model nhỏ thoát khỏi JSON rồi viết tiếp vào chữ dịch. Laptop
# 25/12, gemma4:e2b với mẩu OCR rác: "_æy_2.E2_'}]}}<tool_call|>```json_output 1```".
_LEAKED = ("```", "<tool_call", "<|", "|>")


def parse_numbered(raw: str, count: int) -> Translations:
    """Đọc câu trả lời gọn {"0": "...", "1": "...", "names": [...]}: số thứ tự -> bản dịch.

    Vẫn đọc được dạng dài {"translations": [...]} phòng khi máy chủ không theo schema."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise TranslationError("Phản hồi JSON không hợp lệ.") from e
    if not isinstance(data, dict):
        raise TranslationError("Phản hồi JSON không phải danh sách bản dịch.")
    if isinstance(data.get("translations"), list):
        return parse_translations(raw, set(range(count)))
    out = Translations(names=_names(data))
    for i in range(count):
        text = data.get(str(i))
        if isinstance(text, str) and text.strip() and not any(mark in text for mark in _LEAKED):
            out[i] = text
    if not out and not any(str(i) in data for i in range(count)):
        raise TranslationError("Phản hồi không có bản dịch nào.")
    return out


def parse_translations(raw: str, expected_ids: set[int]) -> Translations:
    """Đọc JSON trả về, bỏ id lạ và bản dịch rỗng."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise TranslationError("Phản hồi JSON không hợp lệ.") from e
    items = data.get("translations") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise TranslationError("Phản hồi thiếu trường translations.")
    out = Translations(names=_names(data))
    for item in items:
        if not isinstance(item, dict):
            continue
        rid, txt = item.get("id"), item.get("text")
        if isinstance(rid, int) and rid in expected_ids and isinstance(txt, str) and txt.strip():
            if any(mark in txt for mark in _LEAKED):
                continue  # coi như model bỏ sót dòng này
            out[rid] = txt
    return out
