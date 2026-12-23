"""Cấu hình dùng chung: thư mục dữ liệu và API key.

API key của app tìm theo thứ tự:
1. Biến môi trường DICHTAT_ANTHROPIC_API_KEY.
2. Tệp ~/.dichtat/anthropic_api_key (tạo bằng tools/set_api_key.py).
3. Không có: trả None để SDK anthropic tự tìm (ANTHROPIC_API_KEY, hồ sơ `ant auth login`).

Dùng tên riêng thay vì đặt ANTHROPIC_API_KEY toàn máy, vì biến đó còn được
các công cụ khác (ví dụ Claude Code) đọc và tính phí vào key.
Không bao giờ ghi key ra log hay thông báo lỗi.
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_API_KEY = "DICHTAT_ANTHROPIC_API_KEY"
KEY_FILE_NAME = "anthropic_api_key"
KEY_PREFIX = "sk-ant-"
MAX_KEY_LEN = 400  # key Anthropic hiện khoảng 100 ký tự


def data_dir() -> Path:
    return Path.home() / ".dichtat"


def api_key_file() -> Path:
    return data_dir() / KEY_FILE_NAME


def resolve_api_key() -> str | None:
    value = os.environ.get(ENV_API_KEY, "").strip()
    if value:
        return value
    path = api_key_file()
    try:
        value = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise RuntimeError(f"Không đọc được tệp API key {path}: {e.strerror}") from None
    if value.count(KEY_PREFIX) > 1 or len(value) > MAX_KEY_LEN:
        raise RuntimeError(
            f"Tệp API key {path} chứa nhiều key dán liền nhau. "
            "Chạy lại tools/set_api_key.py và chỉ dán một lần"
        )
    return value or None


def save_api_key(key: str) -> Path:
    key = key.strip()
    if not key:
        raise ValueError("API key rỗng")
    if any(c.isspace() for c in key):
        raise ValueError("API key không được chứa khoảng trắng")
    if key.count(KEY_PREFIX) > 1:
        raise ValueError(f"Có {key.count(KEY_PREFIX)} key dán liền nhau. Chỉ dán một lần rồi Enter")
    if len(key) > MAX_KEY_LEN:
        raise ValueError(f"API key dài bất thường ({len(key)} ký tự), có thể dán nhiều lần")
    path = api_key_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(key, encoding="utf-8")
    try:
        # Linux/macOS: chỉ chủ sở hữu đọc được. Windows bỏ qua quyền này,
        # nhưng thư mục hồ sơ người dùng mặc định đã chỉ chủ sở hữu truy cập.
        os.chmod(tmp, 0o600)
    except OSError:
        pass
    os.replace(tmp, path)
    return path


def delete_api_key() -> bool:
    try:
        api_key_file().unlink()
    except FileNotFoundError:
        return False
    return True
