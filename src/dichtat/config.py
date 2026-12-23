"""Cấu hình dùng chung: thư mục dữ liệu và API key của từng nhà cung cấp dịch.

Với mỗi nhà cung cấp, key tìm theo thứ tự:
1. Biến môi trường riêng của app (DICHTAT_ANTHROPIC_API_KEY, DICHTAT_GEMINI_API_KEY).
2. Tệp ~/.dichtat/<provider>_api_key (tạo bằng nút "Nhập key" trong app
   hoặc tools/set_api_key.py).
3. Không có: trả None để SDK tự tìm (ANTHROPIC_API_KEY, GEMINI_API_KEY...).

Dùng tên riêng thay vì đặt ANTHROPIC_API_KEY toàn máy, vì biến đó còn được
các công cụ khác (ví dụ Claude Code) đọc và tính phí vào key.
Không bao giờ ghi key ra log hay thông báo lỗi.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Provider:
    env: str
    file_name: str
    prefix: str  # tiền tố thường gặp của key, chỉ để cảnh báo và phát hiện dán lặp


PROVIDERS = {
    "anthropic": Provider("DICHTAT_ANTHROPIC_API_KEY", "anthropic_api_key", "sk-ant-"),
    "gemini": Provider("DICHTAT_GEMINI_API_KEY", "gemini_api_key", "AIza"),
}

# Giữ tên cũ cho mã đang dùng (mặc định là Anthropic)
ENV_API_KEY = PROVIDERS["anthropic"].env
KEY_FILE_NAME = PROVIDERS["anthropic"].file_name
KEY_PREFIX = PROVIDERS["anthropic"].prefix
MAX_KEY_LEN = 400  # key hiện khoảng 40-110 ký tự


def _provider(name: str) -> Provider:
    try:
        return PROVIDERS[name]
    except KeyError:
        raise ValueError(f"Nhà cung cấp không hỗ trợ: {name!r}") from None


def data_dir() -> Path:
    """Thư mục dữ liệu: cài đặt, key, bộ nhớ dịch, lịch sử, hồ sơ game, nhật ký, model Whisper.

    Mặc định ~/.dichtat. Đặt biến môi trường DICHTAT_HOME để giữ tất cả ở chỗ khác, ví dụ
    ổ dữ liệu riêng (setx DICHTAT_HOME M:\\DichTat-data).
    """
    home = os.environ.get("DICHTAT_HOME", "").strip()
    return Path(home).expanduser() if home else Path.home() / ".dichtat"


def api_key_file(provider: str = "anthropic") -> Path:
    return data_dir() / _provider(provider).file_name


def _is_repeated(key: str) -> bool:
    """True nếu key là một chuỗi con lặp lại nhiều lần (dán nhiều lần cùng một key)."""
    return len(key) > 1 and (key + key).find(key, 1) < len(key)


def key_problem(key: str, provider: str = "anthropic") -> str | None:
    """Lý do key chắc chắn sai (rỗng, có khoảng trắng, dán lặp, quá dài). None nếu ổn."""
    p = _provider(provider)
    if not key:
        return "API key rỗng"
    if any(c.isspace() for c in key):
        return "API key không được chứa khoảng trắng hoặc xuống dòng"
    count = key.count(p.prefix)
    if count > 1:
        return f"Có {count} key dán liền nhau. Chỉ dán một lần"
    if _is_repeated(key):
        return "Key bị dán lặp nhiều lần. Chỉ dán một lần"
    if len(key) > MAX_KEY_LEN:
        return f"API key dài bất thường ({len(key)} ký tự), có thể dán nhiều lần"
    return None


def resolve_api_key(provider: str = "anthropic") -> str | None:
    p = _provider(provider)
    value = os.environ.get(p.env, "").strip()
    if value:
        return value
    path = api_key_file(provider)
    try:
        value = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise RuntimeError(f"Không đọc được tệp API key {path}: {e.strerror}") from None
    if not value:
        return None
    problem = key_problem(value, provider)
    if problem:
        raise RuntimeError(f"Tệp API key {path} không hợp lệ: {problem}. Hãy nhập lại key")
    return value


def save_api_key(key: str, provider: str = "anthropic") -> Path:
    key = key.strip()
    problem = key_problem(key, provider)
    if problem:
        raise ValueError(problem)
    path = api_key_file(provider)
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


def delete_api_key(provider: str = "anthropic") -> bool:
    try:
        api_key_file(provider).unlink()
    except FileNotFoundError:
        return False
    return True


def masked(key: str) -> str:
    """Hiện vài ký tự đầu và cuối để người dùng nhận ra key, không lộ cả key."""
    return f"{key[:4]}...{key[-4:]}" if len(key) >= 16 else "(key ngắn)"
