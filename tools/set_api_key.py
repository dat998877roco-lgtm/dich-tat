"""Lưu API key Anthropic cho Dịch Tất vào ~/.dichtat/anthropic_api_key.

Chạy trong cửa sổ PowerShell của chính anh (key gõ vào không hiện trên màn hình):
    python tools/set_api_key.py           # nhập hoặc thay key
    python tools/set_api_key.py --check   # chỉ báo đã có key hay chưa, không in key
    python tools/set_api_key.py --delete  # xoá key đã lưu

Không dán key vào chat, tệp trong repo hay lệnh có lưu lịch sử.
"""

from __future__ import annotations

import argparse
import getpass
import sys

from dichtat.config import (
    ENV_API_KEY,
    KEY_PREFIX,
    api_key_file,
    delete_api_key,
    resolve_api_key,
    save_api_key,
)


def _masked(key: str) -> str:
    return f"{key[:7]}...{key[-4:]}" if len(key) > 16 else "(quá ngắn để hiện)"


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--delete", action="store_true")
    args = ap.parse_args()

    if args.check:
        try:
            key = resolve_api_key()
        except RuntimeError as e:
            print(e)
            return 1
        if key:
            print(f"Đã có key: {_masked(key)}")
            return 0
        print(f"Chưa có key trong {ENV_API_KEY} hoặc {api_key_file()}")
        return 1

    if args.delete:
        print("Đã xoá key." if delete_api_key() else "Không có tệp key để xoá.")
        return 0

    print("Dán key MỘT lần (chuột phải hoặc Ctrl+V). Ô nhập không hiện gì là bình thường.")
    key = getpass.getpass("Dán xong bấm Enter: ").strip()
    if not key:
        print("Không nhập gì, giữ nguyên.")
        return 1
    if not key.startswith(KEY_PREFIX):
        print("Cảnh báo: key Anthropic thường bắt đầu bằng 'sk-ant-'. Vẫn lưu.")
    try:
        path = save_api_key(key)
    except ValueError as e:
        print(f"Không lưu: {e}")
        return 1
    print(f"Đã lưu vào {path} ({_masked(key)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
