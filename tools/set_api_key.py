"""Lưu API key cho Dịch Tất vào ~/.dichtat/<provider>_api_key.

Cách dễ hơn: bấm "Nhập key Gemini" trong cửa sổ app. Script này để dùng từ dòng lệnh.
Chạy trong cửa sổ PowerShell của chính anh (key gõ vào không hiện trên màn hình):
    python tools/set_api_key.py --provider gemini           # nhập hoặc thay key Gemini
    python tools/set_api_key.py --provider gemini --check   # chỉ báo có key chưa, không in key
    python tools/set_api_key.py --provider anthropic --delete

Không dán key vào chat, tệp trong repo hay lệnh có lưu lịch sử.
"""

from __future__ import annotations

import argparse
import getpass
import sys

from dichtat.config import (
    PROVIDERS,
    api_key_file,
    delete_api_key,
    masked,
    resolve_api_key,
    save_api_key,
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=sorted(PROVIDERS), default="anthropic")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--delete", action="store_true")
    args = ap.parse_args()
    p = PROVIDERS[args.provider]

    if args.check:
        try:
            key = resolve_api_key(args.provider)
        except RuntimeError as e:
            print(e)
            return 1
        if key:
            print(f"Đã có key {args.provider}: {masked(key)}")
            return 0
        print(f"Chưa có key trong {p.env} hoặc {api_key_file(args.provider)}")
        return 1

    if args.delete:
        ok = delete_api_key(args.provider)
        print("Đã xoá key." if ok else "Không có tệp key để xoá.")
        return 0

    print("Dán key MỘT lần (chuột phải hoặc Ctrl+V). Ô nhập không hiện gì là bình thường.")
    key = getpass.getpass("Dán xong bấm Enter: ").strip()
    if not key:
        print("Không nhập gì, giữ nguyên.")
        return 1
    if not key.startswith(p.prefix):
        print(f"Cảnh báo: key {args.provider} thường bắt đầu bằng '{p.prefix}'. Vẫn lưu.")
    try:
        path = save_api_key(key, args.provider)
    except ValueError as e:
        print(f"Không lưu: {e}")
        return 1
    print(f"Đã lưu vào {path} ({masked(key)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
