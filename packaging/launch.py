"""Điểm vào của bản đóng gói (PyInstaller). Chạy giống `python -m dichtat.app.snip_app`."""

import sys

from dichtat.app.snip_app import main

if __name__ == "__main__":
    sys.exit(main())
