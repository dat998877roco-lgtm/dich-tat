"""Điểm vào của bản đóng gói (PyInstaller). Chạy giống `python -m dichtat.app.snip_app`."""

import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # xem dichtat/app/__init__.py

from dichtat.app.snip_app import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
