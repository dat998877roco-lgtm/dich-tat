"""Tạo packaging/dichtat.ico từ biểu tượng vẽ bằng code (app/tray.py) để dùng cho file .exe.

Chạy lại khi đổi biểu tượng: python tools/make_icon.py
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image  # noqa: E402
from PySide6.QtCore import QBuffer, QIODevice  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from dichtat.app.tray import app_icon  # noqa: E402

SIZES = (16, 24, 32, 48, 64, 128, 256)


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv[:1])  # noqa: F841 - QPixmap cần app
    icon = app_icon(SIZES)
    images = []
    for size in SIZES:
        buf = QBuffer()
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        icon.pixmap(size, size).save(buf, "PNG")
        images.append(Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA"))
    out = Path(__file__).resolve().parent.parent / "packaging" / "dichtat.ico"
    images[-1].save(out, format="ICO", sizes=[(s, s) for s in SIZES], append_images=images[:-1])
    print(f"Đã ghi {out} ({out.stat().st_size} byte)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
