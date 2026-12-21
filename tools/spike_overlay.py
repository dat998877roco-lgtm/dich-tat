"""SP-04: kiểm tra overlay trên Windows.

Tự động kiểm tra: overlay KHÔNG xuất hiện trong ảnh chụp mss (WDA_EXCLUDEFROMCAPTURE).
Kiểm tra bằng tay trong 15 giây: click chuột vào cửa sổ bên dưới overlay vẫn ăn,
chữ nằm đúng vị trí trên mọi màn hình.

Cách chạy:
    python tools/spike_overlay.py
"""

from __future__ import annotations

import sys

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from dichtat.platform.win32 import enable_per_monitor_dpi
from dichtat.render.overlay import DisplayMode, OverlayItem, OverlayWindow

MAGENTA = (255, 0, 255)


def main() -> int:
    print("DPI per-monitor:", enable_per_monitor_dpi())
    app = QApplication(sys.argv)
    screen = app.primaryScreen()
    geo = screen.geometry()
    print(f"Màn hình chính: logic {geo.width()}x{geo.height()} tại ({geo.x()},{geo.y()}), "
          f"dpr={screen.devicePixelRatio()}")

    ov = OverlayWindow(mode=DisplayMode.REPLACE, opacity=1.0)
    ov.setGeometry(geo.x() + 100, geo.y() + 100, 500, 200)
    ov.set_items([
        OverlayItem(0, 0, 500, 60, "OVERLAY TEST - không được thấy trong ảnh chụp", bg=MAGENTA),
        OverlayItem(0, 80, 500, 40, "Click xuyên qua dòng này phải trúng cửa sổ bên dưới"),
    ])
    ov.show()

    def check() -> None:
        import mss

        dpr = screen.devicePixelRatio()
        # Giả định gốc màn hình giữ nguyên toạ độ vật lý (xem render/coords.py).
        left, top = geo.x() + int(100 * dpr), geo.y() + int(100 * dpr)
        with mss.MSS() as sct:
            shot = np.asarray(sct.grab({"left": left, "top": top,
                                        "width": int(500 * dpr), "height": int(60 * dpr)}))
        bgr = shot[:, :, :3].astype(int)
        b, g, r = bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2]
        magenta = (np.abs(b - 255) < 10) & (g < 10) & (np.abs(r - 255) < 10)
        ratio = magenta.mean()
        print(f"exclude_from_capture() trả về: {ov.capture_excluded}")
        print(f"Tỷ lệ pixel màu overlay trong ảnh chụp: {ratio:.1%}")
        print("KẾT QUẢ:", "ĐẠT (overlay không bị chụp)" if ratio < 0.05 else "KHÔNG ĐẠT")
        print("Giữ overlay 15 giây để thử click xuyên qua...")
        QTimer.singleShot(15000, app.quit)

    QTimer.singleShot(1000, check)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
