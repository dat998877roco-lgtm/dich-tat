"""Chụp cửa sổ bằng Windows Graphics Capture (thư viện windows-capture 2.0.1).

Đã chạy SP-02 trên Windows 11 (21/12/2026): grab p50 16,5 ms,
cửa sổ ở màn hình phụ x=-1920 chụp đúng.

Thư viện gọi callback ở luồng riêng mỗi khi có khung mới. Buffer trong callback
trỏ vào bộ nhớ map tạm, nên phải copy trước khi trả về.
"""

from __future__ import annotations

import threading

import numpy as np

from dichtat.core.models import Rect
from dichtat.platform.win32 import window_rect


class WgcWindowCapture:
    name = "wgc"

    def __init__(self, hwnd: int, min_interval_ms: int = 100) -> None:
        from windows_capture import WindowsCapture  # import muộn: chỉ có trên Windows

        self._hwnd = hwnd
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._closed = threading.Event()
        self._new_frame = threading.Event()
        cap = WindowsCapture(
            cursor_capture=False,
            draw_border=False,
            minimum_update_interval=min_interval_ms,
            window_hwnd=hwnd,
        )

        @cap.event
        def on_frame_arrived(frame, capture_control):  # noqa: ANN001, ARG001
            data = np.array(frame.frame_buffer, copy=True)
            with self._lock:
                self._frame = data
            self._new_frame.set()

        @cap.event
        def on_closed():
            self._closed.set()
            self._new_frame.set()

        self._control = cap.start_free_threaded()

    def grab(self, timeout_s: float = 1.0) -> tuple[np.ndarray, Rect]:
        """Khung mới nhất + vị trí cửa sổ. Chờ tối đa timeout_s cho khung đầu tiên."""
        if self._frame is None:
            self._new_frame.wait(timeout_s)
        if self._closed.is_set():
            raise RuntimeError("Cửa sổ đã đóng hoặc capture đã dừng")
        with self._lock:
            frame = self._frame
        if frame is None:
            raise TimeoutError("Chưa nhận được khung hình nào")
        rect = window_rect(self._hwnd)
        h, w = frame.shape[:2]
        # Kích thước khung chụp và khung cửa sổ có thể lệch vài px (viền); lấy theo ảnh.
        return frame, Rect(rect.x, rect.y, w, h)

    def close(self) -> None:
        if not self._closed.is_set():
            self._control.stop()
            self._closed.set()
