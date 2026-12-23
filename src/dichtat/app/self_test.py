"""Tự kiểm tra bản chạy thử trên máy thật: python -m dichtat.app.snip_app --self-test

Không cần thao tác tay. Kiểm tra: màn hình và toạ độ, phím tắt toàn cục (giả lập
bấm phím), chụp màn hình, màn chọn vùng, OCR qua luồng nền, cửa sổ kết quả.
Không in nội dung chữ đọc được (màn hình có thể có thông tin riêng), chỉ in số đếm.
Mã thoát 0 khi mọi mục đạt.
"""

from __future__ import annotations

import logging
import platform
import sys
import time
from collections.abc import Callable

import numpy as np
from PySide6 import __version__ as pyside_version
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QApplication

from dichtat.app.ocr_worker import OcrWorker, WorkerThread
from dichtat.app.result_window import ResultWindow
from dichtat.app.settings import Settings
from dichtat.render.screens import crop, selection_to_physical
from dichtat.render.selector import RegionSelector

log = logging.getLogger("dichtat.selftest")


def wait_until(app: QApplication, cond: Callable[[], bool], timeout_ms: int) -> bool:
    deadline = time.perf_counter() + timeout_ms / 1000
    while time.perf_counter() < deadline:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    app.processEvents()
    return cond()


class _Sender(QObject):
    request = Signal(int, object, str)


class _Report:
    def __init__(self) -> None:
        self.failed: list[str] = []

    def info(self, text: str) -> None:
        print(f"  {text}", flush=True)

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        print(f"[{'ĐẠT' if ok else 'LỖI'}] {name}{': ' + detail if detail else ''}", flush=True)
        if not ok:
            self.failed.append(name)
        return ok


def run_self_test(app: QApplication, settings: Settings) -> int:
    from dichtat.app.snip_app import (
        ScreenGrabber,
        available_ocr_langs,
        current_screen_maps,
        default_ocr_factory,
    )
    from dichtat.platform.hotkey import GlobalHotkeys, send_hotkey

    r = _Report()
    print("== Dịch Tất: tự kiểm tra bản chạy thử ==", flush=True)
    r.info(f"Python {sys.version.split()[0]}, PySide6 {pyside_version}, {platform.platform()}")

    # 1. Màn hình
    maps = current_screen_maps(app)
    for m, s in zip(maps, app.screens(), strict=False):
        r.info(
            f"Màn hình {m.name}: logic {m.logical}, vật lý {m.physical}, "
            f"dpr {s.devicePixelRatio()}, nguồn={m.source}"
        )
    r.check("Đọc thông tin màn hình", bool(maps), f"{len(maps)} màn hình")
    if sys.platform == "win32":
        r.check(
            "Khớp màn hình Qt với Win32",
            all(m.source != "estimate" for m in maps),
            ", ".join(f"{m.name}={m.source}" for m in maps),
        )

    # 2. Phím tắt
    hotkeys = GlobalHotkeys()
    fired: list[str] = []
    hotkeys.activated.connect(fired.append)
    err = hotkeys.register("select", settings.hotkey_select)
    if r.check(f"Đăng ký phím tắt {settings.hotkey_select}", err is None, err or ""):
        if sys.platform == "win32":
            send_hotkey(settings.hotkey_select)
            r.check(
                "Nhận phím tắt khi giả lập bấm phím",
                wait_until(app, lambda: bool(fired), 2000),
                f"nhận {fired}" if fired else "không nhận được WM_HOTKEY trong 2 s",
            )
    hotkeys.unregister_all()

    # 3. Chụp màn hình
    grabber = ScreenGrabber()
    t0 = time.perf_counter()
    shot, origin = grabber.grab_all()
    ms = (time.perf_counter() - t0) * 1000
    r.check(
        "Chụp toàn bộ màn hình",
        shot.shape[:2] == (origin.h, origin.w) and shot.shape[2] == 4,
        f"{shot.shape[1]}x{shot.shape[0]} tại ({origin.x}, {origin.y}) trong {ms:.0f} ms",
    )

    # 4. Màn chọn vùng: hiện rồi huỷ
    selector = RegionSelector()
    cancelled: list[bool] = []
    selector.cancelled.connect(lambda: cancelled.append(True))
    selector.start(shot, origin, maps)
    wait_until(app, lambda: all(w.isVisible() for w in selector.windows), 1000)
    geoms = [(w.geometry().x(), w.geometry().y(), w.width(), w.height()) for w in selector.windows]
    expected = [(m.logical.x, m.logical.y, m.logical.w, m.logical.h) for m in maps]
    r.check("Màn chọn vùng phủ đúng từng màn hình", geoms == expected, f"{geoms}")
    selector.cancel()
    wait_until(app, lambda: not selector.active, 500)
    r.check("Huỷ màn chọn vùng", bool(cancelled) and not selector.active)

    # 5. Đổi toạ độ: chọn nửa giữa màn hình chính
    primary = app.primaryScreen().name()
    m = next((x for x in maps if x.name == primary), maps[0])
    lw, lh = m.logical.w, m.logical.h
    region = selection_to_physical(m, lw * 0.25, lh * 0.25, lw * 0.75, lh * 0.75)
    image = crop(shot, origin, region)
    ok = image is not None and image.shape[:2] == (region.h, region.w)
    r.check("Đổi vùng chọn sang pixel vật lý và cắt ảnh", ok, f"vùng {region}")

    # 6. OCR qua luồng nền
    langs = available_ocr_langs()
    r.info(f"Gói OCR có sẵn: {', '.join(langs)}; đang dùng: {settings.ocr_lang}")
    workers = WorkerThread(OcrWorker(default_ocr_factory))
    results: list[object] = []
    workers.worker.ocr_done.connect(lambda _i, res: results.append(res))
    workers.worker.ocr_failed.connect(lambda _i, msg: results.append(RuntimeError(msg)))
    if image is not None:
        sender = _Sender()
        sender.request.connect(workers.worker.recognize)
        sender.request.emit(1, np.ascontiguousarray(image), settings.ocr_lang)
        wait_until(app, lambda: bool(results), 15000)
    res = results[0] if results else None
    if isinstance(res, Exception) or res is None:
        r.check("OCR vùng giữa màn hình chính", False, str(res) if res else "quá 15 s")
    else:
        r.check(
            "OCR vùng giữa màn hình chính",
            True,
            f"{res.line_count} dòng, {len(res.blocks)} đoạn, {len(res.text)} ký tự, "
            f"{res.ms:.0f} ms (lần đầu gồm cả thời gian khởi tạo engine)",
        )
    workers.stop()

    # 7. Cửa sổ kết quả
    win = ResultWindow()
    win.show_pending(region)
    win.show()
    shown = wait_until(app, win.isVisible, 1000)
    if res is not None and not isinstance(res, Exception):
        win.show_result(region, res)
    wait_until(app, lambda: False, 1500)
    detail = ""
    if sys.platform == "win32":
        from dichtat.platform.win32 import exclude_from_capture

        excluded = exclude_from_capture(int(win.winId()))
        detail = f"loại khỏi ảnh chụp: {excluded}"
        shown = shown and excluded
    r.check("Hiện cửa sổ kết quả", shown, detail)
    win.close()
    grabber.close()

    print(
        "== Kết quả:",
        "TẤT CẢ ĐẠT ==" if not r.failed else f"{len(r.failed)} mục lỗi ==",
        flush=True,
    )
    for name in r.failed:
        print(f"   - {name}", flush=True)
    return 0 if not r.failed else 1
