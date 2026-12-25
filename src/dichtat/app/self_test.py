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
    from dichtat.app.single_instance import is_running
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
    test_key = settings.hotkey_select
    if is_running():
        # App đang chạy giữ phím của người dùng: đăng ký lại sẽ báo "bị app khác dùng" (lỗi giả).
        test_key = E2E_HOTKEY_SELECT
        r.info(f"Dịch Tất đang chạy và giữ {settings.hotkey_select}: thử bằng phím {test_key}")
    err = hotkeys.register("select", test_key)
    if r.check(f"Đăng ký phím tắt {test_key}", err is None, err or ""):
        if sys.platform == "win32":
            send_hotkey(test_key)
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

    # 8. Chữ Nhật, Trung, Hàn bằng RapidOCR (chạy trên máy, không cần gói Windows)
    _check_cjk_ocr(app, r)

    print(
        "== Kết quả:",
        "TẤT CẢ ĐẠT ==" if not r.failed else f"{len(r.failed)} mục lỗi ==",
        flush=True,
    )
    for name in r.failed:
        print(f"   - {name}", flush=True)
    return 0 if not r.failed else 1


CJK_SAMPLES = {
    "ja": "鍛冶屋は剣の修理が必要だと言った。",
    "zh": "铁匠说你的剑需要修理。",
    "zh-tw": "鐵匠說你的劍需要修理。",
    "ko": "대장장이가 검을 고쳐야 한다고 말했다.",
}


def _widget_bgra(widget) -> np.ndarray:  # noqa: ANN001
    from PySide6.QtGui import QImage

    img = widget.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
    ptr = img.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape(img.height(), img.bytesPerLine() // 4, 4)
    return arr[:, : img.width()].copy()  # copy: bộ nhớ của QImage mất khi hàm trả về


def _check_cjk_ocr(app: QApplication, r: _Report) -> None:
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QLabel

    from dichtat.core.metrics import cer
    from dichtat.engines.ocr.rapid_ocr import RapidOcr, is_available

    if not r.check("Có bộ đọc chữ RapidOCR", is_available(), "pip install rapidocr onnxruntime"):
        return
    for lang, text in CJK_SAMPLES.items():
        label = QLabel(text)
        label.setStyleSheet("background: #202830; color: #eeeeee; padding: 12px;")
        label.setFont(QFont(label.font().family(), 14))
        label.adjustSize()
        image = _widget_bgra(label)
        try:
            t0 = time.perf_counter()
            engine = RapidOcr(lang)
            init_ms = (time.perf_counter() - t0) * 1000
            t1 = time.perf_counter()
            got = "".join(ln.text for ln in engine.recognize(image))
            ms = (time.perf_counter() - t1) * 1000
        except Exception as e:  # noqa: BLE001
            r.check(f"Đọc chữ {lang} bằng RapidOCR", False, str(e))
            continue
        err = cer(got, text)
        r.check(
            f"Đọc chữ {lang} bằng RapidOCR",
            err <= 0.10,
            f"sai {err:.0%}, nạp {init_ms:.0f} ms, đọc {ms:.0f} ms; đọc được: {got!r}",
        )
        app.processEvents()


# ----------------------------------------------------------------- thử trọn luồng

E2E_HOTKEY_SELECT = "Ctrl+Alt+Shift+F11"  # khác phím thật; F9 bị app khác chặn trên laptop
E2E_HOTKEY_REPEAT = "Ctrl+Alt+Shift+F12"
E2E_TEXTS = [
    "The quick brown fox jumps over the lazy dog.\nQuest accepted: find the old guild master.",
    "Your party has gained 120 experience points.\nThe merchant will return at sunrise.",
]


def _mouse_drag(app: QApplication, a: tuple[int, int], b: tuple[int, int], steps: int = 12) -> None:
    """Giả lập kéo chuột trái theo pixel vật lý (Windows). Xử lý sự kiện Qt giữa các bước."""
    import ctypes

    user32 = ctypes.windll.user32
    down, up, move = 0x0002, 0x0004, 0x0001
    user32.SetCursorPos(*a)
    wait_until(app, lambda: False, 120)
    user32.mouse_event(down, 0, 0, 0, 0)
    wait_until(app, lambda: False, 80)
    for i in range(1, steps + 1):
        x = round(a[0] + (b[0] - a[0]) * i / steps)
        y = round(a[1] + (b[1] - a[1]) * i / steps)
        user32.SetCursorPos(x, y)
        user32.mouse_event(move, 0, 0, 0, 0)
        wait_until(app, lambda: False, 20)
    user32.mouse_event(up, 0, 0, 0, 0)
    wait_until(app, lambda: False, 100)


def _e2e_window_mode(app: QApplication, controller, r: _Report) -> None:  # noqa: ANN001
    """Dịch cả cửa sổ: một cửa sổ "game" mẫu có hai đoạn chữ, không khoanh vùng."""
    import ctypes

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

    quest = "Quest: find the lost key in the old mill."
    dialog1 = "The blacksmith says your sword needs repair."
    dialog2 = "Come back tomorrow, the forge is still cold."
    game = QWidget()
    game.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)  # đóng là huỷ hẳn, như game thoát
    game.setWindowTitle("Dich Tat e2e game")
    game.setStyleSheet("background: #1e2a36; color: #f0f0f0;")
    top, bottom = QLabel(quest), QLabel(dialog1)
    for lb in (top, bottom):
        lb.setFont(QFont("Segoe UI", 16))
    lay = QVBoxLayout(game)
    lay.setContentsMargins(40, 30, 40, 30)
    lay.addWidget(top)
    lay.addStretch(1)
    lay.addWidget(bottom)
    game.resize(900, 420)
    scr = app.primaryScreen().availableGeometry()
    game.move(scr.x() + (scr.width() - 900) // 2, scr.y() + (scr.height() - 420) // 2)
    game.show()
    game.raise_()
    game.activateWindow()
    wait_until(app, lambda: False, 400)
    # Bấm vào cửa sổ mẫu để nó thành cửa sổ được chọn (như người chơi bấm vào game)
    g = game.frameGeometry()
    screen = app.screenAt(g.center()) or app.primaryScreen()
    dpr = screen.devicePixelRatio()
    sg = screen.geometry()
    cx = round(sg.x() + (g.center().x() - sg.x()) * dpr)
    cy = round(sg.y() + (g.center().y() - sg.y()) * dpr)
    user32 = ctypes.windll.user32
    user32.SetCursorPos(cx, cy)
    user32.mouse_event(0x0002, 0, 0, 0, 0)
    user32.mouse_event(0x0004, 0, 0, 0, 0)
    wait_until(app, lambda: False, 400)
    hwnd = int(game.winId())
    api = controller.window_scanner.api
    if not r.check("[cả cửa sổ] Cửa sổ mẫu được chọn", api.is_foreground(hwnd)):
        game.close()
        return
    t0 = time.perf_counter()
    started = controller.start_window(hwnd)
    r.check("[cả cửa sổ] Bật chế độ dịch cả cửa sổ", started)

    def items() -> list:
        """Khung bản dịch thật, bỏ khung thông báo lỗi (nếu có)."""
        notice = controller.window_notice_text()
        return [
            it
            for it in controller.overlay._items
            if it.text != notice and not it.text.startswith(("Lỗi", "Máy chủ", "Hết lượt"))
        ]

    got = wait_until(app, lambda: len(items()) >= 2, 20000)
    first_ms = (time.perf_counter() - t0) * 1000
    og = controller.overlay.geometry()
    inside = all(
        g.x() <= og.x() + it.x + 4
        and og.x() + it.x + it.w <= g.x() + g.width() + 4
        and g.y() <= og.y() + it.y + 4
        and og.y() + it.y + it.h <= g.y() + g.height() + 4
        for it in items()
    )
    r.check(
        "[cả cửa sổ] Tự tìm và dịch cả hai đoạn, đè đúng trong cửa sổ",
        got and inside and controller.overlay.isVisible(),
        f"{first_ms:.0f} ms; " + " | ".join(it.text for it in items()),
    )
    before = {it.text for it in items()}
    bottom.setText(dialog2)
    t1 = time.perf_counter()
    changed = wait_until(
        app, lambda: len(items()) >= 2 and {it.text for it in items()} != before, 20000
    )
    r.check(
        "[cả cửa sổ] Câu thoại đổi thì tự dịch lại",
        changed,
        f"{(time.perf_counter() - t1) * 1000:.0f} ms; " + " | ".join(it.text for it in items()),
    )
    stats = controller.window_scanner.stats
    r.info(
        f"[cả cửa sổ] {stats['scans']} lần quét, {stats['model_calls']} lượt gọi model, "
        f"{stats['model_segments']} đoạn gửi, {stats['cache_hits']} đoạn lấy từ bộ nhớ"
    )
    game.close()
    stopped = wait_until(app, lambda: not controller.window_mode, 5000)
    r.check("[cả cửa sổ] Đóng game thì tự tắt", stopped)


def _ensure_on_top(app: QApplication, widget, center_phys) -> str | None:  # noqa: ANN001
    """Đảm bảo ô chữ mẫu không bị cửa sổ khác che (lần lỗi cũ: OCR đọc nhầm cửa sổ phía sau).

    Trả về None nếu đã nằm trên cùng, nếu không thì tiêu đề cửa sổ đang che.
    """
    from dichtat.platform import win32

    hwnd = int(widget.winId())
    x, y = round(center_phys[0]), round(center_phys[1])
    top = 0
    for _ in range(10):
        top = win32.window_at(x, y)
        if top == hwnd:
            return None
        win32.bring_to_top(hwnd)
        widget.raise_()
        wait_until(app, lambda: False, 200)
    return win32.window_title(top) or f"hwnd={top}"


def run_e2e(app: QApplication, settings: Settings) -> int:
    """Thử như người dùng thật: hiện chữ mẫu trên từng màn hình, giả lập phím tắt và kéo chuột,
    so chữ đọc được với chữ mẫu. Dùng phím tắt riêng, không ghi đè cài đặt của người dùng.
    Trong lúc chạy (vài giây/màn hình) không chạm chuột.
    """
    import ctypes
    from dataclasses import replace

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import QLabel

    from dichtat.app.snip_app import ScreenGrabber, SnipController, current_screen_maps
    from dichtat.core.metrics import cer
    from dichtat.platform.hotkey import GlobalHotkeys, send_hotkey

    r = _Report()
    print("== Dịch Tất: thử trọn luồng (giả lập phím tắt và kéo chuột) ==", flush=True)
    if sys.platform != "win32":
        r.check("Chạy trên Windows", False, "thử trọn luồng cần Windows")
        return 1

    class _Point(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    saved_pos = _Point()
    ctypes.windll.user32.GetCursorPos(ctypes.byref(saved_pos))

    # Chọn vùng thì đọc một lần (cửa sổ kết quả có chữ để chấm); phần tự đọc lại bật riêng.
    test_settings = replace(
        settings,
        hotkey_select=E2E_HOTKEY_SELECT,
        hotkey_repeat=E2E_HOTKEY_REPEAT,
        watch_after_select=False,
        show_overlay=True,  # bài thử chấm cả bản dịch đè, không theo cài đặt ẩn của người dùng
    )
    grabber = ScreenGrabber()
    controller = SnipController(app, test_settings, grabber, save=lambda _s: None)
    hotkeys = GlobalHotkeys()
    for name, text in (("select", E2E_HOTKEY_SELECT), ("repeat", E2E_HOTKEY_REPEAT)):
        err = hotkeys.register(name, text)
        r.check(f"Đăng ký phím tắt thử {text}", err is None, err or "")
    hotkeys.activated.connect(
        lambda n: controller.select_region() if n == "select" else controller.repeat_region()
    )

    maps = current_screen_maps(app)
    try:
        for i, m in enumerate(maps):
            expected = E2E_TEXTS[i % len(E2E_TEXTS)]
            label = QLabel(expected)
            label.setWindowFlags(
                Qt.WindowType.FramelessWindowHint
                | Qt.WindowType.WindowStaysOnTopHint
                | Qt.WindowType.Tool
            )
            label.setStyleSheet("background: white; color: black; padding: 24px;")
            label.setFont(QFont("Segoe UI", 20))
            label.adjustSize()
            lw, lh = label.width(), label.height()
            label.move(m.logical.x + (m.logical.w - lw) // 2, m.logical.y + (m.logical.h - lh) // 2)
            label.show()
            label.raise_()
            wait_until(app, lambda: False, 500)

            g = label.geometry()
            a = m.to_physical(g.x() + 6, g.y() + 6)
            b = m.to_physical(g.x() + g.width() - 6, g.y() + g.height() - 6)
            cover = _ensure_on_top(app, label, m.to_physical(g.center().x(), g.center().y()))
            if not r.check(
                f"[{m.name}] Ô chữ mẫu nằm trên cùng",
                cover is None,
                f"bị cửa sổ {cover!r} che, thu nhỏ cửa sổ đó rồi chạy lại" if cover else "",
            ):
                label.close()
                continue
            controller.result.source.clear()
            send_hotkey(E2E_HOTKEY_SELECT)
            if not r.check(
                f"[{m.name}] Phím tắt mở màn chọn vùng",
                wait_until(app, lambda: controller.selector.active, 2000),
            ):
                label.close()
                continue
            wait_until(app, lambda: False, 300)
            _mouse_drag(app, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])))
            got_text = wait_until(
                app, lambda: bool(controller.result.source.toPlainText().strip()), 8000
            )
            text = controller.result.source.toPlainText()
            err_rate = cer(text.replace("\n", " "), expected.replace("\n", " "))
            r.check(
                f"[{m.name}] Kéo chọn vùng rồi đọc đúng chữ mẫu",
                got_text and err_rate <= 0.05,
                f"vùng {controller.settings.last_region}, sai {err_rate:.1%} ký tự; "
                f"đọc được: {text!r}",
            )
            controller.result.source.clear()
            send_hotkey(E2E_HOTKEY_REPEAT)
            wait_until(app, lambda: bool(controller.result.source.toPlainText().strip()), 8000)
            err2 = cer(
                controller.result.source.toPlainText().replace("\n", " "),
                expected.replace("\n", " "),
            )
            r.check(f"[{m.name}] Phím đọc lại vùng cũ", err2 <= 0.05, f"sai {err2:.1%} ký tự")

            # Lớp phủ: có bản dịch và nằm đè lên ô chữ mẫu
            def overlay_ready() -> bool:
                items = controller.overlay._items
                return bool(items) and not items[0].text.startswith(("Lỗi", "Không thấy"))

            if controller.settings.auto_translate:
                ready = wait_until(app, overlay_ready, 15000)
                items = controller.overlay._items
                og = controller.overlay.geometry()
                hit = False
                for it in items:
                    ix, iy = og.x() + it.x, og.y() + it.y
                    hit = hit or (
                        ix < g.x() + g.width()
                        and ix + it.w > g.x()
                        and iy < g.y() + g.height()
                        and iy + it.h > g.y()
                    )
                texts = " | ".join(it.text for it in items)
                r.check(
                    f"[{m.name}] Bản dịch đè lên chữ mẫu",
                    ready and hit and controller.overlay.isVisible(),
                    f"{len(items)} khung: {texts!r}",
                )

            # Tự đọc lại (quét vùng bằng bộ quét chung): đổi chữ trong ô mẫu, chữ cũ phải
            # biến mất và chữ mới được đọc, không cần bấm gì.
            changed = E2E_TEXTS[(i + 1) % len(E2E_TEXTS)]
            controller.set_watch(True)
            wait_until(app, lambda: False, 1500)
            label.setText(changed)
            target = changed.replace("\n", " ")

            def scanned_text() -> str:
                regions = controller.window_scanner._tracker.regions()
                regions = sorted(regions, key=lambda reg: (reg.rect.y, reg.rect.x))
                return " ".join(reg.source_text for reg in regions)

            def reread_ok(target: str = target) -> bool:
                return cer(scanned_text(), target) <= 0.05

            got = wait_until(app, reread_ok, 8000)
            seen = scanned_text()
            controller.set_watch(False)
            r.check(f"[{m.name}] Tự đọc lại khi chữ đổi", got, f"đọc được: {seen!r}")
            controller._clear_overlay()
            label.close()

            # Chữ nhỏ, sáng trên nền tối như hộp thoại game (đi qua nhánh phóng to 2x)
            small_text = "Press E to talk to the blacksmith. Your sword needs repair."
            small = QLabel(small_text)
            small.setWindowFlags(label.windowFlags())
            small.setStyleSheet("background: #202830; color: #e8e8e8; padding: 10px;")
            small.setFont(QFont("Segoe UI", 9))
            small.adjustSize()
            small.move(
                m.logical.x + (m.logical.w - small.width()) // 2,
                m.logical.y + (m.logical.h - small.height()) // 2,
            )
            small.show()
            small.raise_()
            wait_until(app, lambda: False, 400)
            sg = small.geometry()
            a = m.to_physical(sg.x() + 3, sg.y() + 3)
            b = m.to_physical(sg.x() + sg.width() - 3, sg.y() + sg.height() - 3)
            controller.result.source.clear()
            send_hotkey(E2E_HOTKEY_SELECT)
            if wait_until(app, lambda: controller.selector.active, 2000):
                wait_until(app, lambda: False, 300)
                _mouse_drag(app, (round(a[0]), round(a[1])), (round(b[0]), round(b[1])))
                wait_until(app, lambda: bool(controller.result.source.toPlainText().strip()), 8000)
            got = controller.result.source.toPlainText()
            err3 = cer(got.replace("\n", " "), small_text)
            r.check(
                f"[{m.name}] Đọc chữ nhỏ 9pt sáng trên nền tối",
                err3 <= 0.10,
                f"sai {err3:.1%} ký tự; đọc được: {got!r}",
            )
            controller._clear_overlay()
            small.close()
            wait_until(app, lambda: False, 200)
        _e2e_window_mode(app, controller, r)
    finally:
        hotkeys.unregister_all()
        controller.stop()
        grabber.close()
        ctypes.windll.user32.SetCursorPos(saved_pos.x, saved_pos.y)

    print(
        "== Kết quả:",
        "TẤT CẢ ĐẠT ==" if not r.failed else f"{len(r.failed)} mục lỗi ==",
        flush=True,
    )
    for name in r.failed:
        print(f"   - {name}", flush=True)
    return 0 if not r.failed else 1


# ----------------------------------------------------------------- thử dịch giọng nói

VOICE_SAMPLES = (
    "Welcome to the village, traveler. The bridge to the north was destroyed last night.",
    "Find the blacksmith before sunset, and bring him this sword.",
)


def _ps_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def synth_speech_wav(sentences: tuple[str, ...], culture: str, path, pause_ms: int = 1500) -> str:  # noqa: ANN001
    """Đọc các câu bằng giọng có sẵn của Windows, nghỉ `pause_ms` giữa hai câu.

    Trả về "" nếu được, không thì lý do lỗi.
    """
    import subprocess
    from pathlib import Path

    path = Path(path)
    text_file = path.with_suffix(".txt")
    text_file.write_text("\n".join(sentences), encoding="utf-8")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$v = $s.GetInstalledVoices() | Where-Object "
        f"{{ $_.VoiceInfo.Culture.Name -eq {_ps_quote(culture)} }} | Select-Object -First 1; "
        "if (-not $v) { exit 3 }; "
        "$s.SelectVoice($v.VoiceInfo.Name); "
        "$p = New-Object System.Speech.Synthesis.PromptBuilder; "
        f"$lines = [IO.File]::ReadAllLines({_ps_quote(str(text_file))}, [Text.Encoding]::UTF8); "
        "foreach ($l in $lines) { $p.AppendText($l); "
        f"$p.AppendBreak([TimeSpan]::FromMilliseconds({pause_ms})) }}; "
        f"$s.SetOutputToWaveFile({_ps_quote(str(path))}); $s.Speak($p); $s.Dispose()"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=120
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"không chạy được PowerShell: {e}"
    if res.returncode == 3:
        return f"Windows chưa có giọng đọc {culture}"
    if res.returncode != 0 or not path.exists() or path.stat().st_size < 1000:
        return f"tạo giọng đọc lỗi (mã {res.returncode})"
    return ""


def word_accuracy(heard: str, expected: str) -> float:
    """Tỷ lệ từ khớp (1.0 = đúng hết), so sau khi bỏ dấu câu và chữ hoa."""
    import difflib

    from dichtat.engines.stt.base import normalize

    a, b = normalize(heard).split(), normalize(expected).split()
    if not b:
        return 0.0
    matched = sum(m.size for m in difflib.SequenceMatcher(None, a, b).get_matching_blocks())
    return matched / max(len(a), len(b))


def run_voice_test(app: QApplication, settings: Settings) -> int:
    """Windows đọc câu mẫu qua loa, app nghe bằng loopback, Whisper chuyển thành chữ, rồi dịch.

    Cần loa/tai nghe đang bật (không cần to). Lần đầu sẽ tải model Whisper.
    """
    import tempfile
    from pathlib import Path

    r = _Report()
    print("== Dịch Tất: thử dịch giọng nói ==", flush=True)
    if sys.platform != "win32":
        r.check("Chạy trên Windows", False, "thu tiếng loa cần Windows")
        return 1
    try:
        import faster_whisper
        import pyaudiowpatch  # noqa: F401
    except ImportError as e:
        r.check("Có thư viện dịch giọng nói", False, f"{e} (pip install -e .[windows])")
        return 1
    r.check("Có thư viện dịch giọng nói", True, f"faster-whisper {faster_whisper.__version__}")

    from dichtat.engines.audio.capture import LoopbackSource
    from dichtat.engines.audio.vad import SileroVad, default_vad

    r.check("Silero VAD chạy được", isinstance(default_vad(), SileroVad))
    from dichtat.engines.audio.denoise import DenoisedVad, model_path

    if model_path().is_file():  # tải lần đầu bật nghe giọng
        vad = default_vad(denoise=model_path())
        ok = isinstance(vad, DenoisedVad)
        if ok:
            prob = vad(np.zeros(512, dtype=np.float32))
            ok = 0.0 <= prob <= 1.0
        r.check("Lọc nhạc nền (GTCRN) chạy được", ok)
    probe = LoopbackSource()
    try:
        probe.start()
        r.check("Tìm thấy loa để nghe", True, probe.name)
    except Exception as e:  # noqa: BLE001
        r.check("Tìm thấy loa để nghe", False, str(e))
        return 1
    finally:
        probe.stop()

    import shutil

    from dichtat.config import data_dir

    # File âm thanh mẫu để cạnh dữ liệu app (không rải ra ổ hệ thống), xoá khi thử xong.
    data_dir().mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="voice-test-", dir=data_dir()))
    try:
        return _voice_test_body(app, settings, r, tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _voice_test_body(app: QApplication, settings: Settings, r: _Report, tmp) -> int:  # noqa: ANN001
    from dichtat.app.snip_app import build_translator
    from dichtat.app.voice_mode import VoiceTranslator
    from dichtat.context.profiles import default_profile
    from dichtat.engines.audio.capture import LoopbackSource
    from dichtat.engines.stt.factory import make_stt_engine, stt_label
    from dichtat.render.subtitle import SubtitleWindow
    from dichtat.storage.db import Database

    wav = tmp / "mau.wav"
    err = synth_speech_wav(VOICE_SAMPLES, "en-US", wav)
    if not r.check("Tạo câu nói mẫu bằng giọng Windows", not err, err):
        return 1

    from dichtat.app.voice_mode import SOURCE_CAPTIONS

    source = settings.voice_source
    engine = make_stt_engine(settings.voice_model)
    label = stt_label(settings.voice_model)
    if source == SOURCE_CAPTIONS:
        from dichtat.engines.stt.live_captions import is_available

        if not r.check("Máy có Live Captions của Windows", is_available()):
            return 1
        r.info("Cách nghe: Live Captions của Windows")
    else:
        if not engine.is_downloaded():
            r.info(f"Đang tải model {label} lần đầu, chờ vài phút...")
        t0 = time.perf_counter()
        try:
            engine.load()
        except Exception as e:  # noqa: BLE001
            r.check(f"Nạp model {label}", False, str(e))
            return 1
        r.check(f"Nạp model {label}", True, f"{time.perf_counter() - t0:.1f} s")

    voice = VoiceTranslator(
        source_factory=LoopbackSource,
        engine_factory=lambda: engine,
        translator_factory=lambda name: build_translator(name, settings),
        db_factory=lambda: Database(":memory:"),  # không dùng bộ nhớ dịch: luôn gọi model thật
        min_call_s=1.0,
    )
    heard: dict[int, tuple[str, float]] = {}
    translated: dict[int, tuple[str, float]] = {}
    states: list[str] = []
    finished: list[str] = []
    notices: list[str] = []
    joined: dict[int, str] = {}  # câu nói tiếp câu trước: chữ của cả câu
    voice.line_heard.connect(lambda i, t: heard.__setitem__(i, (t, time.perf_counter())))
    voice.line_translated.connect(lambda i, t: translated.__setitem__(i, (t, time.perf_counter())))
    voice.state_changed.connect(states.append)
    voice.finished.connect(finished.append)
    voice.notice.connect(lambda t, s: notices.append(t))

    sub = SubtitleWindow(settings.voice_font_px, settings.voice_show_original)
    screen = app.primaryScreen()
    if screen is not None:
        sub.set_area(screen.geometry())
    voice.line_heard.connect(sub.on_heard)
    voice.line_joined.connect(sub.on_joined)
    voice.line_joined.connect(lambda i, before, whole: joined.__setitem__(i, whole))
    merged: set[int] = set()  # mẩu đã gộp vào câu sau: có thể không có bản dịch riêng
    voice.line_joined.connect(lambda i, before, whole: merged.add(before))
    voice.line_translated.connect(sub.on_translated)
    sub.show()

    import winsound

    ctx = default_profile().context("en")
    try:
        voice.start(settings.translator, ctx, "en", source=source)
        if not r.check(
            f"Bắt đầu nghe ({source})",
            wait_until(app, lambda: "listening" in states or finished, 30_000) and not finished,
            finished[0] if finished else "",
        ):
            return 1
        app.processEvents()
        time.sleep(0.5)
        play_start = time.perf_counter()
        winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
        import wave

        with wave.open(str(wav), "rb") as w:
            length_s = w.getnframes() / w.getframerate()
        play_end = play_start + length_s
        r.info(f"Đang phát câu mẫu ({length_s:.1f} s)...")

        def settled() -> bool:
            # VAD có thể cắt câu mẫu thành nhiều câu hơn VOICE_SAMPLES: chờ tới khi hết tiếng
            # ít nhất 3 s (câu cuối đã nghe xong) và mọi câu đã nghe đều có bản dịch.
            now = time.perf_counter()
            last_heard = max((t for _, t in heard.values()), default=play_end)
            quiet = now > play_end + 3.0 and now > last_heard + 1.0
            return (
                quiet and bool(heard) and all(i in translated or i in merged for i in list(heard))
            )

        wait_until(app, settled, int((length_s + 30) * 1000))
    finally:
        winsound.PlaySound(None, 0)
        voice.stop()

    lines = [heard[i][0] for i in sorted(heard)]
    for i in sorted(heard):
        r.info(f"Nghe: {heard[i][0]}")
        if i in joined:
            r.info(f"Nối với câu trước: {joined[i]}")
        if i in translated:
            r.info(f"Dịch: {translated[i][0]}")
    for t in notices:
        r.info(f"Thông báo: {t}")
    r.info(
        f"Số câu VAD cắt ra: {voice.stats['utterances']}, bỏ vì nghi bịa: "
        f"{voice.stats['filtered']}, bỏ vì máy chậm: {voice.stats['dropped_audio']}"
    )
    if not lines:
        r.check(
            "Nghe được câu nói",
            False,
            "không nghe được gì: kiểm tra loa không bị tắt tiếng và đúng loa mặc định",
        )
    else:
        acc = word_accuracy(" ".join(lines), " ".join(VOICE_SAMPLES))
        r.check("Chuyển giọng nói thành chữ", acc >= 0.85, f"đúng {acc:.0%} số từ")
        r.check("Tách thành từng câu", len(lines) >= len(VOICE_SAMPLES), f"{len(lines)} câu")
        whole = [i for i in heard if i not in merged]
        ok = [i for i in whole if i in translated and translated[i][0] != heard[i][0]]
        r.check("Dịch sang tiếng Việt", len(ok) == len(whole), f"{len(ok)}/{len(whole)} câu")
        if translated:
            last = max(t for _, t in translated.values())
            r.info(
                f"Phụ đề cuối hiện sau khi hết tiếng {max(0.0, last - play_end):.1f} s "
                f"(câu đầu: {min(t for _, t in heard.values()) - play_start:.1f} s từ lúc phát)"
            )
    sub.close()
    print(
        "== Kết quả:",
        "TẤT CẢ ĐẠT ==" if not r.failed else f"{len(r.failed)} mục lỗi ==",
        flush=True,
    )
    for name in r.failed:
        print(f"   - {name}", flush=True)
    return 0 if not r.failed else 1


CLIP_SAMPLES = (
    # (chữ công cụ móc chữ chép ra, chữ mong đợi sau khi làm sạch)
    (
        "Welcome back, Commander. The enemy fleet was spotted near the eastern gate.",
        "Welcome back, Commander. The enemy fleet was spotted near the eastern gate.",
    ),
    ("お前は誰だ？\nここで何をしている！", "お前は誰だ？ここで何をしている！"),
    ("ここここんんんんににににちちちちはははは", "こんにちは"),
)
_VI_LETTERS = set("ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")


def _set_clipboard_from_other_process(text: str) -> str:
    """Chép chữ vào clipboard từ một tiến trình khác (như công cụ móc chữ). Trả về lỗi hoặc ""."""
    import os
    import subprocess

    env = dict(os.environ, DICHTAT_CLIP=text)
    try:
        p = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "Set-Clipboard -Value $env:DICHTAT_CLIP",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return str(e)
    return p.stderr.strip() if p.returncode else ""


def run_clip_test(app: QApplication, settings: Settings) -> int:
    """Thử dịch clipboard: một tiến trình khác chép câu Anh, Nhật vào clipboard như Textractor.

    Ghi đè clipboard trong lúc thử, xong thì trả lại nội dung cũ.
    """
    from PySide6.QtCore import QMimeData

    from dichtat.app.clipboard_mode import ClipboardWatcher
    from dichtat.app.snip_app import build_translator
    from dichtat.app.voice_mode import SOURCE_TEXT, VoiceTranslator
    from dichtat.context.profiles import default_profile
    from dichtat.render.subtitle import SubtitleWindow
    from dichtat.storage.db import Database

    r = _Report()
    print("== Dịch Tất: thử dịch chữ được chép (clipboard) ==", flush=True)
    if sys.platform != "win32":
        r.check("Chạy trên Windows", False, "cần PowerShell để chép từ tiến trình khác")
        return 1
    cb = app.clipboard()
    saved = QMimeData()
    old = cb.mimeData()
    if old is not None:
        for fmt in old.formats():
            saved.setData(fmt, old.data(fmt))

    clip = VoiceTranslator(
        source_factory=lambda: None,  # nguồn chữ: không dùng
        engine_factory=lambda: None,
        translator_factory=lambda name: build_translator(name, settings),
        db_factory=lambda: Database(":memory:"),  # không dùng bộ nhớ dịch: luôn gọi model thật
        min_call_s=1.0,
        label="Clipboard",
    )
    watcher = ClipboardWatcher(cb)
    copied: list[tuple[str, float]] = []
    heard: dict[int, str] = {}
    translated: dict[int, tuple[str, float]] = {}
    notices: list[str] = []
    watcher.text_copied.connect(lambda t: copied.append((t, time.perf_counter())))
    watcher.text_copied.connect(clip.add_text)
    clip.line_heard.connect(lambda i, t: heard.__setitem__(i, t))
    clip.line_translated.connect(lambda i, t: translated.__setitem__(i, (t, time.perf_counter())))
    clip.notice.connect(lambda t, s: notices.append(t))
    sub = SubtitleWindow(settings.voice_font_px, settings.voice_show_original)
    screen = app.primaryScreen()
    if screen is not None:
        sub.set_area(screen.geometry())
    clip.line_heard.connect(sub.on_heard)
    clip.line_translated.connect(sub.on_translated)
    sub.show()
    try:
        clip.start(settings.translator, default_profile().context(None), None, SOURCE_TEXT)
        watcher.start()
        cb.setText("Dòng do chính Dịch Tất chép (nút Sao chép)")
        wait_until(app, lambda: bool(copied), 800)
        r.check("Bỏ qua chữ do chính app chép", not copied, copied[0][0] if copied else "")
        copied.clear()
        for raw, expect in CLIP_SAMPLES:
            err = _set_clipboard_from_other_process(raw)
            t0 = time.perf_counter()
            if not r.check("Chép từ tiến trình khác", not err, err):
                continue
            got = wait_until(app, lambda e=expect: bool(copied) and copied[-1][0] == e, 3000)
            r.check(
                f"Nhận câu đã làm sạch: {expect[:30]}",
                got,
                "" if got else f"nhận được {copied[-1][0]!r}" if copied else "không nhận được",
            )
            line_id = next((i for i, t in sorted(heard.items()) if t == expect), None)
            if not got or line_id is None:
                continue
            heard.pop(line_id)
            done = wait_until(app, lambda lid=line_id: lid in translated, 20_000)
            text, at = translated.get(line_id, ("", 0.0))
            vi = done and text != expect and any(ch in _VI_LETTERS for ch in text.lower())
            r.check("Dịch sang tiếng Việt", vi, f"{text} ({at - t0:.1f} s)" if done else "quá 20 s")
            wait_until(app, lambda: False, 1200)  # người đọc bấm sang câu sau
    finally:
        watcher.stop()
        clip.stop()
        sub.close()
        cb.setMimeData(saved)  # trả lại clipboard cũ (setMimeData giữ quyền sở hữu saved)
    for t in notices:
        r.info(f"Thông báo: {t}")
    print(
        "== Kết quả:",
        "TẤT CẢ ĐẠT ==" if not r.failed else f"{len(r.failed)} mục lỗi ==",
        flush=True,
    )
    for name in r.failed:
        print(f"   - {name}", flush=True)
    return 0 if not r.failed else 1


RENDER_VI = ("ẶNG ỖNG ỮA ẪY ẬY", "Quyết định của Nguyễn Văn Ẩn: “Ồ, thế à?”", "ặ ẵ ễ ộ ữ ỹ đ ơ ư")
RENDER_CJK = ("お前は誰だ？ここで何をしている！", "你在这里做什么？", "여기서 뭐 하는 거야?")
SMALL_CAPS_VI = "ỖNG ẪY ỮA ỄNH ẴN"
# Mục menu game thường gặp, dịch ra dài hơn chữ gốc tiếng Anh (Quest Log, Skills, Audio...).
RENDER_MENU = ("Nhật ký nhiệm vụ", "Túi đồ", "Kỹ năng đặc biệt", "Cài đặt âm thanh", "Thoát")


def run_render_test(app: QApplication, settings: Settings) -> int:
    """Soi lỗi phông khi hiện bản dịch: thiếu chữ, ô vuông, dấu bị cắt, phụ đề tràn.

    Chạy trên mọi phông tiếng Việt của máy và lưu ảnh mẫu `render-test.png` trong thư mục dữ
    liệu để xem bằng mắt.
    """
    from PySide6.QtCore import QRect, QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QFontDatabase, QImage, QPainter

    from dichtat.config import data_dir
    from dichtat.render.font_check import clipped_px, color_fringe, missing_glyphs
    from dichtat.render.overlay import (
        PADDING,
        DisplayMode,
        OverlayItem,
        OverlayWindow,
        fit_font,
        layout_ink,
        layout_replace,
    )
    from dichtat.render.subtitle import SubtitleWindow
    from dichtat.render.text_style import (
        DEFAULT_FONT,
        PREFERRED_FONTS,
        covers_vietnamese,
        draw_text,
        keep_last_words,
        make_font,
        outline_color_for,
        vietnamese_fonts,
    )

    r = _Report()
    print("== Dịch Tất: thử hiển thị phông chữ ==", flush=True)
    claimed = [
        f
        for f in QFontDatabase.families(QFontDatabase.WritingSystem.Vietnamese)
        if not QFontDatabase.isPrivateFamily(f) and not f.startswith("@")
    ]
    fonts = vietnamese_fonts()
    rejected = [f for f in claimed if f not in fonts]
    r.check(
        "Có phông đủ chữ tiếng Việt",
        bool(fonts),
        f"{len(fonts)} phông; bỏ {len(rejected)} phông khai báo tiếng Việt mà thiếu chữ dựng sẵn"
        + (f" ({', '.join(rejected[:8])}{'...' if len(rejected) > 8 else ''})" if rejected else ""),
    )
    r.check(
        f"Phông đang dùng ({settings.overlay_font}) đủ chữ tiếng Việt",
        covers_vietnamese(settings.overlay_font),
    )

    tofu = []
    for fam in fonts:
        miss = missing_glyphs(make_font(fam, 20), "".join(RENDER_VI))
        if miss:
            tofu.append(f"{fam}: {miss}")
    r.check("Không có ô vuông trong chữ tiếng Việt", not tofu, "; ".join(tofu[:5]))

    for fam in dict.fromkeys([settings.overlay_font, DEFAULT_FONT]):
        miss = missing_glyphs(make_font(fam, 20), "".join(RENDER_CJK))
        r.check(f"Chữ Nhật/Trung/Hàn có phông dự phòng ({fam})", not miss, f"thiếu: {miss}")

    flags = int(Qt.TextFlag.TextWordWrap) | int(Qt.AlignmentFlag.AlignVCenter)
    clipped = []
    checked = 0
    for fam in fonts:
        for bold in (False, True):
            base = make_font(fam, 20, bold)
            for h in (16, 24, 36, 56):
                for text in RENDER_VI[:2]:
                    font, needed = fit_font(base, text, 640, h, 48, settings.overlay_font_min_px)
                    box = QRectF(0, 0, 640, max(h, needed)).adjusted(
                        PADDING, PADDING, -PADDING, -PADDING
                    )
                    checked += 1
                    px = clipped_px(font, text, box, flags)
                    if px > 1:
                        clipped.append(
                            f"{fam}{' đậm' if bold else ''} {font.pixelSize()}px: {px}px"
                        )
    r.check(
        "Dấu tiếng Việt nằm trong khung chữ khi co chữ vừa khung",
        not clipped,
        f"{checked} lần vẽ" + (f"; tràn: {'; '.join(clipped[:6])}" if clipped else ""),
    )

    fringe = color_fringe(make_font(settings.overlay_font, 14), RENDER_VI[0])
    r.check(
        "Chữ khử răng cưa xám, không viền màu ClearType",
        fringe <= 8,
        f"lệch màu lớn nhất {fringe}/255",
    )

    # Menu dọc, nhãn dịch dài hơn chữ gốc: chữ dịch co lại, nằm gọn trong khung chữ gốc.
    menu_bg = (40, 40, 90)
    menu = [
        OverlayItem(20, 20 + 24 * i, 64, 22, text, menu_bg) for i, text in enumerate(RENDER_MENU)
    ]
    menu_font = make_font(settings.overlay_font, 20, settings.overlay_bold)

    def outside(item: OverlayItem, lay) -> bool:  # noqa: ANN001
        box = QRectF(item.x, item.y, item.w, item.h)
        return lay.box != box or not box.adjusted(-0.5, -0.5, 0.5, 0.5).contains(layout_ink(lay))

    bad = []
    sizes = []
    for item in menu:
        lay = layout_replace(item, item.text, menu_font, 48)
        sizes.append(lay.font.pixelSize())
        if outside(item, lay):
            bad.append(item.text)
    r.check(
        "Nhãn menu: chữ dịch nằm gọn trong khung chữ gốc",
        not bad,
        f"{len(menu)} nhãn, khung 64x22, chữ {min(sizes)}-{max(sizes)} px"
        + (f"; tràn: {bad}" if bad else ""),
    )
    # Nút một dòng (như Master Duel): chữ dịch trong khung, cỡ gần bằng chữ gốc, căn giữa.
    button = OverlayItem(300, 300, 330, 34, "Tên của lá bài này là gì?", menu_bg)
    lay = layout_replace(button, button.text, menu_font, 48)
    r.check(
        "Chữ dịch trên nút một dòng nằm trong khung, gần bằng chữ gốc, căn giữa",
        lay.single and not outside(button, lay) and lay.font.pixelSize() >= 0.75 * (button.h - 4),
        f"khung cao 34 px, chữ {lay.font.pixelSize()} px",
    )
    # Khung quá chật cho bản dịch: rút gọn bằng "…", vẫn không tràn.
    tiny = OverlayItem(300, 400, 40, 12, "Nhận phần thưởng nhiệm vụ hằng ngày", menu_bg)
    lay = layout_replace(tiny, tiny.text, menu_font, 48)
    r.check(
        "Khung quá chật: rút gọn, không tràn ra ngoài",
        not outside(tiny, lay),
        f"khung 40x12, chữ {lay.font.pixelSize()} px: {lay.text!r}",
    )
    menu_win = OverlayWindow(DisplayMode.REPLACE)
    menu_win.resize(260, 30 + 24 * len(menu))
    menu_win.set_font(settings.overlay_font, settings.overlay_bold)
    menu_win.set_items(menu)
    menu_img = menu_win.grab().toImage()
    menu_win.close()

    sub = SubtitleWindow(font_px=settings.voice_font_px, show_original=True)
    sub.apply_style(
        settings.voice_font_px,
        True,
        family=settings.overlay_font,
        text_style=settings.text_style,
        bg_opacity_pct=settings.subtitle_opacity_pct,
        position="bottom",
    )
    sub.set_area(QRect(0, 0, 1920, 800))
    long_vi = "Nếu ngươi muốn qua cây cầu phía bắc thì hãy tìm người thợ rèn trước khi trời tối. "
    for i in range(1, 4):
        sub.on_heard(i, RENDER_CJK[0] * 3)
        sub.on_translated(i, f"Câu {i}: " + long_vi * 3)
    sub_img = sub.grab().toImage()
    r.check(
        "Phụ đề câu dài vẫn hiện câu mới nhất",
        bool(sub.painted) and sub.painted[-1].startswith("Câu 3"),
        f"cửa sổ cao {sub.height()} px, hiện {len(sub.painted)} dòng",
    )
    sub.close()

    # Ảnh mẫu: mỗi phông quen thuộc một hàng, đủ ba kiểu hiển thị, để soi bằng mắt.
    sample_fonts = [
        f for f in dict.fromkeys([settings.overlay_font, *PREFERRED_FONTS]) if f in fonts
    ]
    row_h = 150
    sheet = QImage(
        1500,
        40 + row_h * len(sample_fonts) + sub_img.height() + menu_img.height() + 30,
        QImage.Format.Format_RGB32,
    )
    sheet.fill(QColor(70, 90, 110))
    p = QPainter(sheet)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setFont(QFont(DEFAULT_FONT, 10))
    p.setPen(QColor(255, 255, 255))
    p.drawText(
        10, 24, "trái: che chữ gốc, co vừa khung | giữa: chữ viền | phải: chữ Nhật/Trung/Hàn"
    )
    white = QColor(255, 255, 255)
    for i, fam in enumerate(sample_fonts):
        y = 40 + i * row_h
        p.setFont(QFont(DEFAULT_FONT, 9))
        p.setPen(QColor(255, 255, 0))
        p.drawText(10, y + 14, fam)
        top = y + 20.0
        for h, text in ((22, RENDER_VI[0]), (34, RENDER_VI[1]), (50, RENDER_VI[2])):
            font, needed = fit_font(
                make_font(fam, 20), text, 560, h, 48, settings.overlay_font_min_px
            )
            box = QRectF(10, top, 560, max(h, needed))
            p.fillRect(box, QColor(24, 24, 24))
            p.setFont(font)
            inner = box.adjusted(PADDING, PADDING, -PADDING, -PADDING)
            draw_text(p, inner, flags | int(Qt.TextFlag.TextDontClip), text, white)
            top += box.height() + 4
        wrap = int(Qt.TextFlag.TextWordWrap)
        p.setFont(make_font(fam, 26, True))
        outline = outline_color_for(white)
        mid = keep_last_words(RENDER_VI[1])  # như lớp phủ song ngữ
        draw_text(p, QRectF(600, y + 20, 520, row_h - 24), wrap, mid, white, outline, 2.0)
        p.setFont(make_font(fam, 22))
        draw_text(p, QRectF(1140, y + 20, 350, row_h - 24), wrap, "\n".join(RENDER_CJK), white)
    p.drawImage(10, 40 + row_h * len(sample_fonts) + 10, sub_img)
    p.drawImage(10, 40 + row_h * len(sample_fonts) + sub_img.height() + 20, menu_img)
    p.end()
    out = data_dir() / "render-test.png"
    data_dir().mkdir(parents=True, exist_ok=True)
    r.check("Lưu ảnh mẫu", sheet.save(str(out)), str(out))

    # Chữ hoa hai dấu ở cỡ nhỏ: soi bằng mắt cỡ nhỏ nhất còn đọc rõ của từng phông, để chọn
    # "Cỡ chữ tối thiểu" (lớp phủ không co chữ nhỏ hơn cỡ đó).
    sizes = list(range(9, 17))
    cell_w, cell_h = 210, 34
    small = QImage(
        130 + cell_w * len(sizes), 30 + cell_h * len(sample_fonts), QImage.Format.Format_RGB32
    )
    small.fill(QColor(24, 24, 24))
    p = QPainter(small)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setFont(QFont(DEFAULT_FONT, 8))
    p.setPen(QColor(255, 255, 0))
    for j, px in enumerate(sizes):
        p.drawText(130 + cell_w * j, 16, f"{px} px")
    for i, fam in enumerate(sample_fonts):
        y = 26 + cell_h * i
        p.setFont(QFont(DEFAULT_FONT, 8))
        p.setPen(QColor(255, 255, 0))
        p.drawText(6, y + 20, fam)
        for j, px in enumerate(sizes):
            p.setFont(make_font(fam, px))
            one_line = int(Qt.AlignmentFlag.AlignVCenter)
            box = QRectF(130 + cell_w * j, y, cell_w - 6, cell_h - 4)
            draw_text(p, box, one_line, SMALL_CAPS_VI, white)
    p.end()
    out_small = data_dir() / "render-small.png"
    r.check("Lưu ảnh chữ hoa hai dấu cỡ nhỏ", small.save(str(out_small)), str(out_small))
    print(
        "== Kết quả:",
        "TẤT CẢ ĐẠT ==" if not r.failed else f"{len(r.failed)} mục lỗi ==",
        flush=True,
    )
    for name in r.failed:
        print(f"   - {name}", flush=True)
    return 0 if not r.failed else 1
