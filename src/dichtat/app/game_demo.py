"""Game Translator bản thử (nền cho S4): tự quét cửa sổ game, dịch, vẽ overlay.

CHƯA CHẠY THỬ TRÊN WINDOWS. Dùng để kiểm tra cổng G0 sau khi các spike đạt.

Cách chạy (PowerShell, trong thư mục dự án):
    python -m dichtat.app.game_demo --list
    python -m dichtat.app.game_demo --pick 3 --lang en --translator mock
    python -m dichtat.app.game_demo --window "Tên game" --lang ja --translator claude

Dừng: Ctrl+C trong cửa sổ PowerShell.

Luồng chạy:
- Luồng quét: chụp cửa sổ -> pipeline.scan() mỗi `interval_ms`.
- Luồng dịch (1 worker): pipeline.translate() -> chỉ nhận kết quả còn đúng version.
- Luồng UI (Qt): vẽ overlay; nhận cập nhật qua signal nên an toàn luồng.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication

from dichtat.core.models import Rect, Segment, TranslationContext
from dichtat.core.pipeline import ScreenPipeline
from dichtat.core.service import TranslationService
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.platform.win32 import enable_per_monitor_dpi, list_windows, window_rect
from dichtat.render.coords import ScreenInfo, physical_to_logical
from dichtat.render.overlay import DisplayMode, OverlayItem, OverlayWindow
from dichtat.render.style import border_color, text_color_for
from dichtat.storage.db import Database

log = logging.getLogger("dichtat.game")
DATA_DIR = Path.home() / ".dichtat"


class _Bridge(QObject):
    geometry = Signal(int, int, int, int)


def _screens(app: QApplication) -> list[ScreenInfo]:
    out = []
    for s in app.screens():
        g = s.geometry()
        out.append(ScreenInfo(g.x(), g.y(), g.width(), g.height(), s.devicePixelRatio()))
    return out


def _make_translator(args: argparse.Namespace) -> Translator:
    if args.translator == "mock":
        from dichtat.engines.translate.mock import MockTranslator

        return MockTranslator()
    from dichtat.engines.translate.claude import ClaudeTranslator

    return ClaudeTranslator(model=args.model, effort=args.effort)


class GameTranslator:
    def __init__(self, app: QApplication, hwnd: int, args: argparse.Namespace) -> None:
        from dichtat.engines.capture.wgc import WgcWindowCapture
        from dichtat.engines.ocr.windows_ocr import WindowsOcr

        self._app = app
        self._hwnd = hwnd
        self._interval = args.interval_ms / 1000
        self._screens = _screens(app)
        glossary = {}
        if args.glossary:
            glossary = json.loads(Path(args.glossary).read_text(encoding="utf-8"))
        self._ctx = TranslationContext(
            source_lang=args.lang,
            profile_name=args.profile,
            content_hint=args.hint,
            glossary=glossary,
            glossary_version=args.glossary_version,
        )
        self._recent: deque[str] = deque(maxlen=10)
        self._ctx_lock = threading.Lock()

        DATA_DIR.mkdir(parents=True, exist_ok=True)
        db = Database(DATA_DIR / "dichtat.sqlite3")
        self._capture = WgcWindowCapture(hwnd, min_interval_ms=args.interval_ms)
        # WindowsOcr giữ event loop riêng: tạo và dùng trong luồng quét.
        self._ocr_factory = lambda: WindowsOcr(args.lang)
        self._service = TranslationService(_make_translator(args), db)
        self._pipeline: ScreenPipeline | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="translate")
        self._stop = threading.Event()
        self._latest: tuple[np.ndarray, Rect] | None = None
        self._latest_lock = threading.Lock()

        self.overlay = OverlayWindow(mode=DisplayMode(args.mode))
        self._bridge = _Bridge()
        self._bridge.geometry.connect(self._move_overlay)
        self._origin: Rect | None = None

    # ----- vòng quét -----
    def start(self) -> None:
        self._sync_geometry(window_rect(self._hwnd))
        self.overlay.show()
        threading.Thread(target=self._scan_loop, name="scan", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._capture.close()
        self.overlay.clear()
        self.overlay.hide()

    def _scan_loop(self) -> None:
        self._pipeline = ScreenPipeline(self._ocr_factory(), self._service)
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                frame, origin = self._capture.grab()
            except (RuntimeError, TimeoutError) as e:
                log.warning("Dừng quét: %s", e)
                break
            if origin != self._origin:
                self._sync_geometry(origin)
            with self._latest_lock:
                self._latest = (frame, origin)
            res = self._pipeline.scan(frame, origin)
            if res.segments:
                log.info("Vùng mới/đổi: %d, thời gian %s", len(res.segments), res.timings_ms)
                self._executor.submit(self._translate_job, res.segments)
            if res.removed:
                self._render()
            self._stop.wait(max(0.0, self._interval - (time.perf_counter() - t0)))

    def _translate_job(self, segments: list[Segment]) -> None:
        assert self._pipeline is not None
        with self._ctx_lock:
            self._ctx.recent_lines = list(self._recent)
            ctx = self._ctx
        t0 = time.perf_counter()
        try:
            accepted = self._pipeline.translate(segments, ctx)
        except TranslationError as e:
            log.error("Lỗi dịch: %s", e)
            return
        with self._ctx_lock:
            for seg in segments:
                self._recent.append(seg.text)
        log.info(
            "Dịch %d/%d đoạn trong %.0f ms",
            len(accepted),
            len(segments),
            (time.perf_counter() - t0) * 1000,
        )
        self._render()

    # ----- vẽ -----
    def _sync_geometry(self, origin: Rect) -> None:
        self._origin = origin
        lr = physical_to_logical(origin, self._screens)
        self._bridge.geometry.emit(int(lr.x), int(lr.y), int(round(lr.w)), int(round(lr.h)))

    def _move_overlay(self, x: int, y: int, w: int, h: int) -> None:
        self.overlay.setGeometry(x, y, w, h)

    def _render(self) -> None:
        assert self._pipeline is not None
        with self._latest_lock:
            latest = self._latest
        if latest is None or self._origin is None:
            return
        frame, origin = latest
        base = physical_to_logical(origin, self._screens)
        items: list[OverlayItem] = []
        for region in self._pipeline.tracker.regions():
            if not region.translated_text or region.needs_translation:
                continue
            lr = physical_to_logical(region.rect, self._screens)
            local = region.rect.offset(-origin.x, -origin.y)
            bg = border_color(frame, local)
            items.append(
                OverlayItem(
                    lr.x - base.x,
                    lr.y - base.y,
                    lr.w,
                    lr.h,
                    region.translated_text,
                    bg=bg,
                    fg=text_color_for(bg),
                )
            )
        self.overlay.items_changed.emit(items)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dịch Tất - Game Translator bản thử")
    ap.add_argument("--list", action="store_true", help="liệt kê cửa sổ rồi thoát")
    ap.add_argument("--pick", type=int, help="số thứ tự cửa sổ trong --list")
    ap.add_argument("--window", help="một phần tiêu đề cửa sổ game")
    ap.add_argument("--lang", default="en", help="ngôn ngữ nguồn: en, zh, ja, ko")
    ap.add_argument("--translator", choices=["mock", "claude"], default="mock")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--mode", choices=["replace", "bilingual"], default="replace")
    ap.add_argument("--interval-ms", type=int, default=300)
    ap.add_argument("--profile", default="default")
    ap.add_argument("--hint", default="", help="mô tả game, ví dụ 'game nhập vai kiếm hiệp'")
    ap.add_argument("--glossary", help="file JSON {thuật ngữ: bản dịch}")
    ap.add_argument("--glossary-version", type=int, default=1)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(threadName)s %(message)s")

    enable_per_monitor_dpi()
    wins = list_windows()
    if args.list or (args.pick is None and not args.window):
        for i, w in enumerate(wins):
            print(f"{i:3d}  {w.rect.w}x{w.rect.h}  {w.title[:70]}")
        return 0
    if args.pick is not None:
        if not 0 <= args.pick < len(wins):
            print("Số thứ tự cửa sổ không hợp lệ")
            return 2
        target = wins[args.pick]
    else:
        matches = [w for w in wins if args.window.lower() in w.title.lower()]
        if len(matches) != 1:
            print(f"Tìm thấy {len(matches)} cửa sổ khớp '{args.window}'. Dùng --list và --pick.")
            return 2
        target = matches[0]
    print(f"Dịch cửa sổ: {target.title}")

    app = QApplication(sys.argv[:1])
    gt = GameTranslator(app, target.hwnd, args)
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    keepalive = QTimer()  # cho Python xử lý Ctrl+C trong vòng lặp Qt
    keepalive.start(200)
    keepalive.timeout.connect(lambda: None)
    gt.start()
    code = app.exec()
    gt.stop()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
