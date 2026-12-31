"""Chạy lại khung hình của một vết qua đúng bộ quét của app, với bản dịch giả, rồi đo lại.

Mục đích: sửa lỗi chữ dịch nhảy/chớp rồi đo trước và sau trên CÙNG chuỗi khung hình game
thật, không tốn lượt Gemini. Dùng đúng WindowScanner, ScreenPipeline, RegionTracker của
app; chỉ thay ảnh chụp bằng ảnh đã lưu, đồng hồ bằng giờ trong vết, và model bằng bản dịch
giả có độ trễ (trong lúc "chờ model" các khung hình sau vẫn được quét như app thật).

Dùng:
    python tools/replay_trace.py <thư mục vết> --out <thư mục ra> [--ocr windows|rapid]
        [--lang en] [--latency 1.5] [--gate 4] [--images 0] [--limit N]

Kết quả: <thư mục ra>/trace.jsonl (đo bằng tools/trace_report.py) và, nếu --images N > 0,
ảnh ghép chữ dịch giả lên khung hình mỗi N lần vẽ.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from dichtat.app.trace import WindowTrace, compose_overlay  # noqa: E402
from dichtat.app.window_mode import AdaptiveOcr, WindowScanner  # noqa: E402
from dichtat.context.profiles import default_profile  # noqa: E402
from dichtat.core.models import Rect  # noqa: E402
from dichtat.core.pipeline import ScreenPipeline  # noqa: E402
from dichtat.core.service import TranslationService  # noqa: E402
from dichtat.storage.db import Database  # noqa: E402


@dataclass(frozen=True)
class Frame:
    t: float
    origin: Rect
    path: Path


def load_frames(folder: Path) -> list[Frame]:
    frames = []
    with (folder / "trace.jsonl").open(encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if e.get("ev") == "scan" and e.get("frame"):
                frames.append(Frame(e["t"], Rect(*e["origin"]), folder / e["frame"]))
    return frames


def load_bgra(path: Path) -> np.ndarray:
    from PIL import Image

    rgb = np.asarray(Image.open(path).convert("RGB"))
    out = np.empty((*rgb.shape[:2], 4), dtype=np.uint8)
    out[:, :, :3] = rgb[:, :, ::-1]
    out[:, :, 3] = 255
    return out


class _Api:
    """Cửa sổ giả: luôn còn, luôn được chọn."""

    def foreground_window(self) -> int:
        return 1

    def is_own(self, hwnd: int) -> bool:  # noqa: ARG002
        return False

    def alive(self, hwnd: int) -> bool:  # noqa: ARG002
        return True

    def is_foreground(self, hwnd: int) -> bool:  # noqa: ARG002
        return True

    def rect(self, hwnd: int) -> Rect | None:  # noqa: ARG002
        return None

    def title(self, hwnd: int) -> str:  # noqa: ARG002
        return "replay"

    def exe_name(self, hwnd: int) -> str:  # noqa: ARG002
        return "replay.exe"


class Replay:
    def __init__(self, frames: list[Frame], engine, args: argparse.Namespace) -> None:  # noqa: ANN001
        self.frames = frames
        self.i = 0
        self.now = frames[0].t
        self.args = args
        self.cur: np.ndarray | None = None
        self.last_rect: Rect | None = None
        self.scanner = WindowScanner(
            ocr_factory=lambda lang: engine,  # noqa: ARG005
            translator_factory=lambda name: self,  # noqa: ARG005
            db_factory=lambda: Database(":memory:"),
            window_api=_Api(),
            min_call_s=args.gate,
            clock=lambda: self.now,
        )
        args.out.mkdir(parents=True, exist_ok=True)
        self.trace = WindowTrace(args.out, max_frames=0, paint_every_s=0.0, clock=lambda: self.now)
        self.scanner.trace = self.trace
        self.pipeline = ScreenPipeline(
            AdaptiveOcr(engine), tracker=self.scanner._tracker, ocr_lang=args.lang
        )
        # Đồng hồ của vết, như WindowScanner: phụ đề chạy chữ, vùng phụ đề tính giây theo nó.
        self.pipeline.clock = lambda: self.now
        self.pipeline.follow_moves = args.follow
        self.wake = threading.Event()
        self.paints = 0
        self._overlay = None
        self.calls = 0

    # ----- bộ dịch giả (Translator) -----
    @property
    def model_id(self) -> str:
        return "replay"

    def translate(self, segments, ctx) -> dict[int, str]:  # noqa: ANN001, ARG002
        """Trong lúc chờ model, các khung hình tới hạn vẫn được quét (như hai luồng của app)."""
        self.calls += 1
        self.scan_until(self.now + self.args.latency)
        return {s.region_id: f"[vi] {s.text}" for s in segments}

    # ----- chạy -----
    def grab(self, rect: Rect) -> tuple[np.ndarray, Rect]:
        return self.cur, rect

    def close(self) -> None:
        pass

    def scan_until(self, t_end: float) -> None:
        while self.i < len(self.frames) and self.frames[self.i].t <= t_end:
            fr = self.frames[self.i]
            self.i += 1
            self.now = fr.t
            self.cur = load_bgra(fr.path)
            if self.args.quick and self.last_rect == fr.origin:
                # App thật xem nhanh (không OCR) giữa các lần quét đầy đủ và xoá ngay chữ đã mất;
                # thiếu bước này thì vùng không bị quét lại nằm lâu hơn thực tế (laptop 24/12).
                self.scanner._quick_once(self.pipeline, self, 0, fr.origin, self.wake)
            self.scanner._scan_once(self.pipeline, self, 0, fr.origin, self.last_rect, self.wake)
            self.last_rect = fr.origin
            self.paint(fr.origin)

    def paint(self, origin: Rect) -> None:
        views = self.scanner.snapshot()
        items = [
            [v.rect.x - origin.x, v.rect.y - origin.y, v.rect.w, v.rect.h, v.text] for v in views
        ]
        if not self.trace.paint_changed(items):
            return
        self.paints += 1
        composite = None
        if self.args.images and self.paints % self.args.images == 0:
            composite = self.render(views, origin)
        self.trace.paint(items, composite)

    def render(self, views, origin: Rect) -> np.ndarray:  # noqa: ANN001
        from dichtat.app.overlay_items import items_for_regions
        from dichtat.render.overlay import OverlayWindow
        from dichtat.render.screens import ScreenMap

        if self._overlay is None:
            self._overlay = OverlayWindow()
            if self.args.bold:
                self._overlay.set_font(self._overlay.font().family(), bold=True)
        screen = ScreenMap("replay", origin, origin, "estimate")
        self._overlay.resize(origin.w, origin.h)
        self._overlay.set_items(items_for_regions(views, screen))
        image = self._overlay.grab().toImage()
        return compose_overlay(self.cur, origin, image, screen, self._overlay.width())

    def run(self) -> None:
        ctx = default_profile().context(self.args.lang)
        service = TranslationService(self, Database(":memory:"), batch_size=40)
        stop = threading.Event()
        while self.i < len(self.frames):
            self.scan_until(self.now)
            self.scanner._translate_step(service, ctx, stop)
            if self.i < len(self.frames):
                self.now = max(self.now, self.frames[self.i].t)
        self.trace.close()


def make_engine(name: str, lang: str):  # noqa: ANN201
    if name == "windows":
        from dichtat.engines.ocr.windows_ocr import WindowsOcr

        return WindowsOcr(lang)
    from dichtat.engines.ocr.rapid_ocr import RapidOcr

    return RapidOcr(lang)


def main(argv: list[str] | None = None) -> int:
    # Bảng mã mặc định của PowerShell (cp1252) không in được tiếng Việt.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ocr", choices=("windows", "rapid"), default=None)
    ap.add_argument("--lang", default="en")
    ap.add_argument("--latency", type=float, default=1.5)
    ap.add_argument("--gate", type=float, default=4.0)
    ap.add_argument("--images", type=int, default=0)
    ap.add_argument("--bold", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--follow", action="store_true", help="dời bản dịch theo chữ (follow_moves, mặc định tắt)"
    )
    ap.add_argument(
        "--no-quick",
        dest="quick",
        action="store_false",
        help="không xem nhanh trước mỗi lần quét (để so với số đo cũ trước 24/12 tối)",
    )
    args = ap.parse_args(argv)
    if args.ocr is None:
        args.ocr = "windows" if sys.platform == "win32" else "rapid"
    frames = load_frames(args.trace)
    if args.limit:
        frames = frames[: args.limit]
    if not frames:
        print("Vết không có khung hình nào")
        return 1
    if args.images:
        from PySide6.QtWidgets import QApplication

        _app = QApplication.instance() or QApplication([])  # noqa: F841
    t0 = time.perf_counter()
    replay = Replay(frames, make_engine(args.ocr, args.lang), args)
    replay.run()
    print(
        f"Đã chạy lại {len(frames)} khung hình bằng OCR {args.ocr} trong "
        f"{time.perf_counter() - t0:.0f} s, {replay.calls} lượt dịch giả -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
