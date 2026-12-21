"""SP-02: đo chụp cửa sổ bằng Windows Graphics Capture và mss.

Cách chạy:
    python tools/spike_capture.py            # liệt kê cửa sổ
    python tools/spike_capture.py --pick 3   # đo cửa sổ số 3, lưu ảnh vào reports/
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _imageio import save_bgra  # noqa: E402

from dichtat.core.metrics import percentile  # noqa: E402
from dichtat.engines.capture.mss_capture import MssRegionCapture  # noqa: E402
from dichtat.engines.capture.wgc import WgcWindowCapture  # noqa: E402
from dichtat.platform.win32 import enable_per_monitor_dpi, list_windows  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pick", type=int)
    ap.add_argument("--frames", type=int, default=60)
    args = ap.parse_args()

    print("DPI per-monitor:", enable_per_monitor_dpi())
    wins = list_windows()
    if args.pick is None:
        for i, w in enumerate(wins):
            print(f"{i:3d}  {w.rect.w}x{w.rect.h}  {w.title[:70]}")
        return 0
    win = wins[args.pick]
    print(f"Cửa sổ: {win.title} hwnd={win.hwnd} rect={win.rect}")
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)

    cap = WgcWindowCapture(win.hwnd, min_interval_ms=0)
    try:
        frame, rect = cap.grab(timeout_s=3)
        save_bgra(frame, out / "capture_wgc.png")
        times, t_prev = [], time.perf_counter()
        for _ in range(args.frames):
            cap.grab()
            now = time.perf_counter()
            times.append((now - t_prev) * 1000)
            t_prev = now
            time.sleep(0.016)
        print(f"WGC: khung {frame.shape[1]}x{frame.shape[0]}, vị trí {rect}, "
              f"grab p50={percentile(times, 50):.1f} ms")
    finally:
        cap.close()

    mss_cap = MssRegionCapture(win.rect)
    try:
        times = []
        for _ in range(args.frames):
            t0 = time.perf_counter()
            frame, _ = mss_cap.grab()
            times.append((time.perf_counter() - t0) * 1000)
        save_bgra(frame, out / "capture_mss.png")
        print(f"mss: grab p50={percentile(times, 50):.1f} ms, p90={percentile(times, 90):.1f} ms")
    finally:
        mss_cap.close()
    print(f"Đã lưu ảnh vào {out}. Mở 2 ảnh để so: cùng nội dung, đúng cửa sổ, không viền đen.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
