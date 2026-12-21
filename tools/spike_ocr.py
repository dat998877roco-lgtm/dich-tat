"""SP-03: đo độ trễ và độ chính xác của Windows OCR trên bộ ảnh mẫu.

Chuẩn bị thư mục ảnh, ví dụ samples/ocr/en/*.png. Ảnh nào có file đáp án cùng tên
(.txt, UTF-8, toàn bộ chữ trong ảnh theo thứ tự đọc) thì được tính CER.

Cách chạy:
    python tools/spike_ocr.py samples/ocr/en --lang en
    python tools/spike_ocr.py samples/ocr/ja --lang ja

Thiếu gói ngôn ngữ OCR thì script in lệnh PowerShell để cài.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _imageio import load_bgra  # noqa: E402

from dichtat.core.grouping import group_lines  # noqa: E402
from dichtat.core.metrics import cer, percentile  # noqa: E402
from dichtat.engines.ocr.windows_ocr import WindowsOcr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()

    images = sorted(p for p in Path(args.folder).iterdir() if p.suffix.lower() in {".png", ".jpg"})
    if not images:
        print("Không có ảnh .png/.jpg trong thư mục")
        return 1
    print("Ngôn ngữ OCR có trên máy:", WindowsOcr.available_languages())
    try:
        ocr = WindowsOcr(args.lang)
    except RuntimeError as e:
        print(e)
        return 1

    frames = [(p, load_bgra(p)) for p in images]
    for _, f in frames[: args.warmup]:
        ocr.recognize(f)

    latencies, cers = [], []
    for path, frame in frames:
        t0 = time.perf_counter()
        lines = ocr.recognize(frame)
        ms = (time.perf_counter() - t0) * 1000
        latencies.append(ms)
        text = "\n".join(b.text for b in group_lines(lines, lang=args.lang))
        gt = path.with_suffix(".txt")
        score = ""
        if gt.exists():
            c = cer(text.replace("\n", " "), gt.read_text(encoding="utf-8").replace("\n", " "))
            cers.append(c)
            score = f" CER={c:.3f}"
        h, w = frame.shape[:2]
        print(f"{path.name} ({w}x{h}): {ms:.0f} ms, {len(lines)} dòng{score}")

    p50, p90 = percentile(latencies, 50), percentile(latencies, 90)
    print(f"\nĐộ trễ: p50={p50:.0f} ms, p90={p90:.0f} ms")
    if cers:
        avg = sum(cers) / len(cers)
        print(f"CER trung bình {avg:.3f} -> độ chính xác ký tự {(1 - avg) * 100:.1f}% "
              f"trên {len(cers)} ảnh có đáp án")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
