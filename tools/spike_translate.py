"""SP-05: đo dịch theo lô bằng Claude trên 20 câu mẫu.

Cách chạy (PowerShell):
    $env:ANTHROPIC_API_KEY = "..."   # hoặc đặt trong biến môi trường hệ thống
    python tools/spike_translate.py --model claude-opus-5-5 --batch 10

Kết quả: in từng bản dịch, độ trễ mỗi lần gọi, số token; ghi CSV vào reports/.
Lần chạy thứ hai cùng model nên thấy cache_read > 0 (prompt caching hoạt động).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

from dichtat.core.metrics import percentile
from dichtat.core.models import ContentKind, Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.claude import DEFAULT_MODEL, ClaudeTranslator

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=str(ROOT / "samples" / "dialogues.json"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--batch", type=int, default=10)
    args = ap.parse_args()

    data = json.loads(Path(args.samples).read_text(encoding="utf-8"))
    ctx = TranslationContext(
        profile_name=data.get("profile", "default"),
        content_hint=data.get("content_hint", ""),
        glossary=data.get("glossary", {}),
    )
    segments = [
        Segment(i, 1, s["text"], ContentKind(s.get("kind", "unknown")))
        for i, s in enumerate(data["segments"], start=1)
    ]
    tr = ClaudeTranslator(model=args.model, effort=args.effort)

    rows, latencies = [], []
    for start in range(0, len(segments), args.batch):
        batch = segments[start : start + args.batch]
        t0 = time.perf_counter()
        try:
            out = tr.translate(batch, ctx)
        except TranslationError as e:
            print(f"LỖI: {e}", file=sys.stderr)
            return 1
        ms = (time.perf_counter() - t0) * 1000
        latencies.append(ms)
        print(f"\nLô {start // args.batch + 1}: {ms:.0f} ms, token {tr.last_usage}")
        for seg in batch:
            vi = out.get(seg.region_id, "<THIẾU>")
            print(f"  [{seg.kind.value}] {seg.text}\n    -> {vi}")
            rows.append([seg.region_id, seg.kind.value, seg.text, vi, f"{ms:.0f}"])

    glossary_ok = sum(
        1 for r in rows for src, dst in ctx.glossary.items() if src.lower() in r[2].lower()
        and dst.lower() in r[3].lower()
    )
    glossary_total = sum(
        1 for r in rows for src in ctx.glossary if src.lower() in r[2].lower()
    )
    print(f"\nĐộ trễ mỗi lô: p50={percentile(latencies, 50):.0f} ms, "
          f"p90={percentile(latencies, 90):.0f} ms")
    print(f"Thuật ngữ đúng từ điển: {glossary_ok}/{glossary_total} (đếm tự động, cần xem lại tay)")

    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    path = out_dir / f"translate_{args.model}_{int(time.time())}.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "kind", "source", "vi", "batch_ms"])
        w.writerows(rows)
    print(f"Đã ghi {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
