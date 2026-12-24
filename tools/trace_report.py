"""Đo độ ổn định của chữ dịch từ một vết dịch cả cửa sổ (trace.jsonl, xem app/trace.py).

Dùng:
    python tools/trace_report.py <thư mục vết hoặc trace.jsonl> [--from GIÂY] [--to GIÂY] [--json]

Đo trên các lần vẽ (thứ người chơi thấy) và các lần quét:
- chữ dịch hiện ra / biến mất / chớp (biến mất rồi hiện lại ở cùng chỗ trong 3 giây),
- khung chữ dịch xê dịch quá 2 px, chữ dịch đổi nội dung tại chỗ,
- vùng chữ mới, đổi chữ (version tăng), bị xoá; bản dịch về trễ bị bỏ vì chữ đã đổi.
Màn hình đứng yên thì lý tưởng mọi con số chớp, xê dịch, đổi chữ đều bằng 0.
"""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

MOVE_PX = 2
BLINK_S = 3.0


def load(path: Path) -> list[dict]:
    if path.is_dir():
        path = path / "trace.jsonl"
    events = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                events.append(json.loads(line))
    return events


def iou(a: list, b: list) -> float:
    ax, ay, aw, ah = a[:4]
    bx, by, bw, bh = b[:4]
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match(prev: list, cur: list, iou_min: float = 0.3) -> tuple[list, list, list]:
    """Ghép khung chữ của hai lần vẽ theo độ chồng. Trả về (cặp, mất đi, mới hiện)."""
    pairs = sorted(
        ((iou(p, c), i, j) for i, p in enumerate(prev) for j, c in enumerate(cur)),
        reverse=True,
    )
    used_p: set[int] = set()
    used_c: set[int] = set()
    out = []
    for score, i, j in pairs:
        if score < iou_min:
            break
        if i in used_p or j in used_c:
            continue
        used_p.add(i)
        used_c.add(j)
        out.append((prev[i], cur[j]))
    gone = [p for i, p in enumerate(prev) if i not in used_p]
    new = [c for j, c in enumerate(cur) if j not in used_c]
    return out, gone, new


def moved(a: list, b: list, px: int = MOVE_PX) -> bool:
    return any(abs(a[k] - b[k]) > px for k in range(4))


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def report(events: list[dict], t_from: float | None = None, t_to: float | None = None) -> dict:
    scans = [e for e in events if e["ev"] == "scan"]
    if not scans:
        return {"error": "Vết không có lần quét nào"}
    t0 = scans[0]["t"]
    lo = t0 + (t_from or 0.0)
    hi = t0 + t_to if t_to is not None else float("inf")
    events = [e for e in events if lo <= e["t"] <= hi]
    scans = [e for e in events if e["ev"] == "scan"]
    paints = [e for e in events if e["ev"] == "paint"]
    trs = [e for e in events if e["ev"] == "tr"]
    if not scans:
        return {"error": "Không có lần quét nào trong khoảng thời gian đã chọn"}
    duration = max(1e-6, scans[-1]["t"] - scans[0]["t"])
    minutes = duration / 60

    # ----- quét -----
    ocr_scans = [s for s in scans if s["areas"]]
    fracs = []
    for s in ocr_scans:
        _, _, w, h = s["origin"]
        if w and h:
            fracs.append(min(1.0, sum(a[2] * a[3] for a in s["areas"]) / (w * h)))
    known: dict[int, tuple[int, str, list]] = {}
    new_regions = bumps = removed = rect_jumps = 0
    bump_pairs: list[tuple[str, str, float]] = []
    for s in scans:
        for rid in s["rm"]:
            if known.pop(rid, None) is not None:
                removed += 1
        for rid, ver, x, y, w, h, _done, text in s["regions"]:
            rect = [x, y, w, h]
            old = known.get(rid)
            if old is None:
                new_regions += 1
            elif ver != old[0]:
                bumps += 1
                bump_pairs.append((old[1] or "", text or "", similarity(old[1] or "", text or "")))
            elif moved(old[2], rect):
                rect_jumps += 1
            known[rid] = (ver, text, rect)
    last = scans[-1]["regions"]
    untranslated = [r[7] for r in last if not r[6] and sum(ch.isalpha() for ch in r[7] or "") >= 2]

    # ----- dịch -----
    calls = [e for e in trs if not e["cache"]]
    sent = sum(len(e["sent"]) for e in calls)
    got = sum(len(e["got"]) for e in calls)
    accepted = sum(1 for e in calls for g in e["got"] if g[3])
    cache_hits = sum(1 for e in trs if e["cache"] for g in e["got"] if g[3])
    errors = [e["msg"] for e in events if e["ev"] == "error"]

    # ----- vẽ (thứ người chơi thấy) -----
    appear = vanish = text_change = move = blink = 0
    vanished: list[tuple[float, list]] = []
    sizes = []
    for prev, cur in zip(paints, paints[1:], strict=False):
        pairs, gone, new = match(prev["items"], cur["items"])
        for a, b in pairs:
            if a[4] != b[4]:
                text_change += 1
            elif moved(a, b):
                move += 1
        vanish += len(gone)
        vanished.extend((cur["t"], g) for g in gone)
        vanished = [(t, g) for t, g in vanished if cur["t"] - t <= BLINK_S]
        for item in new:
            # chớp = cùng chữ dịch biến mất rồi hiện lại đúng chỗ (chữ khác là thay cảnh)
            hit = next((v for v in vanished if iou(v[1], item) >= 0.3 and v[1][4] == item[4]), None)
            if hit is not None:
                blink += 1
                vanished.remove(hit)
            else:
                appear += 1
        sizes.append(len(cur["items"]))

    def per_min(n: int) -> float:
        return round(n / minutes, 1)

    return {
        "duration_s": round(duration, 1),
        "scans": len(scans),
        "scans_with_ocr": len(ocr_scans),
        "ocr_area_mean_pct": round(100 * sum(fracs) / len(fracs), 1) if fracs else 0.0,
        "regions_new": new_regions,
        "text_changes": bumps,
        "text_changes_per_min": per_min(bumps),
        "regions_removed": removed,
        "rect_jumps_same_text": rect_jumps,
        "model_calls": len(calls),
        "segments_sent": sent,
        "results_returned": got,
        "results_used": accepted,
        "results_stale_or_missing": sent - accepted,
        "cache_hits_used": cache_hits,
        "errors": errors[:10],
        "paints": len(paints),
        "items_mean": round(sum(sizes) / len(sizes), 1) if sizes else 0.0,
        "appear": appear,
        "vanish": vanish,
        "blink": blink,
        "blink_per_min": per_min(blink),
        "move": move,
        "move_per_min": per_min(move),
        "text_swap": text_change,
        "text_swap_per_min": per_min(text_change),
        "untranslated_at_end": untranslated[:20],
        "small_text_changes": [
            (a, b, round(r, 2)) for a, b, r in bump_pairs if r >= 0.6 and a != b
        ][:25],
        "big_text_changes": [(a, b, round(r, 2)) for a, b, r in bump_pairs if r < 0.6][:15],
    }


def print_report(rep: dict) -> None:
    if "error" in rep:
        print(rep["error"])
        return
    print(
        f"Thời lượng {rep['duration_s']} s, {rep['scans']} lần quét, "
        f"{rep['scans_with_ocr']} lần có OCR, trung bình OCR {rep['ocr_area_mean_pct']}% khung"
    )
    print(
        f"Vùng chữ: {rep['regions_new']} mới, {rep['text_changes']} lần đổi chữ "
        f"({rep['text_changes_per_min']}/phút), {rep['regions_removed']} bị xoá, "
        f"{rep['rect_jumps_same_text']} lần khung xê dịch khi chữ không đổi"
    )
    print(
        f"Model: {rep['model_calls']} lượt, gửi {rep['segments_sent']} đoạn, trả về "
        f"{rep['results_returned']}, dùng được {rep['results_used']}, bỏ/thiếu "
        f"{rep['results_stale_or_missing']}; từ bộ nhớ dịch {rep['cache_hits_used']}"
    )
    print(f"Lần vẽ: {rep['paints']}, trung bình {rep['items_mean']} khung chữ dịch")
    print(
        f"  chớp {rep['blink']} ({rep['blink_per_min']}/phút), xê dịch {rep['move']} "
        f"({rep['move_per_min']}/phút), đổi chữ tại chỗ {rep['text_swap']} "
        f"({rep['text_swap_per_min']}/phút), hiện mới {rep['appear']}, mất {rep['vanish']}"
    )
    if rep["errors"]:
        print("Lỗi:", *rep["errors"], sep="\n  ")
    if rep["untranslated_at_end"]:
        print("Chưa dịch ở lần quét cuối:", *rep["untranslated_at_end"], sep="\n  ")
    if rep["small_text_changes"]:
        print("Đổi chữ nhỏ (thường là OCR đọc lệch):")
        for a, b, r in rep["small_text_changes"]:
            print(f"  {r}: {a!r} -> {b!r}")
    if rep["big_text_changes"]:
        print("Đổi chữ lớn:")
        for a, b, r in rep["big_text_changes"]:
            print(f"  {r}: {a!r} -> {b!r}")


def main(argv: list[str] | None = None) -> int:
    # Bảng mã mặc định của PowerShell (cp1252) không in được tiếng Việt.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("trace", type=Path)
    ap.add_argument("--from", dest="t_from", type=float, default=None)
    ap.add_argument("--to", dest="t_to", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    rep = report(load(args.trace), args.t_from, args.t_to)
    if args.json:
        print(json.dumps(rep, ensure_ascii=False, indent=1))
    else:
        print_report(rep)
    return 0 if "error" not in rep else 1


if __name__ == "__main__":
    sys.exit(main())
