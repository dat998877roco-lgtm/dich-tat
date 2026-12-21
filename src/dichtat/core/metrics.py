"""Chỉ số kiểm thử: tỷ lệ lỗi ký tự (CER) cho OCR, thống kê độ trễ."""

from __future__ import annotations

from collections.abc import Sequence

from dichtat.context.normalize import normalize_text


def edit_distance(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(predicted: str, reference: str) -> float:
    """Character Error Rate sau chuẩn hóa. Độ chính xác = 1 - CER."""
    ref = normalize_text(reference)
    pred = normalize_text(predicted)
    if not ref:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, ref) / len(ref)


def percentile(values: Sequence[float], p: float) -> float:
    """Phân vị p (0-100) bằng nội suy tuyến tính."""
    if not values:
        raise ValueError("Danh sách rỗng")
    if not 0 <= p <= 100:
        raise ValueError("p phải trong [0, 100]")
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)
