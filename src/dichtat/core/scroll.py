"""Nhận ra trang vừa cuộn dọc bao nhiêu điểm ảnh, để dời bản dịch theo chữ ngay lập tức.

Đọc truyện trên web: mỗi lần cuộn, chữ chạy lên vài trăm điểm ảnh. Không biết là cuộn thì
mọi vùng chữ cũ coi như biến mất (xoá bản dịch, OCR lại cả trang, chớp một nhịp). Biết đoạn
cuộn thì chỉ cần dời khung bản dịch theo và đọc phần chữ mới lộ ra ở mép.

Cách làm (viết riêng cho Dịch Tất): mỗi khung hình thu về "hồ sơ hàng" = độ sáng trung bình
từng hàng trong vài dải dọc, lấy hiệu giữa hai hàng liền nhau (bỏ được độ sáng nền). So hai
hồ sơ ở mọi độ lệch có thể, độ lệch nào khớp rõ hơn hẳn đứng yên thì đó là đoạn cuộn. Thanh
đầu trang đứng yên, quảng cáo động chỉ chiếm một phần hàng hoặc một dải nên không làm lệch
kết quả; không khớp rõ ràng thì trả None (không phải cuộn: chuyển trang, mở menu...).
"""

from __future__ import annotations

import numpy as np

BANDS = 8  # số dải dọc; lấy trung vị giữa các dải để quảng cáo động một bên không làm lệch
STEP = 2  # thu nhỏ khung hình chừng này lần mỗi chiều trước khi tính (nhanh, đủ chính xác)


def gray_small(frame: np.ndarray, step: int = STEP) -> np.ndarray:
    """Ảnh xám thu nhỏ (float32) của khung BGRA/BGR/xám."""
    small = frame[::step, ::step]
    if small.ndim == 3:
        return small[:, :, :3].mean(axis=2, dtype=np.float32)
    return small.astype(np.float32)


def row_profile(gray: np.ndarray, bands: int = BANDS) -> np.ndarray:
    """(H-1, bands): độ sáng trung bình từng hàng trong mỗi dải, lấy hiệu theo hàng."""
    h, w = gray.shape
    bands = max(1, min(bands, w))
    edges = np.linspace(0, w, bands + 1).astype(int)
    cols = [gray[:, edges[i] : edges[i + 1]].mean(axis=1) for i in range(bands)]
    return np.diff(np.stack(cols, axis=1), axis=0)


def _error(a: np.ndarray, b: np.ndarray, d: int) -> float:
    """Sai khác khi khung sau (b) là khung trước (a) chạy lên d hàng."""
    if d >= 0:
        x, y = a[d:], b[: b.shape[0] - d]
    else:
        x, y = a[:d], b[-d:]
    if x.shape[0] == 0:
        return float("inf")
    return float(np.median(np.abs(x - y).mean(axis=0)))


def estimate_scroll(
    prev: np.ndarray,
    cur: np.ndarray,
    max_frac: float = 0.45,
    still: float = 0.15,
    gain: float = 0.35,
) -> int | None:
    """Đoạn cuộn từ `prev` sang `cur` (ảnh xám cùng cỡ, đơn vị hàng của ảnh đó).

    Trả về d > 0 khi chữ chạy LÊN d hàng (cuộn xuống), d < 0 khi chữ chạy xuống, 0 khi gần
    như đứng yên, None khi không phải cuộn (hoặc cuộn quá `max_frac` chiều cao).
    `gain`: độ lệch tốt nhất phải có sai khác dưới chừng ấy lần sai khác lúc đứng yên.
    """
    if prev.shape != cur.shape or prev.shape[0] < 8:
        return None
    a, b = row_profile(prev), row_profile(cur)
    base = _error(a, b, 0)
    if base < still:
        return 0
    limit = int(a.shape[0] * max_frac)
    # Dò từng hàng: chỗ khớp của dòng chữ rất hẹp, dò thưa là trượt mất.
    errs = {d: _error(a, b, d) for d in range(-limit, limit + 1) if d != 0}
    if not errs:
        return None
    best = min(errs, key=errs.__getitem__)
    if errs[best] >= base * gain:
        return None
    return best
