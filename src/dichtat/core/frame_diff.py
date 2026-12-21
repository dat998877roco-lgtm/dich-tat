"""Phát hiện vùng thay đổi giữa hai khung hình (GT-A).

Chia ảnh thành lưới ô `cell` px, so độ sáng trung bình từng ô (đã thu nhỏ).
Ô có chênh lệch lớn hơn `threshold` được coi là thay đổi. Các ô thay đổi
kề nhau được gộp thành hình chữ nhật, nới thêm `pad` px để không cắt mất chữ.

Chỉ dùng numpy, chạy được trên mọi nền tảng; chi phí ~vài ms cho ảnh 1080p.
"""

from __future__ import annotations

import numpy as np

from dichtat.core.models import Rect


def to_gray(frame: np.ndarray) -> np.ndarray:
    """BGRA/BGR/RGB (H, W, C) hoặc xám (H, W) -> xám float32."""
    if frame.ndim == 2:
        return frame.astype(np.float32)
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError(f"Khung hình không hợp lệ: shape={frame.shape}")
    rgb = frame[:, :, :3].astype(np.float32)
    return rgb.mean(axis=2)


def cell_means(gray: np.ndarray, cell: int) -> np.ndarray:
    h, w = gray.shape
    gh, gw = h // cell, w // cell
    if gh == 0 or gw == 0:
        return gray.mean(keepdims=True).reshape(1, 1)
    cropped = gray[: gh * cell, : gw * cell]
    return cropped.reshape(gh, cell, gw, cell).mean(axis=(1, 3))


def changed_regions(
    prev: np.ndarray | None,
    cur: np.ndarray,
    cell: int = 32,
    threshold: float = 6.0,
    pad: int = 8,
) -> list[Rect]:
    """Trả về danh sách vùng thay đổi. prev=None hoặc khác kích thước -> cả khung."""
    if cell < 4:
        raise ValueError("cell phải >= 4")
    h, w = cur.shape[:2]
    if prev is None or prev.shape[:2] != cur.shape[:2]:
        return [Rect(0, 0, w, h)]

    diff = np.abs(cell_means(to_gray(cur), cell) - cell_means(to_gray(prev), cell))
    mask = diff > threshold
    if not mask.any():
        return []

    rects = _merge_cells(mask)
    out: list[Rect] = []
    for r0, c0, r1, c1 in rects:
        x0 = max(0, c0 * cell - pad)
        y0 = max(0, r0 * cell - pad)
        x1 = min(w, (c1 + 1) * cell + pad)
        y1 = min(h, (r1 + 1) * cell + pad)
        # Ô cuối hàng/cột có thể bị cắt khi kích thước không chia hết cho cell.
        if c1 == mask.shape[1] - 1:
            x1 = w
        if r1 == mask.shape[0] - 1:
            y1 = h
        out.append(Rect(x0, y0, x1 - x0, y1 - y0))
    return merge_overlapping(out)


def _merge_cells(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Gom ô thay đổi liên thông (8 hướng) thành hộp bao (r0, c0, r1, c1)."""
    rows, cols = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    boxes: list[tuple[int, int, int, int]] = []
    for r in range(rows):
        for c in range(cols):
            if not mask[r, c] or seen[r, c]:
                continue
            stack = [(r, c)]
            seen[r, c] = True
            r0 = r1 = r
            c0 = c1 = c
            while stack:
                y, x = stack.pop()
                r0, r1, c0, c1 = min(r0, y), max(r1, y), min(c0, x), max(c1, x)
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < rows and 0 <= nx < cols and mask[ny, nx] and not seen[ny, nx]:
                            seen[ny, nx] = True
                            stack.append((ny, nx))
            boxes.append((r0, c0, r1, c1))
    return boxes


def merge_overlapping(rects: list[Rect]) -> list[Rect]:
    merged = list(rects)
    changed = True
    while changed:
        changed = False
        result: list[Rect] = []
        while merged:
            cur = merged.pop()
            i = 0
            while i < len(merged):
                if cur.intersection(merged[i]) is not None:
                    cur = cur.union(merged.pop(i))
                    changed = True
                else:
                    i += 1
            result.append(cur)
        merged = result
    return sorted(merged, key=lambda r: (r.y, r.x))
