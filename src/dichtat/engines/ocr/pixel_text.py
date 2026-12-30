"""Làm mịn chữ pixel trước khi nhận chữ (game kiểu Stardew Valley, Undertale, RPG Maker cũ).

Game pixel vẽ chữ ở cỡ nhỏ rồi phóng 2-6 lần, nên chữ là các ô vuông to cạnh sắc. Model nhận chữ
học từ chữ thường: chữ Hàn pixel phóng to chỉ đọc đúng chừng 4 trên 10 dòng. Làm mờ nhẹ theo cỡ ô
thì đọc đúng 7-8 trên 10 dòng, tiếng Nhật và Trung cũng tăng (vòng 71).

Nhận ra chỗ có chữ pixel: chữ thường có mép chuyển dần qua vài điểm ảnh; chữ phóng to theo ô thì sát
mép màu phẳng hẳn, và khoảng cách giữa hai mép luôn là bội của cỡ ô. Xét từng mảng nhỏ của ảnh, nên
chữ thường nằm cùng màn hình với chữ pixel vẫn giữ nguyên.
"""

from __future__ import annotations

import numpy as np

TILE = 64  # cạnh một mảng (điểm ảnh)
STEP = 24  # màu lệch chừng này trở lên mới là mép chữ, không phải vân nền
MAX_CELL = 6  # ô to nhất
SIGMA = 0.55  # độ mờ tính theo cỡ ô: 0,35-0,8 đều đã đo, 0,55 tốt đều cho cả Nhật, Hàn, Trung
FLAT = 3  # trong lòng một ô màu lệch ít hơn mức này (ảnh chụp màn hình thì lệch đúng bằng 0)
_MIN_EDGES = 150  # ít mép hơn thì không phải chữ
_MIN_SIDE = 0.15
_MAX_TOUCHING = 0.004  # tỉ lệ mép có màu còn đổi tiếp ngay bên cạnh mà vẫn coi là chữ pixel
_REACH = 2 * MAX_CELL  # đếm khoảng cách giữa hai mép tới chừng này
_MAX_ODD = 0.03  # tỉ lệ khoảng cách không phải bội của cỡ ô
_COMMON = 0.1  # khoảng cách chiếm từ chừng này số mép là khoảng cách hay gặp


def _tiles(mask: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Số điểm True của từng mảng, cộng cả 8 mảng xung quanh."""
    padded = np.zeros((rows * TILE, cols * TILE), np.uint8)
    padded[: mask.shape[0], : mask.shape[1]] = mask
    part = padded.reshape(rows, TILE, -1).sum(axis=1, dtype=np.int32)
    part = np.pad(part.reshape(rows, cols, TILE).sum(axis=2), 1)
    part = part[:-2] + part[1:-1] + part[2:]
    return part[:, :-2] + part[:, 1:-1] + part[:, 2:]


def cell_sizes(gray: np.ndarray) -> np.ndarray:
    """Cỡ ô pixel (điểm ảnh, có thể lẻ như 2,5) của từng mảng TILE x TILE; 0 là không có."""
    h, w = gray.shape
    rows, cols = -(-h // TILE), -(-w // TILE)
    g = gray.astype(np.int16)
    steps = [np.abs(np.diff(g, axis=1)), np.abs(np.diff(g, axis=0)).T]
    edges = [d >= STEP for d in steps]
    counts = [_tiles(e if i == 0 else e.T, rows, cols) for i, e in enumerate(edges)]
    total = counts[0] + counts[1]
    # Chữ có cả mép dọc lẫn mép ngang; đường kẻ, khung cửa sổ chỉ có một loại.
    enough = (total >= _MIN_EDGES) & (np.minimum(*counts) >= _MIN_SIDE * total)
    out = np.zeros((rows, cols), np.float32)
    if not enough.any():
        return out
    touching = np.zeros((rows, cols), np.int32)
    for i, (d, e) in enumerate(zip(steps, edges, strict=True)):
        moving = d >= FLAT
        beside = np.zeros_like(e)
        beside[:, :-1] = moving[:, 1:]
        beside[:, 1:] |= moving[:, :-1]
        beside &= e
        touching += _tiles(beside if i == 0 else beside.T, rows, cols)
    enough &= touching <= _MAX_TOUCHING * total
    if not enough.any():  # gần như mọi màn hình thường dừng ở đây
        return out
    gaps = np.zeros((_REACH + 1, rows, cols), np.int32)
    clear = [np.ones_like(e) for e in edges]  # chưa gặp mép nào giữa hai điểm đang xét
    for gap in range(1, _REACH + 1):
        for i, e in enumerate(edges):
            if e.shape[1] <= gap:
                continue
            pair = np.zeros_like(e)
            pair[:, :-gap] = e[:, :-gap] & e[:, gap:] & clear[i][:, :-gap]
            clear[i][:, :-gap] &= ~e[:, gap:]
            gaps[gap] += _tiles(pair if i == 0 else pair.T, rows, cols)
    for r, c in zip(*np.nonzero(enough), strict=True):
        n = gaps[:, r, c]
        common = np.flatnonzero(n >= _COMMON * total[r, c])
        if not common.size or not 2 <= common[0] <= MAX_CELL:
            continue
        k = int(common[0])
        near = n[k : k + 2]  # phóng 2,5 lần thì ô rộng 2 và 3 điểm xen nhau
        cell = k + near[1] / near.sum()
        if near[1] <= _MAX_ODD * near.sum():
            cell = float(k)
        whole = [int(m * cell + d) for m in range(1, _REACH) for d in (0.01, 0.99)]
        odd = n.sum() - n[[m for m in set(whole) if m <= _REACH]].sum()
        if odd <= _MAX_ODD * n.sum():
            out[r, c] = cell
    return out


def soften_pixels(bgr: np.ndarray) -> np.ndarray:
    """Ảnh với các mảng chữ pixel đã làm mịn; không có mảng nào thì trả lại đúng ảnh cũ."""
    if min(bgr.shape[:2]) < 8:
        return bgr
    cells = cell_sizes(bgr[..., 1])
    sizes = np.unique(cells[cells > 0].round())
    if not sizes.size:
        return bgr
    import cv2

    out = bgr.copy()
    for size in sizes:
        here = cells.round() == size
        soft = cv2.GaussianBlur(bgr, (0, 0), SIGMA * float(cells[here].mean()))
        mask = here.repeat(TILE, axis=0).repeat(TILE, axis=1)[: bgr.shape[0], : bgr.shape[1]]
        out[mask] = soft[mask]
    return out
