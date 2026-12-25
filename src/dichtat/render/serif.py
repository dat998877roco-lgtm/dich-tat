"""Chữ gốc có chân (Times, Mincho, Myeongjo, Tống thể) hay không chân, để bản dịch vẽ cùng kiểu.

Đo tay bề dày nét ngang so với nét dọc không tách được hai loại, nên dùng một mạng rất nhỏ (30 KB,
serif.onnx) xem dải nét chữ đã đưa về cùng cỡ. Mạng tự luyện trên chữ dựng từ phông mở, xem
serif.NGUON.txt. Ý tưởng vẽ bản dịch theo kiểu phông của game: NKC_Galgame_Translator (MIT).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from dichtat.core.models import Rect
from dichtat.render.style import _ink_share

log = logging.getLogger(__name__)

MODEL = Path(__file__).with_name("serif.onnx")
# Điểm của một nhãn: dương là có chân. Chỉ đổi phông khi điểm giữa của cả nhóm vượt mức này, vì
# vẽ nhầm phông có chân lên menu không chân khó coi hơn là giữ phông thường.
SERIF_SCORE = 1.5
_EM = 28  # cỡ chữ sau khi đưa về cùng cỡ
_HEIGHT = 40
_WIDTH = 448  # chữ dài: đủ từng này điểm ảnh để nhận ra kiểu phông
_MAX_LINES = 2
# Chữ trên nền trơn, nền loang màu: gần như luôn 0. Phụ đề trên cảnh game nhiều màu: từ 0,2.
MAX_MESSY = 0.15
_MIN_LINE_PX = 9  # nét chữ thấp hơn thì chân chữ không còn điểm ảnh nào


def _cover(patch: np.ndarray) -> np.ndarray | None:
    """Độ phủ của màu chữ ở từng điểm ảnh, 0-1; viền và bóng khác màu chữ thì không tính."""
    patch = patch.astype(np.float32)
    back = np.median(np.concatenate([patch[0], patch[-1]]), axis=0)
    diff = patch - back
    far = np.abs(diff).sum(axis=2)
    peak = float(np.percentile(far, 98))
    if peak < 120:
        return None
    axis = np.median(diff[far >= 0.8 * peak], axis=0)
    length = float(axis @ axis)
    if length < 1.0:
        return None
    cover = np.clip(diff @ axis / length, 0.0, 1.0)
    stray = np.linalg.norm(diff - cover[..., None] * axis, axis=2)
    cover[(stray > 0.35 * length**0.5) | (cover < 0.1)] = 0.0
    return cover


def _messy(cover: np.ndarray) -> float:
    """Phần viền khung bị tính nhầm là nét chữ: nền là cảnh game nhiều màu.

    Lấy số giữa của bốn cạnh: khung OCR ôm sát thì chữ chạm một hai cạnh, cảnh nhiều màu thì lấn cả
    bốn cạnh.
    """
    sides = (cover[0], cover[-1], cover[:, 0], cover[:, -1])
    return float(np.median([(side > 0).mean() for side in sides]))


def _bands(solid: np.ndarray) -> list[tuple[int, int]]:
    """Các dải hàng ngang có nét chữ: mỗi dải là một dòng chữ."""
    on = np.concatenate([[0], (solid.sum(axis=1) >= 2).astype(np.int8), [0]])
    edges = np.flatnonzero(np.diff(on))
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def strips(frame: np.ndarray, rect: Rect, text: str, rows: int = 1) -> list[np.ndarray]:
    """Dải nét chữ (uint8, cao 40) của một nhãn, hay của vài dòng đầu một đoạn văn."""
    h, w = frame.shape[:2]
    patch = frame[max(0, rect.y) : min(h, rect.bottom), max(0, rect.x) : min(w, rect.right), :3]
    share = _ink_share(text)
    if share <= 0 or patch.shape[0] < 6 or patch.shape[1] < 6:
        return []
    cover = _cover(patch)
    if cover is None or _messy(cover) > MAX_MESSY:
        return []
    solid = cover >= 0.45
    if rows <= 1:
        ys = np.flatnonzero(solid.sum(axis=1) >= 2)
        bands = [(int(ys[0]), int(ys[-1]) + 1)] if len(ys) else []
    else:
        bands = _bands(solid)
        tall = max((b - a for a, b in bands), default=0)
        pitch = patch.shape[0] / rows
        # Dòng dính nhau (khoảng dòng hẹp) hay mẩu dấu rời: không phải một dòng trọn vẹn.
        bands = [(a, b) for a, b in bands if 0.75 * tall <= b - a <= 1.1 * pitch]
    out = []
    for a, b in bands[:_MAX_LINES]:
        if b - a < _MIN_LINE_PX:
            continue
        cols = np.flatnonzero(solid[a:b].any(axis=0))
        if not len(cols) or b - a > 1.5 * (cols[-1] - cols[0] + 1):
            continue  # chữ xếp dọc: cỡ chữ không tính theo chiều cao được
        line = cover[max(0, a - 2) : b + 2, max(0, cols[0] - 2) : cols[-1] + 3]
        scale = _EM * share / (b - a)
        size = (max(4, round(line.shape[1] * scale)), min(_HEIGHT, round(line.shape[0] * scale)))
        how = cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA
        small = cv2.resize(line, size, interpolation=how)[:, :_WIDTH]
        strip = np.zeros((_HEIGHT, max(32, small.shape[1])), np.uint8)
        top = (_HEIGHT - small.shape[0]) // 2
        strip[top : top + small.shape[0], : small.shape[1]] = np.round(small * 255)
        out.append(strip)
    return out


@lru_cache(maxsize=1)
def _session():  # noqa: ANN202 - kiểu của onnxruntime
    """Mạng nhận kiểu phông; None nếu không nạp được (khi đó bản dịch giữ phông thường)."""
    try:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        return ort.InferenceSession(str(MODEL), opts, providers=["CPUExecutionProvider"])
    except Exception as e:  # noqa: BLE001 - thiếu tệp, tệp hỏng, thiếu onnxruntime
        log.warning("Không nạp được mạng nhận kiểu phông (%s), bản dịch giữ phông thường", e)
        return None


def serif_score(frame: np.ndarray, rect: Rect, text: str, rows: int = 1) -> float | None:
    """Dương là chữ có chân, âm là không chân; None khi không đo được."""
    if sum(ch.isalnum() for ch in text) < 2:
        return None
    lines = strips(frame, rect, text, rows)
    session = _session() if lines else None
    if session is None:
        return None
    scores = [
        float(session.run(None, {"x": s[None, None].astype(np.float32) / 255})[0][0]) for s in lines
    ]
    return sum(scores) / len(scores)
