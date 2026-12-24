"""Ghi vết chế độ dịch cả cửa sổ, để tìm lỗi chữ dịch nhảy, chớp hay dịch thiếu trong game thật.

Chỉ bật khi đặt biến môi trường DICHTAT_TRACE (đường dẫn thư mục, hoặc 1 để dùng
<thư mục dữ liệu>/trace). Mỗi lần bật dịch cả cửa sổ tạo một thư mục con theo giờ, gồm:

- trace.jsonl: mỗi dòng một sự kiện, theo thời gian (giây, đồng hồ monotonic):
  - "scan": vùng đã OCR, đoạn mới/đổi, đoạn bị xoá, toàn bộ vùng chữ đang theo dõi.
  - "tr": một lượt gọi model (gửi gì, nhận gì, bao lâu) hoặc lấy từ bộ nhớ dịch.
  - "paint": các khung chữ dịch vừa vẽ lên game (toạ độ vật lý như ảnh khung hình).
- f000123.jpg: khung hình game đã quét (lớp chữ dịch không có trong ảnh chụp).
- p000045.jpg: ảnh ghép khung hình game với lớp chữ dịch thật đang hiện, tức đúng thứ người
  chơi nhìn thấy. Lớp chữ dịch bị Windows loại khỏi ảnh chụp màn hình, nên đây là cách duy
  nhất để xem lại.

Không ghi key, không ghi gì ngoài chữ trong game và bản dịch.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from dichtat.config import data_dir
from dichtat.core.models import Rect, Segment, TextRegion, Translation

log = logging.getLogger("dichtat.trace")

TEXT_MAX = 120  # cắt chữ dài trong vết cho gọn


def _rect(r: Rect) -> list[int]:
    return [r.x, r.y, r.w, r.h]


def _cut(text: str | None) -> str | None:
    if text is None:
        return None
    return text if len(text) <= TEXT_MAX else text[: TEXT_MAX - 1] + "…"


def save_jpeg(image: np.ndarray, path: Path, quality: int = 90) -> bool:
    """Ảnh BGRA/BGR (H, W, C) -> JPEG. Không có Pillow thì bỏ qua (False)."""
    try:
        from PIL import Image
    except ImportError:
        return False
    rgb = np.ascontiguousarray(image[:, :, [2, 1, 0]])
    Image.fromarray(rgb).save(path, quality=quality)
    return True


class WindowTrace:
    """Ghi vết một lần chạy dịch cả cửa sổ. Gọi được từ nhiều luồng."""

    def __init__(
        self,
        folder: Path,
        max_frames: int = 900,
        max_paints: int = 600,
        paint_every_s: float = 0.4,
        clock=time.monotonic,  # noqa: ANN001
    ) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.folder = folder
        self._file = (folder / "trace.jsonl").open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self._max_frames = max_frames
        self._max_paints = max_paints
        self._paint_every = paint_every_s
        self._clock = clock
        self._frames = 0
        self._paints = 0
        self._last_paint = -1e9
        self._last_paint_items: list | None = None
        self.write({"ev": "start", "pid": os.getpid()})

    @classmethod
    def from_env(cls) -> WindowTrace | None:
        value = os.environ.get("DICHTAT_TRACE", "").strip()
        if not value or value == "0":
            return None
        base = data_dir() / "trace" if value == "1" else Path(value).expanduser()
        folder = base / time.strftime("%Y%m%d-%H%M%S")
        try:
            trace = cls(folder)
        except OSError:
            log.exception("Không tạo được thư mục ghi vết %s", folder)
            return None
        log.info("Đang ghi vết dịch cả cửa sổ vào %s", folder)
        return trace

    # ----- ghi -----
    def write(self, record: dict) -> None:
        record = {"t": round(self._clock(), 3), **record}
        line = json.dumps(record, ensure_ascii=False)
        with self._lock:
            if self._file.closed:
                return
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if not self._file.closed:
                self._file.close()

    # ----- luồng quét -----
    def scan(
        self,
        frame: np.ndarray,
        origin: Rect,
        areas: Sequence[Rect],
        segments: Sequence[Segment],
        removed: Iterable[int],
        regions: Sequence[TextRegion],
        timings_ms: dict[str, float],
        moved: bool,
    ) -> None:
        """Một lần quét. Lưu khung hình khi có vùng đã OCR (khung đứng yên thì bỏ)."""
        name = None
        if areas and self._frames < self._max_frames:
            self._frames += 1
            name = f"f{self._frames:06d}.jpg"
            try:
                if not save_jpeg(frame, self.folder / name):
                    name = None
            except OSError:
                log.exception("Không lưu được khung hình ghi vết")
                name = None
        self.write(
            {
                "ev": "scan",
                "origin": _rect(origin),
                "moved": moved,
                "areas": [_rect(a) for a in areas],  # toạ độ trong khung hình
                "seg": [[s.region_id, s.version, _cut(s.text)] for s in segments],
                "rm": list(removed),
                "regions": [
                    [
                        r.region_id,
                        r.version,
                        *_rect(r.rect),
                        0 if r.needs_translation else 1,
                        _cut(r.source_text),
                    ]
                    for r in regions
                ],
                "ms": {k: round(v) for k, v in timings_ms.items()},
                "frame": name,
            }
        )

    # ----- luồng dịch -----
    def translated(
        self,
        sent: Sequence[Segment],
        results: Sequence[Translation],
        accepted: Sequence[Translation],
        ms: float,
        cached: bool,
    ) -> None:
        ok = {(t.region_id, t.version) for t in accepted}
        self.write(
            {
                "ev": "tr",
                "cache": cached,
                "ms": round(ms),
                "sent": [[s.region_id, s.version, _cut(s.text)] for s in sent],
                "got": [
                    [t.region_id, t.version, _cut(t.text), (t.region_id, t.version) in ok]
                    for t in results
                ],
            }
        )

    def error(self, message: str) -> None:
        self.write({"ev": "error", "msg": _cut(message)})

    # ----- luồng giao diện -----
    def paint_changed(self, items: list) -> bool:
        """Khung chữ dịch khác lần vẽ trước (mọi thay đổi đều ghi, để đo chữ nhảy)."""
        if items == self._last_paint_items:
            return False
        self._last_paint_items = items
        return True

    def image_due(self) -> bool:
        """Có nên lưu ảnh ghép lần này: cách lần lưu trước đủ lâu và chưa quá số ảnh."""
        now = self._clock()
        if now - self._last_paint < self._paint_every or self._paints >= self._max_paints:
            return False
        self._last_paint = now
        return True

    def paint(self, items: list, composite: np.ndarray | None) -> None:
        """items: [[x, y, w, h, chữ]] theo pixel của khung hình game."""
        name = None
        if composite is not None and self._paints < self._max_paints:
            self._paints += 1
            name = f"p{self._paints:06d}.jpg"
            try:
                if not save_jpeg(composite, self.folder / name):
                    name = None
            except OSError:
                log.exception("Không lưu được ảnh ghép ghi vết")
                name = None
        self.write({"ev": "paint", "items": items, "img": name})


def compose_overlay(
    frame: np.ndarray,
    origin: Rect,
    overlay_image,  # noqa: ANN001 - QImage của lớp chữ dịch (QWidget.grab().toImage())
    screen,  # noqa: ANN001 - ScreenMap của màn hình chứa lớp chữ dịch
    overlay_logical_w: int,
) -> np.ndarray:
    """Ghép lớp chữ dịch lên khung hình game, ra ảnh BGRA cùng cỡ khung hình.

    Lớp chữ dịch phủ cả màn hình theo toạ độ logic của Qt (ảnh grab có cỡ logic x tỉ lệ
    màn hình); khung hình game theo pixel vật lý. Cắt phần lớp chữ ứng với cửa sổ game rồi
    co giãn cho khớp khung hình.
    """
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QImage, QPainter

    h, w = frame.shape[:2]
    if frame.ndim != 3 or frame.shape[2] < 3:
        raise ValueError(f"Khung hình không hợp lệ: shape={frame.shape}")
    bgrx = np.empty((h, w, 4), dtype=np.uint8)
    bgrx[:, :, :3] = frame[:, :, :3]
    bgrx[:, :, 3] = 255
    base = QImage(bgrx.data, w, h, 4 * w, QImage.Format.Format_RGB32).copy()
    over = overlay_image.convertToFormat(QImage.Format.Format_ARGB32_Premultiplied)
    over.setDevicePixelRatio(1.0)
    scale = over.width() / max(1, overlay_logical_w)
    lx0, ly0 = screen.to_logical(origin.x, origin.y)
    lx1, ly1 = screen.to_logical(origin.right, origin.bottom)
    source = QRectF(
        (lx0 - screen.logical.x) * scale,
        (ly0 - screen.logical.y) * scale,
        (lx1 - lx0) * scale,
        (ly1 - ly0) * scale,
    )
    painter = QPainter(base)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
    painter.drawImage(QRectF(0, 0, w, h), over, source)
    painter.end()
    stride = base.bytesPerLine()
    buf = np.frombuffer(base.constBits(), dtype=np.uint8, count=stride * h)
    return buf.reshape(h, stride // 4, 4)[:, :w].copy()
