"""Màn chọn vùng: phủ mỗi màn hình một cửa sổ hiện ảnh chụp đông cứng, kéo chuột để chọn.

- Ảnh được chụp TRƯỚC khi hiện màn chọn, nên vùng cắt là đúng khung hình lúc bấm phím.
- Mỗi lần chọn chỉ trong một màn hình (kéo qua mép màn hình sẽ bị cắt ở mép).
- Esc hoặc chuột phải: huỷ. Vùng nhỏ hơn MIN_SIZE pixel vật lý bị bỏ qua.
- Game chạy toàn màn hình độc quyền (exclusive fullscreen) sẽ che màn chọn:
  cần để game ở chế độ cửa sổ không viền (borderless/windowed).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QWidget

from dichtat.core.models import Rect
from dichtat.render.screens import ScreenMap, crop, selection_to_physical

MIN_SIZE = 8
_DIM = QColor(0, 0, 0, 120)
_ACCENT = QColor(0, 170, 255)

_FLAGS = Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool


def bgra_to_qimage(arr: np.ndarray) -> QImage:
    """Ảnh BGRA (H, W, 4) uint8 -> QImage (bản sao, không phụ thuộc mảng gốc)."""
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Cần ảnh BGRA uint8, nhận shape={arr.shape} dtype={arr.dtype}")
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    # BGRA trong bộ nhớ = 0xAARRGGBB little-endian = Format_RGB32 (bỏ qua kênh alpha)
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_RGB32).copy()


class _ScreenOverlay(QWidget):
    def __init__(self, owner: RegionSelector, screen_map: ScreenMap, image: QImage | None) -> None:
        super().__init__(None, _FLAGS)
        self._owner = owner
        self.screen_map = screen_map
        self._image = image
        self._start: QPointF | None = None
        self._end: QPointF | None = None
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setMouseTracking(True)
        lg = screen_map.logical
        self.setGeometry(lg.x, lg.y, lg.w, lg.h)

    # ----- vẽ -----
    def _sel_rect(self) -> QRectF | None:
        if self._start is None or self._end is None:
            return None
        return QRectF(self._start, self._end).normalized()

    def paintEvent(self, event) -> None:  # noqa: ANN001, ARG002, N802
        p = QPainter(self)
        if self._image is not None:
            p.drawImage(QRectF(self.rect()), self._image)
        else:
            p.fillRect(self.rect(), QColor(30, 30, 30))
        sel = self._sel_rect()
        full = QRectF(self.rect())
        if sel is None:
            p.fillRect(full, _DIM)
            self._draw_hint(p)
        else:
            # Tô tối 4 dải quanh vùng chọn, giữ vùng chọn sáng.
            fw, fh = full.width(), full.height()
            p.fillRect(QRectF(0, 0, fw, sel.top()), _DIM)
            p.fillRect(QRectF(0, sel.bottom(), fw, fh - sel.bottom()), _DIM)
            p.fillRect(QRectF(0, sel.top(), sel.left(), sel.height()), _DIM)
            p.fillRect(QRectF(sel.right(), sel.top(), fw - sel.right(), sel.height()), _DIM)
            p.setPen(QPen(_ACCENT, 2))
            p.drawRect(sel)
            phys = self._physical(sel)
            label = f"{phys.w} x {phys.h}"
            p.setFont(QFont(self.font().family(), 10))
            y = sel.top() - 6 if sel.top() > 24 else sel.bottom() + 18
            p.setPen(QColor(255, 255, 255))
            p.drawText(QPointF(sel.left() + 2, y), label)
        p.end()

    def _draw_hint(self, p: QPainter) -> None:
        text = "Kéo chuột để chọn vùng chữ  ·  Esc hoặc chuột phải để huỷ"
        f = QFont(self.font().family(), 12)
        p.setFont(f)
        box = QRectF(0, 24, self.width(), 32)
        p.fillRect(
            box.adjusted(self.width() / 2 - 260, 0, -(self.width() / 2 - 260), 0),
            QColor(0, 0, 0, 170),
        )
        p.setPen(QColor(255, 255, 255))
        p.drawText(box, int(Qt.AlignmentFlag.AlignCenter), text)

    def _physical(self, sel: QRectF) -> Rect:
        return selection_to_physical(
            self.screen_map, sel.left(), sel.top(), sel.right(), sel.bottom()
        )

    # ----- chuột, bàn phím -----
    def mousePressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() == Qt.MouseButton.RightButton:
            self._owner.cancel()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            self._owner.clear_others(self)
            self._start = self._end = event.position()
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: ANN001, N802
        if self._start is not None:
            self._end = event.position()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.button() != Qt.MouseButton.LeftButton or self._start is None:
            return
        self._end = event.position()
        sel = self._sel_rect()
        rect = self._physical(sel) if sel is not None else None
        if rect is None or rect.w < MIN_SIZE or rect.h < MIN_SIZE:
            self.clear_selection()
            return
        self._owner.finish(rect)

    def keyPressEvent(self, event) -> None:  # noqa: ANN001, N802
        if event.key() == Qt.Key.Key_Escape:
            self._owner.cancel()
        else:
            super().keyPressEvent(event)

    def clear_selection(self) -> None:
        self._start = self._end = None
        self.update()


class RegionSelector(QObject):
    """Điều phối các cửa sổ phủ màn hình. Phát `selected(Rect vật lý)` hoặc `cancelled()`."""

    selected = Signal(object)
    cancelled = Signal()

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._windows: list[_ScreenOverlay] = []

    @property
    def active(self) -> bool:
        return bool(self._windows)

    @property
    def windows(self) -> list[QWidget]:
        return list(self._windows)

    def start(self, shot: np.ndarray | None, origin: Rect | None, maps: list[ScreenMap]) -> None:
        if self.active:
            return
        if not maps:
            raise ValueError("Không có màn hình nào")
        for m in maps:
            image = None
            if shot is not None and origin is not None:
                part = crop(shot, origin, m.physical)
                if part is not None:
                    image = bgra_to_qimage(part)
            w = _ScreenOverlay(self, m, image)
            self._windows.append(w)
            w.show()
        # Đưa cửa sổ dưới con trỏ lên trước để nhận phím Esc.
        pos = QCursor.pos()
        target = next((w for w in self._windows if w.geometry().contains(pos)), self._windows[0])
        target.raise_()
        target.activateWindow()
        target.setFocus()

    def clear_others(self, keep: _ScreenOverlay) -> None:
        for w in self._windows:
            if w is not keep:
                w.clear_selection()

    def finish(self, rect: Rect) -> None:
        self._close_all()
        self.selected.emit(rect)

    def cancel(self) -> None:
        if not self.active:
            return
        self._close_all()
        self.cancelled.emit()

    def _close_all(self) -> None:
        windows, self._windows = self._windows, []
        for w in windows:
            w.close()
