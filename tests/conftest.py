import os

import numpy as np
import pytest

from dichtat.core.models import OcrLine, Rect
from dichtat.storage.db import Database


@pytest.fixture(scope="session")
def qapp():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    if os.name == "nt":
        # Qt offscreen trên Windows không tự thấy phông hệ thống: chỉ thư mục phông cho nó.
        fonts = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
        os.environ.setdefault("QT_QPA_FONTDIR", fonts)
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="session")
def sans(qapp) -> str:  # noqa: ANN001
    """Phông không chân có thật trên máy đang chạy. Windows không có DejaVu Sans, mà Qt offscreen
    thì thay bằng phông bất kỳ (Tahoma, Agency FB) nên số đo cỡ chữ, độ đậm lệch."""
    from PySide6.QtGui import QFontDatabase

    found = set(QFontDatabase.families())
    return next((f for f in ("DejaVu Sans", "Arial", "Segoe UI") if f in found), "")


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path_factory, monkeypatch):
    """Test không bao giờ đọc/ghi thư mục dữ liệu thật (key, lịch sử, hồ sơ game của người dùng)."""
    monkeypatch.setenv("DICHTAT_HOME", str(tmp_path_factory.mktemp("dichtat-home")))


@pytest.fixture(autouse=True)
def _no_model_download(monkeypatch):
    """Test không tải model đọc chữ từ mạng: bộ đọc dùng model sẵn trong gói rapidocr."""
    import dichtat.engines.ocr.rapid_ocr as mod

    def offline(url, dest):
        raise OSError("test không dùng mạng")

    monkeypatch.setattr(mod, "_download", offline)


@pytest.fixture
def db():
    return Database(":memory:")


class FakeOcr:
    """OCR giả cho test pipeline.

    `lines`: danh sách (text, Rect theo toạ độ khung hình). Pipeline gửi vào một
    ảnh cắt là view của khung hình `frame`; FakeOcr tính vị trí ảnh cắt bằng địa
    chỉ bộ nhớ rồi trả các dòng nằm trọn trong ảnh cắt, toạ độ theo ảnh cắt.
    """

    name = "fake"

    def __init__(self, lines=()):
        self.lines = list(lines)
        self.frame = None
        self.calls = 0

    def _origin(self, image):
        base = self.frame.__array_interface__["data"][0]
        ptr = image.__array_interface__["data"][0]
        off = ptr - base
        row_stride, col_stride = self.frame.strides[0], self.frame.strides[1]
        return (off % row_stride) // col_stride, off // row_stride

    def recognize(self, image, lang=None):
        self.calls += 1
        ox, oy = self._origin(image)
        h, w = image.shape[:2]
        crop = Rect(ox, oy, w, h)
        out = []
        for text, rect in self.lines:
            inter = crop.intersection(rect)
            if inter is not None and inter.area == rect.area:
                out.append(OcrLine(text, rect.offset(-ox, -oy)))
        return out


def blank(h=200, w=320, value=0):
    return np.full((h, w, 4), value, dtype=np.uint8)


def paint(frame, rect, value=255):
    frame[rect.y : rect.bottom, rect.x : rect.right, :3] = value
    return frame
