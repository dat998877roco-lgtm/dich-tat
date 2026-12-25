"""Dò vùng lời thoại trong trang truyện tranh (manga, manhua, webtoon, truyện Âu Mỹ).

Vì sao có bộ này: trang truyện có nhiều bong bóng thoại nằm sát nhau. Gom dòng OCR theo khoảng
cách (cách đọc trang web, game) làm dính lời hai nhân vật vào một khối và tách vụn chữ canh giữa.
Thread nghiên cứu đo 24/12/2026 trên Pepper&Carrot (CC BY 4.0): dò bong bóng rồi gom chữ theo từng
bong bóng đọc đúng 97-100/104 câu tiếng Trung (app cũ 82-87) và 90/108 câu tiếng Hàn chữ in sít dòng
(app cũ 45-46).

- Model: ogkalu/comic-text-and-bubble-detector (giấy phép Apache-2.0), tệp detector-v4-s_int8.onnx
  (RT-DETRv4-S) 11 MB, tải lần đầu dùng từ Hugging Face vào thư mục dữ liệu của app. Nhãn: 0 bong
  bóng, 1 chữ trong bong bóng, 2 chữ ngoài bong bóng.
  Bản này thay detector.onnx (RT-DETR-v2, 168 MB) của cùng kho. Đo 25/12/2026 trên máy chủ, 2 luồng:
  862 -> 303 ms mỗi lần dò, bớt khoảng 250 MB RAM. Câu đọc đúng trên màn hình đọc web, hai kiểu chữ
  Trung và hai kiểu chữ Hàn: 388 -> 385/424, có 2 chỗ gộp hai bong bóng dính nhau thành một lời.
  Trang truyện Nhật: 161 -> 163/384, tính cả chữ tượng thanh. Tệp cũ trong thư mục dữ liệu không
  được dùng nữa.
- Cách gọi model (đầu vào 640x640 RGB 0-1 và kích thước gốc, đầu ra nhãn, khung, điểm) theo
  minh282906/MoFu (MIT), src/mofu/core/detectors.py.
- Chạy bằng onnxruntime trên CPU (app đã có cho SenseVoice), không cần torch hay card đồ họa.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from dichtat.core.comic import ComicBox
from dichtat.core.models import Rect

log = logging.getLogger(__name__)

MODEL_NAME = "comic-text-detector-ogkalu"
MODEL_FILE = "detector-v4-s_int8.onnx"
MODEL_COMMIT = "16e8a622f91fabc6b5b65c96d32d1183f8843546"
MODEL_URL = (
    "https://huggingface.co/ogkalu/comic-text-and-bubble-detector/resolve/"
    f"{MODEL_COMMIT}/{MODEL_FILE}"
)
# SHA256 do Hugging Face công bố (LFS) và trùng với tệp thread nghiên cứu đã chạy thử. Khác là tệp
# hỏng hoặc bị thay: xoá, báo lỗi, không chạy.
MODEL_SHA256 = "5fe9e4f576e49d4e7e8b0e029d6d3cdc252abd4694113e1cae120e62c931ea79"
MODEL_SIZE_MB = 11
INPUT_SIZE = 640  # cỡ model học; thử 960 thì chậm gấp đôi và sót gần hết chữ
# Bản nhẹ chấm điểm thấp hơn bản 168 MB: ở mức 0,45 (mức của bản cũ) sót thêm vài lời thoại.
MIN_SCORE = 0.30
# Khung chữ điểm thấp hơn MIN_SCORE nhưng từ chừng này trở lên: một phần chữ tượng thanh vẽ ngoài
# bong bóng rơi vào đây, lẫn với nhiều khung báo nhầm. Chỉ dùng để giữ lại dòng OCR đã đọc chắc
# (read_comic), không tự thành một lời thoại.
WEAK_SCORE = 0.15
RETRY_S = 120.0  # tải lỗi: thử lại sau chừng này giây (không tải dồn dập khi mất mạng)
_CHUNK = 1 << 20


def model_path() -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models" / MODEL_NAME / MODEL_FILE


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "DichTat"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, _CHUNK)


def install_model(
    target: Path,
    url: str = MODEL_URL,
    sha256: str = MODEL_SHA256,
    fetch: Callable[[str, Path], None] = _download,
) -> None:
    """Tải model, kiểm mã rồi mới đặt vào `target`. Tệp tạm nằm cạnh `target` (cùng ổ với dữ liệu
    app, không dùng thư mục Temp trên ổ C). Lỗi thì không để lại tệp dở."""
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.with_name(target.name + ".tai-ve")
    work.unlink(missing_ok=True)
    try:
        fetch(url, work)
        if _sha256(work) != sha256:
            raise OSError("Tệp model dò bong bóng thoại bị hỏng (sai mã kiểm tra)")
        work.replace(target)
    finally:
        work.unlink(missing_ok=True)


class ComicTextDetector:
    """Dò vùng chữ trên ảnh BGR/BGRA uint8, trả về các khung theo toạ độ ảnh."""

    def __init__(self, model: str | Path, threads: int = 2) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self._lock = threading.Lock()

    def detect(self, image: np.ndarray, min_score: float = MIN_SCORE) -> list[ComicBox]:
        from PIL import Image

        h, w = image.shape[:2]
        if h < 8 or w < 8:
            return []
        rgb = Image.fromarray(np.ascontiguousarray(image[:, :, 2::-1]))
        x = (
            np.asarray(rgb.resize((INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR), np.float32)
            / 255.0
        )
        with self._lock:
            labels, boxes, scores = self._sess.run(
                None,
                {
                    "images": x.transpose(2, 0, 1)[None],
                    "orig_target_sizes": np.array([[w, h]], np.int64),
                },
            )
        weak_score = min(WEAK_SCORE, min_score)
        return boxes_from_output(labels[0], boxes[0], scores[0], w, h, min_score, weak_score)


def boxes_from_output(
    labels: np.ndarray,
    boxes: np.ndarray,
    scores: np.ndarray,
    width: int,
    height: int,
    min_score: float = MIN_SCORE,
    weak_score: float | None = None,
) -> list[ComicBox]:
    """Đầu ra model -> khung chữ: cắt vào khung ảnh, bỏ điểm thấp và khung trùng phần lớn với
    khung điểm cao hơn. Bong bóng (nhãn 0) không phải chữ, chỉ để biết chỗ đặt bản dịch: mỗi lời
    thoại trong bong bóng (nhãn 1) nhận bong bóng nhỏ nhất chứa tâm của nó. Khung chữ có điểm từ
    `weak_score` tới dưới `min_score` được trả về với `weak=True`."""
    floor = min_score if weak_score is None else min(weak_score, min_score)
    out: list[ComicBox] = []
    bubbles: list[Rect] = []
    for i in np.argsort(-scores):
        score, label = float(scores[i]), int(labels[i])
        if score < floor:
            break
        weak = score < min_score
        if weak and label == 0:
            continue
        x0, y0, x1, y1 = (float(v) for v in boxes[i])
        x0, y0 = max(0.0, x0), max(0.0, y0)
        x1, y1 = min(float(width), x1), min(float(height), y1)
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        rect = Rect(int(x0), int(y0), max(1, round(x1 - x0)), max(1, round(y1 - y0)))
        if label == 0:
            bubbles.append(rect)
            continue
        if any(_inter(rect, k.rect) > 0.6 * min(rect.area, k.rect.area) for k in out):
            continue
        out.append(ComicBox(rect, score, label == 1 and not weak, weak=weak))
    return [
        replace(box, bubble=_bubble_of(box.rect, bubbles)) if box.in_bubble else box for box in out
    ]


def _bubble_of(rect: Rect, bubbles: list[Rect]) -> Rect | None:
    cx, cy = rect.x + rect.w / 2, rect.y + rect.h / 2
    around = [
        b for b in bubbles if b.x <= cx <= b.right and b.y <= cy <= b.bottom and b.area >= rect.area
    ]
    return min(around, key=lambda b: b.area) if around else None


def _inter(a: Rect, b: Rect) -> int:
    r = a.intersection(b)
    return 0 if r is None else r.area


class ComicDetectorProvider:
    """Cấp bộ dò cho luồng quét. Model chưa có thì tải ở luồng riêng (luồng quét không đứng chờ
    mạng) và trả None tới khi tải xong; tải lỗi thì báo qua `on_status` và thử lại lần sau."""

    def __init__(
        self,
        path: Path | None = None,
        on_status: Callable[[str, bool], None] | None = None,
        installer: Callable[[Path], None] = install_model,
        factory: Callable[[Path], ComicTextDetector] = ComicTextDetector,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._path = path
        self._on_status = on_status
        self._installer = installer
        self._factory = factory
        self._detector: ComicTextDetector | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._clock = clock
        self._retry_at = -1.0
        self.failed = False

    @property
    def path(self) -> Path:
        return self._path or model_path()

    def _status(self, text: str, serious: bool = False) -> None:
        if self._on_status is not None:
            self._on_status(text, serious)

    def _download(self) -> None:
        try:
            self._status(f"Đang tải model dò bong bóng thoại ({MODEL_SIZE_MB} MB), chỉ lần đầu")
            self._installer(self.path)
            self._status("Đã tải xong model dò bong bóng thoại")
        except Exception as e:  # noqa: BLE001 - lỗi mạng, ổ đầy: báo rồi thử lại lần sau
            self._retry_at = self._clock() + RETRY_S
            log.warning("Không tải được model dò bong bóng thoại: %s", e)
            self._status(f"Không tải được model dò bong bóng thoại: {e}", True)

    def get(self) -> ComicTextDetector | None:
        """Bộ dò, hoặc None khi model đang tải / không dùng được."""
        with self._lock:
            if self._detector is not None or self.failed:
                return self._detector
            if self.path.is_file():
                try:
                    self._detector = self._factory(self.path)
                except Exception as e:  # noqa: BLE001 - tệp hỏng, onnxruntime lỗi
                    log.exception("Không nạp được model dò bong bóng thoại")
                    self.failed = True
                    self._status(f"Không nạp được model dò bong bóng thoại: {e}", True)
                return self._detector
            idle = self._thread is None or not self._thread.is_alive()
            if idle and self._clock() >= self._retry_at:
                self._thread = threading.Thread(
                    target=self._download, name="comic-model", daemon=True
                )
                self._thread.start()
            return None
