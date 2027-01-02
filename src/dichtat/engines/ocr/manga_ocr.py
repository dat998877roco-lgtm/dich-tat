"""Đọc chữ trong bong bóng truyện Nhật bằng manga-ocr-charspot-base, chạy trên CPU.

Khác với RapidOCR (dò từng dòng rồi đọc), model này nhận cả ô chữ, tìm từng chữ, tự bỏ furigana và
tự xếp thứ tự đọc dọc hay ngang. Đo trong container 25/12/2026 trên JMangaBench_Read (ô chữ cắt từ
manga thật): 400 ô thoại đúng cả ô 95,5%, cách đọc RapidOCR của app 56,8%; 120 ô chữ tượng thanh
92,5% so với 8,3%. Chữ nhỏ còn khoảng 15 điểm ảnh vẫn đúng 93,0%. Bản small (44 MB) nhanh gấp ba
(20 thay vì 60 ms mỗi ô, 2 luồng) nhưng kém hơn: 92,8% và 78,3%, chữ vẽ tay 81,6% so với 92,0%.

- Model: muscgab/manga-ocr-charspot-base, giấy phép Apache-2.0, 177 MB. Kho cũ manga-ocr-charspot
  đã đóng (02/01/2027), tệp ở kho này trùng mã SHA256. Tác giả ghi rõ nhãn
  chữ dùng để học lấy từ bộ animetext-ocr (CC BY-NC-SA 4.0); trọng số thì phát hành Apache-2.0.
- Tiền xử lý, lọc khung trùng và nối thứ tự đọc viết lại theo manga_ocr_charspot/core.py và
  backends/onnx.py của cùng kho (Apache-2.0).
- Chỉ cần onnxruntime, numpy, pillow: app đã có. Chỉ đọc được tiếng Nhật: ô có nhiều chữ Latin
  (trang bản quyền, địa chỉ web) bị đọc hỏng nên trả None, để RapidOCR đọc.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import shutil
import threading
import time
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dichtat.core.models import OcrLine, Rect

log = logging.getLogger(__name__)

MODEL_NAME = "manga-ocr-charspot-base"
BASE_URL = (
    "https://huggingface.co/muscgab/manga-ocr-charspot-base/resolve/"
    "4eb50896a9ccef231b57706bd703dbb6db3164cb/"
)
# Mã SHA256 trùng với tệp SHA256SUMS của kho. Khác là tệp hỏng hoặc bị thay: xoá, không chạy.
FILES = {
    "model_fast.onnx": "b5c0f3a20efe42569be2ea21d2a1cc4a976665736d772f01ac543f3ef74d7c2c",
    "vocab.json": "9f72fc7852b1432bcb61b3b94b2e4cd8abef52b01e9051550a6a3070e2b314d5",
}
CELL = 16
BUDGET = 256  # ảnh đưa vào model nhiều nhất chừng này ô 16x16
CLASSES = 6818
# Các mã sau bảng chữ: dấu ghép !!, !?, ?!!...
_COMBOS = [a + b for a in "!?" for b in "!?"] + [
    a + b + c for a in "!?" for b in "!?" for c in "!?"
]
MAX_LATIN = 0.15  # tỉ lệ chữ Latin cao hơn: để bộ đọc khác làm
MIN_SCORE = 0.45  # điểm trung bình các chữ thấp hơn: coi như không đọc được
MODEL_SIZE_MB = 177
RETRY_S = 120.0  # tải lỗi: thử lại sau chừng này giây (không tải dồn dập khi mất mạng)
_CHUNK = 1 << 20


@dataclass(frozen=True, slots=True)
class MangaText:
    """Chữ của một ô, đúng thứ tự đọc. `lines` là các cột (chữ dọc) hoặc hàng (chữ ngang) theo toạ
    độ ảnh đưa vào."""

    text: str
    lines: tuple[OcrLine, ...]
    score: float


def model_dir() -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models" / MODEL_NAME


def is_downloaded(root: Path) -> bool:
    return all((root / name).is_file() for name in FILES)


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
    base_url: str = BASE_URL,
    fetch: Callable[[str, Path], None] = _download,
) -> None:
    """Tải các tệp, kiểm mã rồi mới đặt vào `target`. Tệp tạm nằm cạnh `target`. Lỗi: OSError."""
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.parent / (target.name + ".tai-ve")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        for name, digest in FILES.items():
            fetch(base_url + name, work / name)
            if _sha256(work / name) != digest:
                raise OSError(f"Tệp {name} của model đọc truyện Nhật bị hỏng (sai mã kiểm tra)")
        shutil.rmtree(target, ignore_errors=True)
        work.rename(target)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _grid(height: int, width: int) -> tuple[float, int, int]:
    """Tỉ lệ phóng lớn nhất để ảnh vừa BUDGET ô, kèm số ô theo chiều dọc và ngang."""
    lo, hi = 1e-4, 1000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if math.ceil(height * mid / 14) * math.ceil(width * mid / 14) <= BUDGET:
            lo = mid
        else:
            hi = mid
    return lo * CELL / 14.0, math.ceil(height * lo / 14), math.ceil(width * lo / 14)


def _prepare(image: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Ảnh BGR/BGRA -> đầu vào model và tỉ lệ đổi toạ độ về ảnh gốc."""
    from PIL import Image

    h, w = image.shape[:2]
    scale, gh, gw = _grid(h, w)
    rw = max(1, min(gw * CELL, round(w * scale)))
    rh = max(1, min(gh * CELL, round(h * scale)))
    rgb = Image.fromarray(np.ascontiguousarray(image[:, :, 2::-1]))
    small = np.asarray(rgb.resize((rw, rh), Image.Resampling.BICUBIC), np.uint8)
    border = np.concatenate([small[0], small[-1], small[:, 0], small[:, -1]])
    canvas = np.empty((gh * CELL, gw * CELL, 3), np.uint8)
    canvas[:] = np.median(border, axis=0).astype(np.uint8)
    canvas[:rh, :rw] = small
    return canvas.transpose(2, 0, 1)[None].astype(np.float32), w / rw, h / rh


def _split_lines(boxes: np.ndarray) -> list[list[int]]:
    """Cắt dãy chữ đã đúng thứ tự thành cột hoặc hàng: chữ kế tiếp lệch khỏi trục đang đi, hoặc quay
    ngược lại, thì sang dòng mới."""
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    size = float(np.median(np.maximum(boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1])))
    steps = np.abs(np.diff(centers, axis=0))
    # Trục đọc: phần lớn bước đi dọc hay ngang.
    vertical = len(steps) == 0 or np.sum(steps[:, 1] > steps[:, 0]) * 2 >= len(steps)
    along, across = (1, 0) if vertical else (0, 1)
    lines = [[0]]
    for i in range(1, len(boxes)):
        d = centers[i] - centers[i - 1]
        if abs(d[across]) > 0.6 * size or d[along] < -0.3 * size:
            lines.append([i])
        else:
            lines[-1].append(i)
    return lines


class MangaOcr:
    def __init__(self, root: str | Path, threads: int = 2) -> None:
        import onnxruntime as ort

        root = Path(root)
        chars = json.loads((root / "vocab.json").read_text(encoding="utf-8"))["characters"]
        self._chars = chars + [""] * (CLASSES - len(chars)) + _COMBOS
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.force_spinning_stop", "1")
        self._session = ort.InferenceSession(
            str(root / "model_fast.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self._lock = threading.Lock()

    def read(self, image: np.ndarray) -> MangaText | None:
        """Đọc một ô chữ (ảnh BGR hoặc BGRA uint8). None khi không thấy chữ hoặc không đủ chắc."""
        h, w = image.shape[:2]
        if h < 4 or w < 4:
            return None
        x, fx, fy = _prepare(image)
        with self._lock:
            boxes, scores, ids, order = self._session.run(None, {"img": x})
        if not len(order):
            return None
        boxes, scores = boxes[order] * np.array([fx, fy, fx, fy], np.float32), scores[order]
        words = [self._chars[int(ids[k])] for k in order]
        score = float(scores.mean())
        text = "".join(words)
        latin = sum(c.isascii() and c.isalpha() for c in text)
        if score < MIN_SCORE or not text.strip() or latin > MAX_LATIN * len(text):
            return None
        lines = []
        for line in _split_lines(boxes):
            part = boxes[line]
            x0, y0 = max(0, int(part[:, 0].min())), max(0, int(part[:, 1].min()))
            x1, y1 = min(w, math.ceil(part[:, 2].max())), min(h, math.ceil(part[:, 3].max()))
            rect = Rect(x0, y0, max(1, x1 - x0), max(1, y1 - y0))
            lines.append(
                OcrLine("".join(words[i] for i in line), rect, float(scores[line].mean()), "ja")
            )
        return MangaText(text, tuple(lines), score)


def read_box(
    ocr: MangaOcr, image: np.ndarray, rect: Rect, pad: int = 6
) -> tuple[str, tuple[OcrLine, ...]] | None:
    """Đọc vùng `rect` của `image`; toạ độ các dòng trả về theo `image`. Dùng làm `read_box` cho
    core.comic.read_comic."""
    h, w = image.shape[:2]
    left, top = max(0, rect.x - pad), max(0, rect.y - pad)
    crop = image[top : min(h, rect.bottom + pad), left : min(w, rect.right + pad)]
    found = ocr.read(crop) if crop.size else None
    if found is None:
        return None
    return found.text, _shift(found.lines, left, top)


def _shift(lines: Sequence[OcrLine], dx: int, dy: int) -> tuple[OcrLine, ...]:
    return tuple(
        OcrLine(
            ln.text,
            Rect(ln.rect.x + dx, ln.rect.y + dy, ln.rect.w, ln.rect.h),
            ln.confidence,
            ln.lang,
        )
        for ln in lines
    )


class MangaOcrProvider:
    """Cấp bộ đọc cho luồng quét, như ComicDetectorProvider: model chưa có thì tải ở luồng riêng và
    trả None tới khi tải xong (trong lúc đó truyện đọc bằng OCR thường); tải lỗi thì báo qua
    `on_status` và thử lại sau RETRY_S; nạp lỗi (tệp hỏng, onnxruntime) thì cả phiên đọc cách cũ."""

    def __init__(
        self,
        root: Path | None = None,
        on_status: Callable[[str, bool], None] | None = None,
        installer: Callable[[Path], None] = install_model,
        factory: Callable[[Path], MangaOcr] = MangaOcr,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._root = root
        self._on_status = on_status
        self._installer = installer
        self._factory = factory
        self._clock = clock
        self._ocr: MangaOcr | None = None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._retry_at = -1.0
        self.failed = False

    @property
    def root(self) -> Path:
        return self._root or model_dir()

    def _status(self, text: str, serious: bool = False) -> None:
        if self._on_status is not None:
            self._on_status(text, serious)

    def _download(self) -> None:
        try:
            self._status(f"Đang tải model đọc chữ truyện Nhật ({MODEL_SIZE_MB} MB), chỉ lần đầu")
            self._installer(self.root)
            self._status("Đã tải xong model đọc chữ truyện Nhật")
        except Exception as e:  # noqa: BLE001 - lỗi mạng, ổ đầy, sai mã: báo rồi thử lại sau
            self._retry_at = self._clock() + RETRY_S
            log.warning("Không tải được model đọc chữ truyện Nhật: %s", e)
            self._status(f"Không tải được model đọc chữ truyện Nhật: {e}", True)

    def get(self) -> MangaOcr | None:
        """Bộ đọc, hoặc None khi model đang tải / không dùng được."""
        with self._lock:
            if self._ocr is not None or self.failed:
                return self._ocr
            if is_downloaded(self.root):
                try:
                    self._ocr = self._factory(self.root)
                    log.info("Đã nạp model đọc chữ truyện Nhật: %s", self.root.name)
                except Exception as e:  # noqa: BLE001 - tệp hỏng, onnxruntime lỗi
                    log.exception("Không nạp được model đọc chữ truyện Nhật")
                    self.failed = True
                    self._status(f"Không nạp được model đọc chữ truyện Nhật: {e}", True)
                return self._ocr
            idle = self._thread is None or not self._thread.is_alive()
            if idle and self._clock() >= self._retry_at:
                self._thread = threading.Thread(
                    target=self._download, name="manga-ocr-model", daemon=True
                )
                self._thread.start()
            return None
