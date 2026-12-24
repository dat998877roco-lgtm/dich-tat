"""OCR chạy trên máy bằng RapidOCR (mô hình PaddleOCR, onnxruntime). Không cần quyền admin.

Dùng cho chữ Nhật, Trung, Hàn: Windows OCR cần cài gói ngôn ngữ bằng quyền Administrator,
còn RapidOCR chỉ cần `pip install rapidocr onnxruntime`.

- Nhật, Trung giản thể, Trung phồn thể, Anh: mô hình PP-OCRv6 small, có sẵn trong gói pip
  rapidocr 3.10 (không tải gì thêm).
- Hàn: PP-OCRv6 chưa hỗ trợ, dùng mô hình nhận dạng korean_PP-OCRv5_rec_mobile; RapidOCR tự
  tải về (khoảng vài chục MB) ở lần dùng đầu, cần mạng.

Đo trên máy ảo Linux 23/12/2026 (vài lõi CPU, không GPU), ảnh chữ mẫu 2 dòng, chữ tối
trên nền sáng và chữ sáng trên nền tối: Nhật/Trung đọc đúng 100% từ cỡ 12 px, cỡ 10 px sai
1 ký tự; khoảng 90 ms mỗi vùng chữ nhỏ, khoảng 1 giây cho cả khung 1920x1080.
Chưa đo trên laptop Windows.

Truyện tranh Hàn (chữ viết tay trong bong bóng): `recognize_comic` dùng model nhận dạng
korean-handwriting-rec (VerifiedIdiot, Apache-2.0, PP-OCRv5 học thêm chữ viết tay; dữ liệu học
từ AI Hub). Thread nghiên cứu đo 24/12 trên 108 câu: viết tay 80 -> 100 đúng, chữ đậm 97 -> 98,
chữ sát dòng 90 -> 90; nhưng chữ in nhỏ kiểu game kém hơn (85 -> 78 trên 96, hay sai chữ
Latin) nên chỉ dùng ở chế độ truyện tranh. Model 15 MB tải về lần đầu cần, trong lúc tải dùng
model thường.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from dichtat.core.models import OcrLine, Rect
from dichtat.engines.ocr.windows_ocr import clean_cjk_spaces

log = logging.getLogger(__name__)

# Mã ngôn ngữ của app -> (tên ngôn ngữ nhận dạng của RapidOCR, phiên bản mô hình, cỡ mô hình)
_REC_MODELS: dict[str, tuple[str, str, str]] = {
    "ja": ("japan", "PP-OCRv6", "small"),
    "zh": ("ch", "PP-OCRv6", "small"),
    "zh-tw": ("chinese_cht", "PP-OCRv6", "small"),
    "en": ("en", "PP-OCRv6", "small"),
    "ko": ("korean", "PP-OCRv5", "mobile"),
}
SUPPORTED_LANGS = tuple(_REC_MODELS)
# Ngôn ngữ mà mô hình có sẵn trong gói pip, không phải tải
BUNDLED_LANGS = ("ja", "zh", "zh-tw", "en")
# Kích thước ảnh đưa vào bước tìm chữ. Mặc định của RapidOCR phóng ảnh nhỏ lên cạnh ngắn
# 736 px (vùng chữ 300x80 thành 2760x736): chậm gấp ~7 lần mà không đọc tốt hơn. Giữ nguyên
# ảnh nhỏ, chỉ thu ảnh có cạnh dài trên 1920 px (cửa sổ game 1080p đọc ở kích thước gốc).
_DET_SIZE: dict[str, object] = {
    "Det.limit_type": "max",
    "Det.limit_side_len": 1920,
    "Global.max_side_len": 4096,
}


# Model chữ Hàn viết tay cho truyện tranh: tệp ở commit cố định, kiểm SHA256 trước khi dùng.
KO_HW_COMMIT = "394816989a52e38a34f28e8a760ee8520011856d"
KO_HW_URL = (
    "https://raw.githubusercontent.com/VerifiedIdiot/korean-handwriting-rec/{commit}/model/{name}"
)
KO_HW_FILES = {
    "rec_korean_hw.onnx": "30b50029ba534c22ee34b4a250f7cd79b6a74ff1439e6487835520710fbb314b",
    "ppocrv5_korean_dict.txt": "94fc752de57272187764adaee70f02370ab6567feb9ea8ca0a03270835c707b1",
}
KO_HW_DIR = "korean-handwriting-rec"
_CHUNK = 1 << 16


def ko_hw_dir() -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models" / KO_HW_DIR


def ko_hw_ready(folder: Path) -> bool:
    return all((folder / name).is_file() for name in KO_HW_FILES)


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


def install_ko_hw(target: Path, fetch: Callable[[str, Path], None] = _download) -> None:
    """Tải hai tệp model chữ Hàn viết tay, kiểm mã rồi mới đặt vào `target`. Thư mục tạm nằm
    cạnh `target` (cùng ổ với dữ liệu app, không dùng Temp trên ổ C); lỗi thì không để lại gì."""
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.with_name(target.name + ".tai-ve")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        for name, digest in KO_HW_FILES.items():
            fetch(KO_HW_URL.format(commit=KO_HW_COMMIT, name=name), work / name)
            if _sha256(work / name) != digest:
                raise OSError(f"Tệp {name} của model chữ Hàn viết tay bị hỏng (sai mã kiểm tra)")
        shutil.rmtree(target, ignore_errors=True)
        work.rename(target)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def is_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import rapidocr  # noqa: F401
    except ImportError:
        return False
    return True


def polygon_rect(box: Any) -> Rect:
    """Hộp 4 điểm (có thể hơi nghiêng) -> hình chữ nhật bao, toạ độ nguyên."""
    pts = np.asarray(box, dtype=np.float64).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    return Rect(x0, y0, max(1, int(x1) - x0), max(1, int(y1) - y0))


def to_bgr(image: np.ndarray) -> np.ndarray:
    """BGRA/BGR/xám -> BGR liên tục trong bộ nhớ (RapidOCR nhận BGR như OpenCV)."""
    if image.ndim == 2:
        return np.ascontiguousarray(np.repeat(image[:, :, None], 3, axis=2))
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"Ảnh không hợp lệ: shape={image.shape}")
    return np.ascontiguousarray(image[:, :, :3])


class RapidOcr:
    name = "rapidocr"
    # Mô hình đọc tốt chữ 14 px: không cần đọc lại ở ảnh phóng 2x (tốn gấp đôi thời gian).
    handles_small_text = True

    def __init__(
        self,
        lang: str | None = "ja",
        min_score: float = 0.5,
        hw_dir: Path | None = None,
        fetch: Callable[[str, Path], None] | None = None,
    ) -> None:
        if not is_available():
            raise RuntimeError(
                "Chưa cài bộ đọc chữ RapidOCR. Trong thư mục app chạy: "
                ".venv\\Scripts\\pip install rapidocr onnxruntime"
            )
        self._default_lang = self._check_lang(lang or "ja")
        self._min_score = min_score
        self._engines: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._hw_dir = hw_dir
        self._fetch = fetch or _download
        # Model chữ Hàn viết tay: None (chưa thử), "loading", "ready", "failed"
        self._hw_state: str | None = None
        self._engine(self._default_lang)  # tạo sớm để báo lỗi (thiếu mô hình) ngay khi mở

    @staticmethod
    def _check_lang(lang: str) -> str:
        key = lang.lower()
        if key not in _REC_MODELS:
            raise ValueError(
                f"RapidOCR chưa hỗ trợ ngôn ngữ '{lang}'. Hỗ trợ: {', '.join(SUPPORTED_LANGS)}"
            )
        return key

    def _engine(self, lang: str) -> Any:
        with self._lock:
            eng = self._engines.get(lang)
            if eng is not None:
                return eng
            from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

            hw = lang == "ko-hw"
            rec_lang, rec_version, rec_type = _REC_MODELS["ko" if hw else lang]
            params = {
                "Global.log_level": "warning",
                "Global.use_cls": False,  # chữ game nằm ngang: bỏ bước xoay ảnh cho nhanh
                **_DET_SIZE,
                "Det.lang_type": LangDet.CH,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Det.model_type": ModelType.SMALL,
                "Rec.lang_type": LangRec(rec_lang),
                "Rec.ocr_version": OCRVersion(rec_version),
                "Rec.model_type": ModelType(rec_type),
            }
            if hw:
                folder = self._hw_folder()
                params["Rec.model_path"] = str(folder / "rec_korean_hw.onnx")
                params["Rec.rec_keys_path"] = str(folder / "ppocrv5_korean_dict.txt")
            try:
                eng = RapidOCR(params=params)
            except Exception as e:
                hint = " (lần đầu cần mạng để tải mô hình)" if lang not in BUNDLED_LANGS else ""
                raise RuntimeError(f"Không nạp được mô hình đọc chữ {lang}{hint}: {e}") from e
            if hw:  # để xem log biết truyện Hàn có dùng model viết tay không (laptop 24/12)
                log.info("Đã nạp model chữ Hàn viết tay cho truyện tranh: %s", folder.name)
            self._engines[lang] = eng
            return eng

    def _hw_folder(self) -> Path:
        return self._hw_dir or ko_hw_dir()

    def _hw_available(self) -> bool:
        """Model chữ Hàn viết tay dùng được chưa. Chưa có thì tải nền một lần (trong lúc tải,
        truyện vẫn đọc bằng model thường); tải hỏng thì cả phiên dùng model thường."""
        with self._lock:
            state = self._hw_state
            if state is None:
                if ko_hw_ready(self._hw_folder()):
                    self._hw_state = state = "ready"
                else:
                    self._hw_state = state = "loading"
                    threading.Thread(
                        target=self._download_hw, name="ko-hw-download", daemon=True
                    ).start()
        return state == "ready"

    def _download_hw(self) -> None:
        try:
            install_ko_hw(self._hw_folder(), self._fetch)
        except Exception as e:  # noqa: BLE001 - mạng, ổ đầy, sai mã: dùng model thường
            log.warning("Không tải được model chữ Hàn viết tay (%s), truyện dùng model thường", e)
            state = "failed"
        else:
            log.info("Đã tải model chữ Hàn viết tay vào %s", self._hw_folder())
            state = "ready"
        with self._lock:
            self._hw_state = state

    def recognize_comic(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        """Đọc chữ trong bong bóng truyện tranh. Tiếng Hàn: model học thêm chữ viết tay nếu đã
        có (chữ in nhỏ kiểu game thì model này kém hơn, nên chỉ dùng ở đây)."""
        code = self._check_lang(lang) if lang else self._default_lang
        if code == "ko" and self._hw_available():
            try:
                return self._read(image, "ko-hw", code)
            except RuntimeError as e:  # tệp model hỏng: quay về model thường cả phiên
                log.warning("Không nạp được model chữ Hàn viết tay: %s", e)
                with self._lock:
                    self._hw_state = "failed"
        return self.recognize(image, code)

    def recognize(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        code = self._check_lang(lang) if lang else self._default_lang
        return self._read(image, code, code)

    def _read(self, image: np.ndarray, engine: str, code: str) -> list[OcrLine]:
        if image.size == 0:
            return []
        result = self._engine(engine)(to_bgr(image))
        boxes = getattr(result, "boxes", None)
        txts = getattr(result, "txts", None) or ()
        scores = getattr(result, "scores", None) or ()
        if boxes is None or not len(txts):
            return []
        lines: list[OcrLine] = []
        for box, text, score in zip(boxes, txts, scores, strict=False):
            text = clean_cjk_spaces(str(text)).strip()
            if not text or float(score) < self._min_score:
                continue
            lines.append(OcrLine(text, polygon_rect(box), float(score), code))
        # Thứ tự đọc: trên xuống, trái sang
        lines.sort(key=lambda ln: (ln.rect.y, ln.rect.x))
        return lines

    def close(self) -> None:
        with self._lock:
            self._engines.clear()
