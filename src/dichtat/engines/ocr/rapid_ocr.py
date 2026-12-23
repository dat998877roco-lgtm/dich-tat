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
"""

from __future__ import annotations

import logging
import threading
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

    def __init__(self, lang: str | None = "ja", min_score: float = 0.5) -> None:
        if not is_available():
            raise RuntimeError(
                "Chưa cài bộ đọc chữ RapidOCR. Trong thư mục app chạy: "
                ".venv\\Scripts\\pip install rapidocr onnxruntime"
            )
        self._default_lang = self._check_lang(lang or "ja")
        self._min_score = min_score
        self._engines: dict[str, Any] = {}
        self._lock = threading.Lock()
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

            rec_lang, rec_version, rec_type = _REC_MODELS[lang]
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
            try:
                eng = RapidOCR(params=params)
            except Exception as e:
                hint = " (lần đầu cần mạng để tải mô hình)" if lang not in BUNDLED_LANGS else ""
                raise RuntimeError(f"Không nạp được mô hình đọc chữ {lang}{hint}: {e}") from e
            self._engines[lang] = eng
            return eng

    def recognize(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        code = self._check_lang(lang) if lang else self._default_lang
        if image.size == 0:
            return []
        result = self._engine(code)(to_bgr(image))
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
