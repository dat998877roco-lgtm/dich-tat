"""OCR bằng Windows.Media.Ocr qua PyWinRT (engine mặc định đề xuất).

Đã chạy SP-03 trên Windows 11 (21/12/2026), gói en-US: 63 ms/ảnh 1920x1020 (p50).
Chưa đo độ chính xác (cần ảnh game có đáp án). Tên API lấy từ type stub của các gói
winrt-Windows.Media.Ocr / Graphics.Imaging / Globalization 10.0.28000.3231.
Xác minh độ trễ và độ chính xác ở SP-03 bằng tools/spike_ocr.py.

Lưu ý:
- Ngôn ngữ OCR phụ thuộc gói ngôn ngữ đã cài trên Windows. Thiếu gói thì
  `WindowsOcr(lang)` báo lỗi kèm lệnh PowerShell cài thêm.
- recognize_async là thao tác bất đồng bộ của WinRT; mỗi instance giữ một
  event loop riêng, nên chỉ dùng instance từ MỘT luồng (luồng OCR).
- Chữ nhỏ được phóng to trước khi OCR, toạ độ trả về đã chia lại theo ảnh gốc.
"""

from __future__ import annotations

import asyncio
import re

import numpy as np

from dichtat.core.models import OcrLine, Rect

# Windows OCR trả tiếng Trung/Nhật có dấu cách giữa từng chữ: bỏ đi.
_CJK = r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uff00-\uffef]"
_CJK_SPACE = re.compile(rf"(?<={_CJK})\s+(?={_CJK})")

# Mã ngôn ngữ của app -> thẻ ngôn ngữ Windows
LANG_TAGS = {"en": "en-US", "zh": "zh-Hans-CN", "zh-tw": "zh-Hant-TW", "ja": "ja", "ko": "ko"}


def app_lang_from_tag(tag: str) -> str:
    """Thẻ ngôn ngữ Windows -> mã của app: en-US -> en, zh-Hans-CN -> zh, zh-Hant-TW -> zh-tw."""
    low = tag.lower()
    if low.startswith("zh-hant") or low in ("zh-tw", "zh-hk", "zh-mo"):
        return "zh-tw"
    return low.split("-")[0]


def install_hint(tag: str) -> str:
    return (
        "Chạy PowerShell với quyền Administrator: "
        f'Add-WindowsCapability -Online -Name "Language.OCR~~~{tag}~0.0.1.0"'
    )


def clean_cjk_spaces(text: str) -> str:
    return _CJK_SPACE.sub("", text)


def upscale_factor(height: int, min_height: int) -> int:
    """Hệ số phóng to (số nguyên) để ảnh cao ít nhất min_height px."""
    if height <= 0 or height >= min_height:
        return 1
    return min(4, -(-min_height // height))


class WindowsOcr:
    name = "windows"

    def __init__(self, lang: str | None = "en", min_height: int = 48) -> None:
        from winrt.windows.globalization import Language
        from winrt.windows.media.ocr import OcrEngine

        self._lang = lang
        self._min_height = min_height
        if lang is None:
            engine = OcrEngine.try_create_from_user_profile_languages()
            tag = "ngôn ngữ của tài khoản Windows"
        else:
            tag = LANG_TAGS.get(lang.lower(), lang)
            engine = OcrEngine.try_create_from_language(Language(tag))
        if engine is None:
            raise RuntimeError(f"Windows chưa có gói OCR cho {tag}. {install_hint(tag)}")
        self._engine = engine
        self._max_dim = int(OcrEngine.max_image_dimension)
        self._loop = asyncio.new_event_loop()

    @staticmethod
    def available_languages() -> list[str]:
        from winrt.windows.media.ocr import OcrEngine

        return [lang.language_tag for lang in OcrEngine.available_recognizer_languages]

    def recognize(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        from winrt.windows.graphics.imaging import (
            BitmapAlphaMode,
            BitmapPixelFormat,
            SoftwareBitmap,
        )

        bgra = _to_bgra(image)
        h, w = bgra.shape[:2]
        scale = upscale_factor(h, self._min_height)
        if max(h, w) * scale > self._max_dim:
            scale = 1
        if scale > 1:
            bgra = np.repeat(np.repeat(bgra, scale, axis=0), scale, axis=1)
        if max(bgra.shape[:2]) > self._max_dim:
            size = f"{bgra.shape[1]}x{bgra.shape[0]}"
            raise ValueError(f"Ảnh {size} vượt giới hạn {self._max_dim}px của Windows OCR")
        bgra = np.ascontiguousarray(bgra)
        bitmap = SoftwareBitmap.create_copy_from_buffer(
            memoryview(bgra).cast("B"),
            BitmapPixelFormat.BGRA8,
            bgra.shape[1],
            bgra.shape[0],
            BitmapAlphaMode.PREMULTIPLIED,
        )
        result = self._loop.run_until_complete(_await(self._engine.recognize_async(bitmap)))

        out: list[OcrLine] = []
        for line in result.lines:
            words = list(line.words)
            if not words:
                continue
            rect = _words_rect(words, scale)
            text = clean_cjk_spaces(line.text) if self._lang in ("zh", "ja", "zh-tw") else line.text
            out.append(OcrLine(text=text, rect=rect, lang=self._lang))
        return out

    def close(self) -> None:
        self._loop.close()


async def _await(op):  # noqa: ANN001, ANN202
    return await op


def _to_bgra(image: np.ndarray) -> np.ndarray:
    if image.dtype != np.uint8:
        raise ValueError("Ảnh OCR phải là uint8")
    if image.ndim == 2:
        gray = image[:, :, None]
        return np.concatenate([gray, gray, gray, np.full_like(gray, 255)], axis=2)
    if image.ndim == 3 and image.shape[2] == 4:
        return image
    if image.ndim == 3 and image.shape[2] == 3:
        alpha = np.full(image.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.concatenate([image, alpha], axis=2)
    raise ValueError(f"Ảnh không hợp lệ: shape={image.shape}")


def _words_rect(words, scale: int) -> Rect:  # noqa: ANN001
    x0 = min(w.bounding_rect.x for w in words)
    y0 = min(w.bounding_rect.y for w in words)
    x1 = max(w.bounding_rect.x + w.bounding_rect.width for w in words)
    y1 = max(w.bounding_rect.y + w.bounding_rect.height for w in words)
    return Rect(
        int(x0 // scale),
        int(y0 // scale),
        max(1, int(round((x1 - x0) / scale))),
        max(1, int(round((y1 - y0) / scale))),
    )
