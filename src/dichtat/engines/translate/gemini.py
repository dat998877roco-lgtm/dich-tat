"""Dịch bằng Gemini API (google-genai 3.12), dùng được với bậc miễn phí của Google AI Studio.

- Cùng prompt và định dạng JSON với bộ dịch Claude (context/prompt.py).
- Ép JSON bằng response_mime_type + response_json_schema.
- Bậc miễn phí có giới hạn số lần gọi mỗi phút/ngày (xem trong AI Studio) và Google
  được dùng dữ liệu gửi lên để cải thiện sản phẩm: không dịch nội dung nhạy cảm.

Mã model đổi thường xuyên: chạy tools/check_gemini.py để xem model nào key dùng được.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence
from typing import Any

from dichtat.config import resolve_api_key
from dichtat.context.prompt import OUTPUT_SCHEMA, build_system_prompt, build_user_message
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.parsing import parse_translations

log = logging.getLogger(__name__)

# Theo trang "Latest Gemini models" (aistudio.google.com/docs/latest-model, đọc 23/12/2026):
# gemini-3.5-flash-lite là lựa chọn nhanh nhất, chi phí thấp. Đã chạy được với key miễn phí (23/12).
DEFAULT_MODEL = "gemini-3.5-flash-lite"
# Model dự phòng khi model chính báo bận (503) hoặc hết lượt ngày. Chạy được với key
# miễn phí (23/12).
DEFAULT_FALLBACK_MODEL = "gemini-3.1-flash-lite"
# Hạn mức ngày của bậc miễn phí tính riêng từng model (quotaId "...PerDayPerProjectPerModel").
# Model chính hết lượt ngày thì dùng model dự phòng trong khoảng này rồi mới thử lại model chính
# (một lượt thử mỗi giờ: rẻ, và không kẹt cả ngày nếu Google báo hết lượt chưa chính xác).
PRIMARY_DAILY_SKIP_S = 3600.0
# Mốc "model chính hết lượt ngày" dùng chung giữa các bộ dịch trong app (mỗi lần bật một chế
# độ lại tạo bộ dịch mới: trước 24/12 lần nào cũng gọi thử model đã hết lượt, tốn một lượt chờ
# và ghi lại cảnh báo). Khoá theo (model, đồng hồ) để bài kiểm thử dùng đồng hồ giả không lẫn.
_SHARED_SKIP: dict[tuple[str, Any], float] = {}
THINKING_LEVELS = ("minimal", "low", "medium", "high")


def _strip_additional_properties(schema: Any) -> Any:
    """Bỏ additionalProperties để tránh model/phiên bản API không hỗ trợ từ khoá này."""
    if isinstance(schema, dict):
        return {
            k: _strip_additional_properties(v)
            for k, v in schema.items()
            if k != "additionalProperties"
        }
    if isinstance(schema, list):
        return [_strip_additional_properties(v) for v in schema]
    return schema


GEMINI_SCHEMA = _strip_additional_properties(OUTPUT_SCHEMA)


_RETRY_IN = re.compile(r"retry in ([0-9]+(?:\.[0-9]+)?)\s*s", re.IGNORECASE)
_RETRY_DELAY = re.compile(r"retrydelay['\"]?\s*[:=]\s*['\"]?([0-9]+(?:\.[0-9]+)?)s", re.IGNORECASE)


def parse_retry_after(text: str) -> float | None:
    """Số giây Gemini đề nghị đợi, lấy từ 'Please retry in 37.1s' hoặc RetryInfo.retryDelay."""
    for pattern in (_RETRY_DELAY, _RETRY_IN):
        m = pattern.search(text)
        if m:
            return float(m.group(1))
    return None


def map_api_error(
    code: int, status: str | None, message: str | None, model: str, details: object = None
) -> TranslationError:
    """Đổi lỗi HTTP của Gemini thành thông báo tiếng Việt. Không đưa key vào thông báo."""
    text = f"{status or ''} {message or ''}".lower()
    if code == 429 or "resource_exhausted" in text:
        full = f"{message or ''} {details or ''}"
        if "perday" in full.replace(" ", "").lower():
            return TranslationError(
                f"Đã hết lượt gọi miễn phí trong ngày của {model}. Ngày mai sẽ có lượt mới; "
                "câu đã dịch trước đó vẫn hiện được.",
                retryable=True,
                daily_quota=True,
            )
        return TranslationError(
            "Hết lượt miễn phí của Gemini hoặc gọi quá nhanh. Đợi một lúc rồi thử lại.",
            retryable=True,
            retry_after_s=parse_retry_after(full),
        )
    if "api key" in text or "api_key" in text:
        return TranslationError(
            "API key Gemini không hợp lệ. Bấm 'Nhập key Gemini' để nhập lại.", fatal=True
        )
    if code in (401, 403):
        return TranslationError(
            "Key Gemini không có quyền dùng model này hoặc chưa bật API.", fatal=True
        )
    if code == 404:
        return TranslationError(
            f"Không tìm thấy model {model}. Chạy tools/check_gemini.py để xem model dùng được.",
            fatal=True,
        )
    if code >= 500:
        return TranslationError(
            f"Máy chủ Gemini lỗi ({code}), thử lại sau.", retryable=True, server_busy=True
        )
    detail = (message or status or "").strip()
    return TranslationError(f"Lỗi Gemini ({code}){': ' + detail if detail else ''}.")


class GeminiTranslator:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        timeout_s: float = 20.0,
        thinking_level: str | None = None,
        client: Any = None,
        fallback_model: str | None = None,
        fallback_timeout_s: float = 10.0,
        clock=time.monotonic,  # noqa: ANN001
    ) -> None:
        if thinking_level is not None and thinking_level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level không hợp lệ: {thinking_level}")
        self._model = model
        self._fallback = fallback_model if fallback_model and fallback_model != model else None
        # Gemini từ chối deadline dưới 10 s (400 "Minimum allowed deadline is 10s", gặp 23/12).
        self._fallback_timeout_ms = int(max(10.0, fallback_timeout_s) * 1000)
        self._thinking_level = thinking_level
        self._clock = clock
        self._skip_key = (model, clock)  # model chính hết lượt ngày: tới mốc này dùng dự phòng
        self.last_usage: dict[str, int] = {}
        if client is None:
            from google import genai
            from google.genai import types

            key = api_key if api_key is not None else resolve_api_key("gemini")
            if not key:
                raise TranslationError(
                    "Chưa có API key Gemini. Bấm 'Nhập key Gemini' trong cửa sổ chính.",
                    fatal=True,
                )
            client = genai.Client(
                api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
            )
        self._client = client

    @property
    def _primary_skip_until(self) -> float:
        return _SHARED_SKIP.get(self._skip_key, 0.0)

    @property
    def model_id(self) -> str:
        return f"gemini:{self._model}"

    def _config(self, ctx: TranslationContext, timeout_ms: int | None = None):  # noqa: ANN202
        from google.genai import types

        thinking = None
        if self._thinking_level:
            thinking = types.ThinkingConfig(thinking_level=self._thinking_level.upper())
        return types.GenerateContentConfig(
            system_instruction=build_system_prompt(ctx),
            response_mime_type="application/json",
            response_json_schema=GEMINI_SCHEMA,
            thinking_config=thinking,
            http_options=types.HttpOptions(timeout=timeout_ms) if timeout_ms else None,
        )

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        """Dịch bằng model chính; model chính báo bận (5xx) thì thử ngay model dự phòng.

        Model chính hết lượt miễn phí trong ngày thì chuyển sang model dự phòng (hạn mức riêng)
        trong PRIMARY_DAILY_SKIP_S giây, thay vì rơi xuống bộ dịch trên máy kém hơn.

        Bản dịch của model dự phòng vẫn ghi cache dưới tên model chính: cùng prompt,
        chất lượng gần nhau, và người dùng không phải dịch lại khi model chính hết bận.
        """
        if not segments:
            return {}
        if self._fallback and self._clock() < self._primary_skip_until:
            # Lỗi của model dự phòng (kể cả hết lượt ngày) báo nguyên trạng cho FallbackTranslator.
            return self._translate_with(self._fallback, segments, ctx)
        try:
            return self._translate_with(self._model, segments, ctx)
        except TranslationError as e:
            from google.genai import errors

            if e.daily_quota and self._fallback and isinstance(e.__cause__, errors.APIError):
                _SHARED_SKIP[self._skip_key] = self._clock() + PRIMARY_DAILY_SKIP_S
                log.warning(
                    "%s hết lượt miễn phí trong ngày, dùng %s trong %.0f phút",
                    self._model,
                    self._fallback,
                    PRIMARY_DAILY_SKIP_S / 60,
                )
                return self._translate_with(self._fallback, segments, ctx)
            # Chỉ khi máy chủ trả 5xx; mất mạng/quá giờ thì model khác cũng không cứu được.
            if not (e.server_busy and self._fallback and isinstance(e.__cause__, errors.APIError)):
                raise
            log.warning("%s báo bận, thử model dự phòng %s", self._model, self._fallback)
            try:
                # Thời gian chờ ngắn hơn: đã mất một lượt, không để người dùng đợi thêm 20 s.
                return self._translate_with(
                    self._fallback, segments, ctx, timeout_ms=self._fallback_timeout_ms
                )
            except TranslationError as e2:
                # Model dự phòng lỗi kiểu gì cũng báo lỗi "bận" của model chính (thử lại được),
                # để FallbackTranslator chuyển tiếp sang bộ dịch trên máy thay vì dừng hẳn.
                log.warning("Model dự phòng %s cũng lỗi: %s", self._fallback, e2)
                raise TranslationError(str(e), retryable=True, server_busy=True) from e2

    def _translate_with(
        self,
        model: str,
        segments: Sequence[Segment],
        ctx: TranslationContext,
        timeout_ms: int | None = None,
    ) -> dict[int, str]:
        from google.genai import errors

        try:
            response = self._client.models.generate_content(
                model=model,
                contents=build_user_message(segments, ctx),
                config=self._config(ctx, timeout_ms),
            )
        except errors.APIError as e:
            raise map_api_error(
                int(e.code or 0), e.status, e.message, model, getattr(e, "details", None)
            ) from e
        except Exception as e:  # lỗi mạng của httpx/requests: không phụ thuộc thư viện cụ thể
            name = type(e).__name__.lower()
            if "timeout" in name:
                raise TranslationError(
                    "Dịch quá thời gian chờ.", retryable=True, server_busy=True
                ) from e
            if any(s in name for s in ("connect", "network", "transport", "protocol")):
                raise TranslationError(
                    "Không kết nối được máy chủ Gemini.", retryable=True, server_busy=True
                ) from e
            raise

        text = _response_text(response)
        if not text:
            reason = _finish_reason(response)
            raise TranslationError(f"Gemini không trả bản dịch{f' ({reason})' if reason else ''}.")
        usage = getattr(response, "usage_metadata", None)
        if usage is not None:
            self.last_usage = {
                "input": usage.prompt_token_count or 0,
                "output": usage.candidates_token_count or 0,
                "thinking": usage.thoughts_token_count or 0,
            }
        return parse_translations(text, {s.region_id for s in segments})


def _response_text(response: Any) -> str | None:
    try:
        return response.text
    except Exception:  # noqa: BLE001 - .text báo lỗi khi phản hồi bị chặn
        return None


def _finish_reason(response: Any) -> str | None:
    feedback = getattr(response, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        return f"bị chặn: {feedback.block_reason}"
    candidates = getattr(response, "candidates", None) or []
    if candidates and getattr(candidates[0], "finish_reason", None):
        return f"finish_reason={candidates[0].finish_reason}"
    return None
