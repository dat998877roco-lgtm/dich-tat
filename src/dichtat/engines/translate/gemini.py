"""Dịch bằng Gemini API (google-genai 3.12), dùng được với bậc miễn phí của Google AI Studio.

- Cùng prompt và định dạng JSON với bộ dịch Claude (context/prompt.py).
- Ép JSON bằng response_mime_type + response_json_schema.
- Bậc miễn phí có giới hạn số lần gọi mỗi phút/ngày (xem trong AI Studio) và Google
  được dùng dữ liệu gửi lên để cải thiện sản phẩm: không dịch nội dung nhạy cảm.

Mã model đổi thường xuyên: chạy tools/check_gemini.py để xem model nào key dùng được.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from dichtat.config import resolve_api_key
from dichtat.context.prompt import OUTPUT_SCHEMA, build_system_prompt, build_user_message
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.parsing import parse_translations

log = logging.getLogger(__name__)

# Theo trang "Latest Gemini models" (aistudio.google.com/docs/latest-model, đọc 23/12/2026):
# gemini-3.5-flash-lite là lựa chọn nhanh nhất, chi phí thấp. Chưa xác nhận có trong bậc miễn phí.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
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


def map_api_error(
    code: int, status: str | None, message: str | None, model: str
) -> TranslationError:
    """Đổi lỗi HTTP của Gemini thành thông báo tiếng Việt. Không đưa key vào thông báo."""
    text = f"{status or ''} {message or ''}".lower()
    if code == 429 or "resource_exhausted" in text:
        return TranslationError(
            "Hết lượt miễn phí của Gemini hoặc gọi quá nhanh. Đợi một lúc rồi thử lại.",
            retryable=True,
        )
    if "api key" in text or "api_key" in text:
        return TranslationError("API key Gemini không hợp lệ. Bấm 'Nhập key Gemini' để nhập lại.")
    if code in (401, 403):
        return TranslationError("Key Gemini không có quyền dùng model này hoặc chưa bật API.")
    if code == 404:
        return TranslationError(
            f"Không tìm thấy model {model}. Chạy tools/check_gemini.py để xem model dùng được."
        )
    if code >= 500:
        return TranslationError(f"Máy chủ Gemini lỗi ({code}), thử lại sau.", retryable=True)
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
    ) -> None:
        if thinking_level is not None and thinking_level not in THINKING_LEVELS:
            raise ValueError(f"thinking_level không hợp lệ: {thinking_level}")
        self._model = model
        self._thinking_level = thinking_level
        self.last_usage: dict[str, int] = {}
        if client is None:
            from google import genai
            from google.genai import types

            key = api_key if api_key is not None else resolve_api_key("gemini")
            if not key:
                raise TranslationError(
                    "Chưa có API key Gemini. Bấm 'Nhập key Gemini' trong cửa sổ chính."
                )
            client = genai.Client(
                api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
            )
        self._client = client

    @property
    def model_id(self) -> str:
        return f"gemini:{self._model}"

    def _config(self, ctx: TranslationContext):  # noqa: ANN202
        from google.genai import types

        thinking = None
        if self._thinking_level:
            thinking = types.ThinkingConfig(thinking_level=self._thinking_level.upper())
        return types.GenerateContentConfig(
            system_instruction=build_system_prompt(ctx),
            response_mime_type="application/json",
            response_json_schema=GEMINI_SCHEMA,
            thinking_config=thinking,
        )

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        if not segments:
            return {}
        from google.genai import errors

        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=build_user_message(segments, ctx),
                config=self._config(ctx),
            )
        except errors.APIError as e:
            raise map_api_error(int(e.code or 0), e.status, e.message, self._model) from e
        except Exception as e:  # lỗi mạng của httpx/requests: không phụ thuộc thư viện cụ thể
            name = type(e).__name__.lower()
            if "timeout" in name:
                raise TranslationError("Dịch quá thời gian chờ.", retryable=True) from e
            if any(s in name for s in ("connect", "network", "transport", "protocol")):
                raise TranslationError("Không kết nối được máy chủ Gemini.", retryable=True) from e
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
