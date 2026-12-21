"""Dịch bằng Claude API (SP-05, TR-01).

- Gom nhiều đoạn vào một lần gọi, trả JSON theo id (structured outputs).
- System prompt (hướng dẫn + từ điển) được đánh dấu prompt cache.
- Bật fallback phía server khi model từ chối (refusal).
- Timeout ngắn vì đây là dịch thời gian thực; SDK tự retry lỗi tạm thời.

API key lấy từ tham số, nếu không có thì theo dichtat.config.resolve_api_key()
(DICHTAT_ANTHROPIC_API_KEY, tệp ~/.dichtat/anthropic_api_key, rồi mặc định của SDK).
Không ghi key ra log.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence

import anthropic

from dichtat.config import resolve_api_key
from dichtat.context.prompt import OUTPUT_SCHEMA, build_system_prompt, build_user_message
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeTranslator:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        effort: str = "low",
        timeout_s: float = 20.0,
        max_retries: int = 2,
        max_tokens: int = 8000,
        client: anthropic.Anthropic | None = None,
    ) -> None:
        if effort not in {"low", "medium", "high", "xhigh", "max"}:
            raise ValueError(f"effort không hợp lệ: {effort}")
        self._model = model
        self._effort = effort
        self._max_tokens = max_tokens
        self.last_usage: dict[str, int] = {}
        if client is None:
            client = anthropic.Anthropic(
                api_key=api_key if api_key is not None else resolve_api_key(),
                timeout=timeout_s,
                max_retries=max_retries,
            )
        self._client = client

    @property
    def model_id(self) -> str:
        return self._model

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        if not segments:
            return {}
        try:
            response = self._client.beta.messages.create(
                model=self._model,
                max_tokens=self._max_tokens,
                betas=[_FALLBACK_BETA],
                fallbacks="default",
                system=[
                    {
                        "type": "text",
                        "text": build_system_prompt(ctx),
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                output_config={
                    "effort": self._effort,
                    "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
                },
                messages=[{"role": "user", "content": build_user_message(segments, ctx)}],
            )
        except anthropic.AuthenticationError as e:
            raise TranslationError("API key không hợp lệ. Kiểm tra lại trong Cài đặt.") from e
        except anthropic.PermissionDeniedError as e:
            raise TranslationError("API key không có quyền dùng model này.") from e
        except anthropic.NotFoundError as e:
            raise TranslationError(f"Không tìm thấy model {self._model}.") from e
        except anthropic.RateLimitError as e:
            raise TranslationError("Vượt giới hạn tốc độ API, thử lại sau.", retryable=True) from e
        except anthropic.APITimeoutError as e:
            raise TranslationError("Dịch quá thời gian chờ.", retryable=True) from e
        except anthropic.APIConnectionError as e:
            raise TranslationError("Không kết nối được máy chủ dịch.", retryable=True) from e
        except anthropic.APIStatusError as e:
            retryable = e.status_code >= 500
            raise TranslationError(f"Lỗi API ({e.status_code}).", retryable=retryable) from e

        if response.stop_reason == "refusal":
            raise TranslationError("Model từ chối dịch đoạn này.")
        if response.stop_reason == "max_tokens":
            raise TranslationError("Bản dịch bị cắt do vượt max_tokens; giảm số đoạn mỗi lô.")

        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise TranslationError("Phản hồi không có nội dung.")
        usage = response.usage
        self.last_usage = {
            "input": usage.input_tokens,
            "cache_read": getattr(usage, "cache_read_input_tokens", None) or 0,
            "cache_write": getattr(usage, "cache_creation_input_tokens", None) or 0,
            "output": usage.output_tokens,
        }
        log.debug(
            "claude usage in=%s cache_read=%s out=%s",
            usage.input_tokens,
            getattr(usage, "cache_read_input_tokens", None),
            usage.output_tokens,
        )
        return parse_translations(text, {s.region_id for s in segments})


def parse_translations(raw: str, expected_ids: set[int]) -> dict[int, str]:
    """Đọc JSON trả về, bỏ id lạ và bản dịch rỗng."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as e:
        raise TranslationError("Phản hồi JSON không hợp lệ.") from e
    items = data.get("translations") if isinstance(data, dict) else None
    if not isinstance(items, list):
        raise TranslationError("Phản hồi thiếu trường translations.")
    out: dict[int, str] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        rid, txt = item.get("id"), item.get("text")
        if isinstance(rid, int) and rid in expected_ids and isinstance(txt, str) and txt.strip():
            out[rid] = txt
    return out
