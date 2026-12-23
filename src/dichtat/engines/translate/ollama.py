"""Dịch ngay trên máy bằng một model ngôn ngữ nhỏ chạy qua Ollama (không cần mạng, không tốn lượt).

Ollama cài cho riêng người dùng, không cần quyền admin, tự chạy nền và mở API ở
http://127.0.0.1:11434 (docs.ollama.com/windows). App gọi /api/chat với `format` là JSON
schema để model trả đúng dạng {"translations": [{"id", "text"}]} như Gemini/Claude.

Dùng làm dự phòng khi Gemini hết lượt, báo bận hoặc mất mạng (FallbackTranslator), hoặc
chọn làm bộ dịch chính. Chất lượng thấp hơn Gemini; bản dịch dự phòng không ghi vào bộ nhớ
để lần sau Gemini dịch lại cho tốt hơn.

Chỉ dùng thư viện chuẩn (urllib), không thêm phụ thuộc.
"""

from __future__ import annotations

import json
import logging
import time
import urllib.error
import urllib.request
from collections.abc import Sequence

from dichtat.context.prompt import OUTPUT_SCHEMA, build_system_prompt, build_user_message
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.engines.translate.parsing import parse_translations

log = logging.getLogger(__name__)

DEFAULT_URL = "http://127.0.0.1:11434"
# Đo trên laptop RTX 3050 4 GB (23/12/2026): gemma4:e2b chạy 100% GPU, 0,9-1,7 s mỗi lượt,
# không sai nghĩa; qwen3.5:4b không vừa card, 2-4 s, dịch sai 1 câu.
DEFAULT_MODEL = "gemma4:e2b"


class OllamaTranslator:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_URL,
        timeout_s: float = 60.0,
        keep_alive: str = "30m",
    ) -> None:
        if not model.strip():
            raise ValueError("Chưa đặt tên model Ollama")
        self._model = model.strip()
        self._url = base_url.rstrip("/")
        self._timeout = timeout_s
        self._keep_alive = keep_alive
        self.last_ms = 0.0

    @property
    def model_id(self) -> str:
        return f"ollama:{self._model}"

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self._url + path,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = _error_text(e)
            if e.code == 404 or "not found" in detail.lower():
                raise TranslationError(
                    f"Máy chưa có model {self._model}. "
                    f"Mở cửa sổ lệnh chạy: ollama pull {self._model}"
                ) from e
            raise TranslationError(
                f"Ollama lỗi ({e.code}){': ' + detail if detail else ''}.",
                retryable=e.code >= 500,
                server_busy=e.code >= 500,
            ) from e
        except TimeoutError as e:
            raise TranslationError(
                "Bộ dịch trên máy chạy quá lâu.", retryable=True, server_busy=True
            ) from e
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                raise TranslationError(
                    "Bộ dịch trên máy chạy quá lâu.", retryable=True, server_busy=True
                ) from e
            raise TranslationError(
                "Chưa mở Ollama (bộ dịch trên máy). Mở Ollama từ menu Start rồi thử lại.",
                retryable=True,
                server_busy=True,
            ) from e
        except json.JSONDecodeError as e:
            raise TranslationError("Ollama trả dữ liệu không đọc được.") from e

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        if not segments:
            return {}
        system = build_system_prompt(ctx) + (
            "\n\nChỉ trả về JSON đúng schema: "
            + json.dumps(OUTPUT_SCHEMA, ensure_ascii=False, separators=(",", ":"))
        )
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": build_user_message(segments, ctx)},
            ],
            "format": OUTPUT_SCHEMA,
            "stream": False,
            "think": False,  # model có chế độ suy nghĩ: tắt để dịch nhanh
            "keep_alive": self._keep_alive,
            "options": {"temperature": 0},
        }
        t0 = time.perf_counter()
        data = self._post("/api/chat", body)
        self.last_ms = (time.perf_counter() - t0) * 1000
        content = (data.get("message") or {}).get("content") if isinstance(data, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise TranslationError("Bộ dịch trên máy không trả bản dịch.")
        return parse_translations(content, {s.region_id for s in segments})

    def available_models(self) -> list[str]:
        """Tên các model đã tải về máy (GET /api/tags)."""
        req = urllib.request.Request(self._url + "/api/tags", method="GET")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:  # noqa: S310
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise TranslationError("Chưa mở Ollama (bộ dịch trên máy).") from e
        return [m.get("name", "") for m in data.get("models", []) if isinstance(m, dict)]


def _error_text(e: urllib.error.HTTPError) -> str:
    try:
        raw = e.read().decode("utf-8", "replace")
        data = json.loads(raw)
        return str(data.get("error", raw)).strip()
    except Exception:  # noqa: BLE001
        return ""


class FallbackTranslator:
    """Gọi bộ dịch chính (Gemini); lỗi tạm thời thì dịch bằng bộ dịch trên máy.

    - Hết lượt trong ngày: bỏ qua bộ dịch chính 1 giờ rồi thử lại.
    - Quá giới hạn mỗi phút (429): bỏ qua theo số giây máy chủ đề nghị (tối thiểu 30 s).
    - Bận hoặc mất mạng: bỏ qua 30 s.
    Lỗi không thử lại được của bộ dịch chính (sai key) vẫn báo lên để người dùng sửa.
    `last_cacheable` = False khi bản dịch vừa rồi do bộ dịch dự phòng làm: không ghi bộ nhớ.
    """

    def __init__(
        self,
        primary: Translator,
        secondary: Translator,
        clock=time.monotonic,  # noqa: ANN001
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self._clock = clock
        self._skip_until = 0.0
        self.last_cacheable = True
        self.last_used = primary.model_id
        self.last_reason = ""

    @property
    def model_id(self) -> str:
        return self.primary.model_id

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        now = self._clock()
        if now >= self._skip_until:
            try:
                out = self.primary.translate(segments, ctx)
            except TranslationError as e:
                if not e.retryable:
                    raise
                self._skip_until = now + self._skip_for(e)
                self.last_reason = str(e)
                log.warning("Bộ dịch chính lỗi (%s), dùng bộ dịch trên máy", e)
            else:
                self.last_cacheable = True
                self.last_used = self.primary.model_id
                return out
        try:
            out = self.secondary.translate(segments, ctx)
        except TranslationError as e2:
            reason = f"{self.last_reason} " if self.last_reason else ""
            raise TranslationError(
                f"{reason}Bộ dịch trên máy cũng lỗi: {e2}",
                retryable=e2.retryable,
                server_busy=e2.server_busy,
            ) from e2
        self.last_cacheable = False
        self.last_used = self.secondary.model_id
        return out

    @staticmethod
    def _skip_for(e: TranslationError) -> float:
        if e.daily_quota:
            return 3600.0
        if e.retry_after_s:
            return max(30.0, e.retry_after_s)
        return 30.0
