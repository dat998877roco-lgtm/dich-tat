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

import contextlib
import http.client
import io
import json
import logging
import socket
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import replace

from dichtat.context.address import (
    ADDRESS_SCHEMA,
    ADDRESS_SYSTEM,
    build_address_message,
    parse_address,
)
from dichtat.context.prompt import OUTPUT_SCHEMA, build_system_prompt, build_user_message
from dichtat.core.models import Address, Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.engines.translate.dates import western_years
from dichtat.engines.translate.idioms_cjk import plain_source
from dichtat.engines.translate.keep_names import terms
from dichtat.engines.translate.keep_numbers import convert
from dichtat.engines.translate.letter_case import calm_shout, shout_back
from dichtat.engines.translate.parsing import Translations, parse_numbered
from dichtat.engines.translate.phrases import radio_calls

log = logging.getLogger(__name__)

CANCEL_CHECK_S = 0.5
DEFAULT_URL = "http://127.0.0.1:11434"
# Đo trên laptop RTX 3050 4 GB (23/12/2026): gemma4:e2b chạy 100% GPU, 0,9-1,7 s mỗi lượt,
# không sai nghĩa; qwen3.5:4b không vừa card, 2-4 s, dịch sai 1 câu.
DEFAULT_MODEL = "gemma4:e2b"
# Số luồng CPU Ollama dùng khi dịch. Mặc định của Ollama trên laptop (i5-11300H) làm llama-server
# chiếm ~49% CPU cả máy dù model chạy trên card đồ họa; 2 luồng còn 24% CPU, chậm hơn ~1/3
# (41 -> 30 token/s, đo 24/12). Đổi số này làm Ollama nạp lại model (10-20 s), nên mọi lượt gọi
# phải dùng cùng một số. None: để Ollama tự chọn.
DEFAULT_THREADS = 2
# Trần số token model được viết mỗi lượt (options.num_predict), theo độ dài chữ gửi đi. Laptop
# 25/12, Master Duel: mẩu OCR rác "'_æy_2.E2_" gửi riêng làm gemma4:e2b thoát khỏi JSON rồi lặp
# mãi dấu ``` (schema `format` không chặn được): treo tới hết 60 s, cả bài thông báo không được
# dịch. Gửi lại với trần 700 token: dừng sau 19,8 s. Bản dịch tiếng Việt dài 1-4 lần chữ gốc (chữ
# Hán dài nhất), mỗi token chừng 3 ký tự: 4 token cho mỗi ký tự gốc là dư hơn gấp đôi, đủ chỗ cho
# cả mục `names` khi tự nhớ tên; cộng phần vỏ JSON mỗi đoạn và cả lượt.
PREDICT_BASE = 64
PREDICT_PER_SEGMENT = 40
PREDICT_PER_CHAR = 4
ADDRESS_MAX_TOKENS = 160  # hỏi cách xưng hô: trả lời dài chừng 70 token


def predict_cap(segments: Sequence[Segment]) -> int:
    """Số token tối đa cho câu trả lời của một lượt dịch `segments`."""
    return PREDICT_BASE + sum(
        PREDICT_PER_SEGMENT + PREDICT_PER_CHAR * len(s.text) for s in segments
    )


# Câu trả lời dài {"translations": [{"id": 0, "text": "..."}]} viết xuống dòng, thụt lề: chỉ khoảng
# một phần ba số token là bản dịch, phần còn lại là khung. Dạng này một dòng, mỗi đoạn một khóa.
_REPLY_RULE = (
    "\n\nChỉ trả về JSON trên một dòng, không xuống dòng, không thụt lề. Mỗi khóa là id, giá trị "
    'là bản dịch của đoạn đó. Ví dụ với hai đoạn id 0 và 1: {"0":"bản dịch đoạn 0","1":"bản dịch '
    'đoạn 1"}. Khi được dặn ghi tên riêng thì thêm "names":[{"src":"tên gốc","vi":"cách viết"}].'
)


def reply_schema(count: int, names: bool) -> dict[str, object]:
    """Schema câu trả lời cho `count` đoạn: đủ các khóa "0", "1"... thì mới hợp lệ."""
    keys = [str(i) for i in range(count)]
    properties: dict[str, object] = {k: {"type": "string"} for k in keys}
    if names:
        properties["names"] = OUTPUT_SCHEMA["properties"]["names"]
    return {
        "type": "object",
        "properties": properties,
        "required": keys,
        "additionalProperties": False,
    }


class OllamaTranslator:
    name_reading_langs = ("ja",)  # hay đọc sai tên người Nhật: service gửi kèm cách đọc tra bảng

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_URL,
        timeout_s: float = 60.0,
        keep_alive: str = "30m",
        num_thread: int | None = DEFAULT_THREADS,
    ) -> None:
        if not model.strip():
            raise ValueError("Chưa đặt tên model Ollama")
        self._model = model.strip()
        self._options: dict = {"temperature": 0}
        if num_thread is not None and 0 < num_thread <= 64:
            self._options["num_thread"] = int(num_thread)
        self._url = base_url.rstrip("/")
        self._timeout = timeout_s
        self._keep_alive = keep_alive
        self.last_ms = 0.0
        # Hỏi nửa giây một lần khi đang chờ trả lời: True thì cắt kết nối, Ollama ngừng tính ngay.
        self.cancelled: Callable[[], bool] | None = None

    @property
    def model_id(self) -> str:
        return f"ollama:{self._model}"

    def _open(self, req: urllib.request.Request) -> bytes:
        if self.cancelled is None:
            with urllib.request.urlopen(req, timeout=self._timeout) as resp:  # noqa: S310
                return resp.read()
        if self.cancelled():
            raise TranslationError("Đã dừng lượt dịch.")
        conn = http.client.HTTPConnection(req.host, timeout=self._timeout)
        done, cut = threading.Event(), threading.Event()
        try:
            conn.request("POST", req.selector, req.data, dict(req.header_items()))
            sock = conn.sock

            def watch() -> None:
                while not done.wait(CANCEL_CHECK_S):
                    if self.cancelled():
                        cut.set()
                        with contextlib.suppress(OSError):
                            sock.shutdown(socket.SHUT_RDWR)
                        # Trên Windows, shutdown không đánh thức lệnh đọc đang chờ: đóng hẳn.
                        with contextlib.suppress(OSError):
                            socket.close(sock.detach())
                        return

            threading.Thread(target=watch, daemon=True).start()
            resp = conn.getresponse()
            raw = resp.read()
            if cut.is_set():
                raise TranslationError("Đã dừng lượt dịch.")
            if resp.status >= 400:
                raise urllib.error.HTTPError(
                    req.full_url, resp.status, resp.reason, resp.headers, io.BytesIO(raw)
                )
            return raw
        except (TimeoutError, urllib.error.HTTPError):
            raise
        except (OSError, http.client.HTTPException) as e:
            if cut.is_set():
                raise TranslationError("Đã dừng lượt dịch.") from e
            raise urllib.error.URLError(e) from e
        finally:
            done.set()
            conn.close()

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self._url + path,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            return json.loads(self._open(req).decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = _error_text(e)
            if e.code == 404 or "not found" in detail.lower():
                raise TranslationError(
                    f"Máy chưa có model {self._model}. "
                    f"Mở cửa sổ lệnh chạy: ollama pull {self._model}",
                    fatal=True,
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
        lang = ctx.source_lang or ""
        if lang == "en" and ctx.target_lang == "vi" and not ctx.retry_note:
            calls = {s.region_id: t for s in segments if (t := radio_calls(s.text))}
            if calls:
                rest = [s for s in segments if s.region_id not in calls]
                return {**calls, **self.translate(rest, ctx)}
        names = terms(ctx.glossary, ctx.known_names)
        sources = {s.region_id: s.text for s in segments}
        if lang == "en":  # "ALL THESE SKELETONS": model nhỏ ghép tiếng vô nghĩa ("XƯ KÉT")
            segments = [replace(s, text=calm_shout(s.text, names)) for s in segments]
        # Model nhỏ dịch thành ngữ Nhật, Hàn theo mặt chữ ("足を引っ張るな" ra "Đừng kéo chân"),
        # để nguyên niên hiệu ("năm Showa 60").
        segments = [
            replace(
                s,
                text=plain_source(convert(western_years(s.text, lang), names), lang, draft=False),
            )
            for s in segments
        ]
        # Đánh số lại từ 0: khóa ngắn, và schema buộc model trả đủ từng dòng.
        ids = [s.region_id for s in segments]
        segments = [replace(s, region_id=i) for i, s in enumerate(segments)]
        schema = reply_schema(len(segments), ctx.learn_names)
        system = build_system_prompt(ctx) + _REPLY_RULE
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": build_user_message(segments, ctx)},
            ],
            "format": schema,
            "stream": False,
            "think": False,  # model có chế độ suy nghĩ: tắt để dịch nhanh
            "keep_alive": self._keep_alive,
            # num_predict đổi theo từng lượt không làm Ollama nạp lại model (khác num_thread).
            "options": {**self._options, "num_predict": predict_cap(segments)},
        }
        t0 = time.perf_counter()
        data = self._post("/api/chat", body)
        self.last_ms = (time.perf_counter() - t0) * 1000
        if isinstance(data, dict) and data.get("done_reason") == "length":
            # Chạm trần: model lặp chữ hoặc viết lan man, câu trả lời bị cắt dở. Gọi lại y như
            # vậy cũng hỏng: báo lỗi không thử lại, vòng dịch tính đây là một lần thử của đoạn.
            log.warning(
                "Ollama viết quá %d token cho %d đoạn, bỏ lượt này",
                body["options"]["num_predict"],
                len(segments),
            )
            raise TranslationError("Bộ dịch trên máy trả lời dài bất thường, bỏ qua lượt này.")
        content = (data.get("message") or {}).get("content") if isinstance(data, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise TranslationError("Bộ dịch trên máy không trả bản dịch.")
        out = parse_numbered(content, len(segments))
        return Translations(
            {ids[i]: shout_back(sources[ids[i]], t) if lang == "en" else t for i, t in out.items()},
            names=out.names,
        )

    def find_address(self, lines: Sequence[tuple[int, str]]) -> tuple[Address, Address] | None:
        """Hỏi riêng một lượt: hai người (1 và 2) trong các câu gốc này xưng hô với nhau thế nào.
        None khi model không chắc hoặc lỗi: dịch tiếp như khi không biết."""
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": ADDRESS_SYSTEM},
                {"role": "user", "content": build_address_message(lines)},
            ],
            "format": ADDRESS_SCHEMA,
            "stream": False,
            "think": False,
            "keep_alive": self._keep_alive,
            "options": {**self._options, "num_predict": ADDRESS_MAX_TOKENS},
        }
        try:
            data = self._post("/api/chat", body)
            return parse_address(json.loads((data.get("message") or {}).get("content") or ""))
        except (TranslationError, ValueError, AttributeError) as e:
            log.info("Không hỏi được cách xưng hô từ model trên máy: %s", e)
            return None

    def unload(self) -> None:
        """Trả bộ nhớ card đồ hoạ ngay, không chờ hết `keep_alive`. Chưa nạp thì không làm gì."""
        self._post("/api/generate", {"model": self._model, "keep_alive": 0})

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


class _Call:
    """Một lượt dịch chạy ở luồng riêng (luồng nền: thoát app không phải đợi máy chủ treo)."""

    def __init__(
        self,
        fn: Callable[[Sequence[Segment], TranslationContext], dict[int, str]],
        segments: Sequence[Segment],
        ctx: TranslationContext,
        signal: threading.Event,
    ) -> None:
        self.done = threading.Event()
        self.out: dict[int, str] | None = None
        self.err: BaseException | None = None
        self._signal = signal
        self._lock = threading.Lock()
        self._callbacks: list[Callable[[_Call], None]] = []
        threading.Thread(
            target=self._run, args=(fn, segments, ctx), daemon=True, name="dichtat-dich"
        ).start()

    def _run(self, fn, segments, ctx) -> None:  # noqa: ANN001
        try:
            self.out = fn(segments, ctx)
        except BaseException as e:  # noqa: BLE001 - chuyển cho luồng gọi xử lý
            self.err = e
        with self._lock:
            self.done.set()
            callbacks = list(self._callbacks)
        self._signal.set()
        for cb in callbacks:
            cb(self)

    def then(self, cb: Callable[[_Call], None]) -> None:
        """Gọi `cb` khi xong (ngay lập tức nếu đã xong)."""
        with self._lock:
            if not self.done.is_set():
                self._callbacks.append(cb)
                return
        cb(self)


class FallbackTranslator:
    """Gọi bộ dịch chính (Gemini); lỗi tạm thời thì dịch bằng bộ dịch trên máy.

    - Hết lượt trong ngày: bỏ qua bộ dịch chính 1 giờ rồi thử lại.
    - Quá giới hạn mỗi phút (429): bỏ qua theo số giây máy chủ đề nghị (tối thiểu 30 s).
    - Bận hoặc mất mạng: bỏ qua 30 s, lỗi liên tiếp thì 60, 120... tối đa 5 phút.
    - Bộ dịch chính chưa trả lời sau `hedge_s` giây (mạng chập chờn, máy chủ treo tới 20 s):
      dịch song song bằng bộ dịch trên máy, bên nào xong trước thì dùng (cùng xong thì ưu tiên
      bộ dịch chính). Lượt gọi chính còn treo thì lượt sau dùng thẳng bộ dịch trên máy.
    Lỗi cài đặt của bộ dịch chính (sai key, sai model) vẫn báo lên để người dùng sửa. Lỗi chỉ
    hỏng một lượt (bị chặn nội dung, phản hồi hỏng) thì lượt đó dùng bộ dịch trên máy.
    `last_cacheable` = False khi bản dịch vừa rồi do bộ dịch dự phòng làm: không ghi bộ nhớ.
    """

    MAX_SKIP_S = 300.0

    def __init__(
        self,
        primary: Translator,
        secondary: Translator,
        clock=time.monotonic,  # noqa: ANN001
        hedge_s: float | None = 6.0,
    ) -> None:
        self.primary = primary
        self.secondary = secondary
        self._clock = clock
        self.hedge_s = hedge_s
        self._skip_until = 0.0
        self._failures = 0
        self._lock = threading.Lock()
        self._inflight: _Call | None = None
        self.last_cacheable = True
        self.last_used = primary.model_id
        self.last_reason = ""

    @property
    def model_id(self) -> str:
        return self.primary.model_id

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        busy = self._inflight is not None and not self._inflight.done.is_set()
        if self._clock() < self._skip_until or busy:
            return self._secondary(segments, ctx)
        signal = threading.Event()
        call = _Call(self.primary.translate, segments, ctx, signal)
        self._inflight = call
        if self.hedge_s is None or call.done.wait(self.hedge_s):
            out = self._primary_result(call)
            return out if out is not None else self._secondary(segments, ctx)
        log.warning(
            "Bộ dịch chính chưa trả lời sau %.0f s, dịch song song bằng bộ dịch trên máy",
            self.hedge_s,
        )
        local = _Call(self.secondary.translate, segments, ctx, signal)
        while True:
            signal.wait()
            signal.clear()
            if call.done.is_set():
                out = self._primary_result(call)
                if out is not None:
                    return out
                local.done.wait()
                return self._secondary_result(local)
            if local.done.is_set():
                if local.err is None:
                    call.then(self._late_primary)
                    return self._secondary_result(local)
                call.done.wait()
                out = self._primary_result(call)
                if out is not None:
                    return out
                return self._secondary_result(local)

    # ----- kết quả -----
    def _primary_result(self, call: _Call) -> dict[int, str] | None:
        """Bản dịch của bộ dịch chính, hoặc None nếu lỗi tạm thời (đã ghi nhận để bỏ qua)."""
        if call.err is None:
            with self._lock:
                self._failures = 0
            self.last_cacheable = True
            self.last_used = self.primary.model_id
            return call.out
        e = call.err
        if not isinstance(e, TranslationError) or e.fatal:
            raise e
        if e.retryable:
            self._note_failure(e)
        else:
            # Chỉ lượt này hỏng (bị chặn nội dung, JSON hỏng): dịch lượt này bằng bộ dịch trên
            # máy, lượt sau vẫn gọi bộ dịch chính.
            self.last_reason = str(e)
            log.warning("Bộ dịch chính trả lỗi cho lượt này (%s), dùng bộ dịch trên máy", e)
        return None

    def _late_primary(self, call: _Call) -> None:
        """Lượt gọi chính xong sau khi đã dùng bản dịch trên máy: lỗi thì vẫn ghi nhận để lượt
        sau không đợi nó nữa."""
        e = call.err
        if e is None:
            with self._lock:
                self._failures = 0
        elif isinstance(e, TranslationError) and e.retryable and not e.fatal:
            self._note_failure(e)
        else:
            log.warning("Bộ dịch chính lỗi: %s", e)

    def _note_failure(self, e: TranslationError) -> None:
        with self._lock:
            self._failures += 1
            skip = self._skip_for(e, self._failures)
            self._skip_until = max(self._skip_until, self._clock() + skip)
        self.last_reason = str(e)
        log.warning("Bộ dịch chính lỗi (%s), dùng bộ dịch trên máy trong %.0f s", e, skip)

    def _secondary(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        try:
            out = self.secondary.translate(segments, ctx)
        except TranslationError as e2:
            raise self._both_failed(e2) from e2
        return self._used_secondary(out)

    def _secondary_result(self, call: _Call) -> dict[int, str]:
        e2 = call.err
        if e2 is None:
            return self._used_secondary(call.out or {})
        if isinstance(e2, TranslationError):
            raise self._both_failed(e2) from e2
        raise e2

    def _used_secondary(self, out: dict[int, str]) -> dict[int, str]:
        self.last_cacheable = False
        self.last_used = self.secondary.model_id
        return out

    def _both_failed(self, e2: TranslationError) -> TranslationError:
        reason = f"{self.last_reason} " if self.last_reason else ""
        return TranslationError(
            f"{reason}Bộ dịch trên máy cũng lỗi: {e2}",
            retryable=e2.retryable,
            server_busy=e2.server_busy,
        )

    @classmethod
    def _skip_for(cls, e: TranslationError, failures: int = 1) -> float:
        if e.daily_quota:
            return 3600.0
        if e.retry_after_s:
            return max(30.0, e.retry_after_s)
        return min(cls.MAX_SKIP_S, 30.0 * 2 ** max(0, failures - 1))
