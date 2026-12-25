import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.mock import MockTranslator
from dichtat.engines.translate.ollama import FallbackTranslator, OllamaTranslator

SEGS = [Segment(0, 1, "鍛冶屋"), Segment(1, 1, "明日また来てください。")]
CTX = TranslationContext(source_lang="ja")


class FakeOllama:
    """Máy chủ HTTP giả của Ollama: trả lời theo `reply` (status, body, delay)."""

    def __init__(self):
        self.requests = []
        self.reply = (200, {}, 0.0)
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", 0))
                outer.requests.append((self.path, json.loads(self.rfile.read(length))))
                self._send()

            def do_GET(self):  # noqa: N802
                outer.requests.append((self.path, None))
                self._send()

            def _send(self):
                status, body, delay = outer.reply
                time.sleep(delay)
                raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def ollama():
    srv = FakeOllama()
    yield srv
    srv.close()


def chat_reply(items):
    content = json.dumps({"translations": items}, ensure_ascii=False)
    return {"model": "m", "message": {"role": "assistant", "content": content}, "done": True}


def test_translate_ok_and_request_shape(ollama):
    ollama.reply = (
        200,
        chat_reply(
            [
                {"id": 0, "text": "Thợ rèn"},
                {"id": 1, "text": "Mai quay lại."},
                {"id": 9, "text": "lạ"},
            ]
        ),
        0,
    )
    tr = OllamaTranslator(model="qwen-test", base_url=ollama.url + "/")
    assert tr.translate(SEGS, CTX) == {0: "Thợ rèn", 1: "Mai quay lại."}
    assert tr.model_id == "ollama:qwen-test"
    path, body = ollama.requests[0]
    assert path == "/api/chat"
    assert body["model"] == "qwen-test" and body["stream"] is False and body["think"] is False
    assert body["format"]["required"] == ["translations"]
    assert body["options"] == {"temperature": 0, "num_thread": 2}
    assert body["messages"][0]["role"] == "system" and "JSON" in body["messages"][0]["content"]
    assert "鍛冶屋" in body["messages"][1]["content"]
    assert tr.translate([], CTX) == {}


def test_model_missing_and_server_error(ollama):
    ollama.reply = (404, {"error": "model 'x' not found"}, 0)
    with pytest.raises(TranslationError, match="ollama pull x") as e:
        OllamaTranslator(model="x", base_url=ollama.url).translate(SEGS, CTX)
    assert not e.value.retryable
    ollama.reply = (500, {"error": "out of memory"}, 0)
    with pytest.raises(TranslationError, match="out of memory") as e:
        OllamaTranslator(model="x", base_url=ollama.url).translate(SEGS, CTX)
    assert e.value.retryable and e.value.server_busy


def test_empty_or_bad_reply(ollama):
    ollama.reply = (200, {"message": {"content": ""}}, 0)
    with pytest.raises(TranslationError, match="không trả"):
        OllamaTranslator(base_url=ollama.url).translate(SEGS, CTX)
    ollama.reply = (200, {"message": {"content": "không phải json"}}, 0)
    with pytest.raises(TranslationError, match="JSON"):
        OllamaTranslator(base_url=ollama.url).translate(SEGS, CTX)


def test_timeout(ollama):
    ollama.reply = (200, chat_reply([]), 1.0)
    with pytest.raises(TranslationError, match="quá lâu") as e:
        OllamaTranslator(base_url=ollama.url, timeout_s=0.2).translate(SEGS, CTX)
    assert e.value.retryable


def test_not_running():
    srv = FakeOllama()
    url = srv.url
    srv.close()  # cổng không còn ai nghe: giống Ollama chưa mở (Windows mất ~2 s để từ chối)
    with pytest.raises(TranslationError, match="Chưa mở Ollama") as e:
        OllamaTranslator(base_url=url, timeout_s=10).translate(SEGS, CTX)
    assert e.value.retryable


def test_available_models(ollama):
    ollama.reply = (200, {"models": [{"name": "qwen3.5:4b"}, {"name": "gemma4:e2b"}]}, 0)
    assert OllamaTranslator(base_url=ollama.url).available_models() == ["qwen3.5:4b", "gemma4:e2b"]
    with pytest.raises(ValueError):
        OllamaTranslator(model=" ")


class Failing(MockTranslator):
    def __init__(self, error, model="gemini:x"):
        super().__init__(prefix="[gemini] ")
        self.error = error
        self._model = model

    @property
    def model_id(self):
        return self._model

    def translate(self, segments, ctx):
        self.calls.append(list(segments))
        if self.error is not None:
            raise self.error
        return super().translate(segments, ctx)


def test_fallback_switches_and_skips_primary_for_a_while():
    now = [0.0]
    primary = Failing(TranslationError("bận", retryable=True, server_busy=True))
    local = MockTranslator(prefix="[local] ")
    tr = FallbackTranslator(primary, local, clock=lambda: now[0])
    assert tr.model_id == "gemini:x"
    assert tr.translate(SEGS[:1], CTX) == {0: "[local] 鍛冶屋"}
    assert not tr.last_cacheable and tr.last_used == "mock"
    now[0] = 10.0
    tr.translate(SEGS[:1], CTX)
    assert len(primary.calls) == 1  # trong 30 s không gọi lại bộ dịch chính
    now[0] = 31.0
    primary.error = None
    assert tr.translate(SEGS[:1], CTX) == {0: "[gemini] 鍛冶屋"}
    assert tr.last_cacheable and tr.last_used == "gemini:x"


def test_fallback_skip_durations_and_errors():
    now = [0.0]
    daily = TranslationError("hết ngày", retryable=True, daily_quota=True)
    primary = Failing(daily)
    tr = FallbackTranslator(primary, MockTranslator(), clock=lambda: now[0])
    tr.translate(SEGS[:1], CTX)
    now[0] = 3000.0
    tr.translate(SEGS[:1], CTX)
    assert len(primary.calls) == 1  # hết lượt ngày: bỏ qua 1 giờ
    now[0] = 3601.0
    tr.translate(SEGS[:1], CTX)
    assert len(primary.calls) == 2

    # Sai key (lỗi cài đặt): báo lên, không dịch dự phòng
    bad = FallbackTranslator(Failing(TranslationError("sai key", fatal=True)), MockTranslator())
    with pytest.raises(TranslationError, match="sai key"):
        bad.translate(SEGS[:1], CTX)

    # Một lượt hỏng (bị chặn nội dung, JSON hỏng): lượt đó dịch trên máy, lượt sau vẫn gọi
    # bộ dịch chính, không bỏ qua nó
    broken = Failing(TranslationError("Phản hồi JSON không hợp lệ."))
    once = FallbackTranslator(broken, MockTranslator(prefix="[local] "), clock=lambda: 0.0)
    assert once.translate(SEGS[:1], CTX) == {0: "[local] 鍛冶屋"}
    assert not once.last_cacheable
    broken.error = None
    assert once.translate(SEGS[:1], CTX) == {0: "[gemini] 鍛冶屋"}
    assert len(broken.calls) == 3  # lượt hỏng + lượt dịch được (MockTranslator ghi thêm một)

    # Cả hai đều lỗi: báo cả hai lý do
    both = FallbackTranslator(
        Failing(TranslationError("Hết lượt.", retryable=True)),
        Failing(TranslationError("Chưa mở Ollama.", retryable=True), model="ollama:m"),
    )
    with pytest.raises(TranslationError, match="Hết lượt.*Chưa mở Ollama") as e:
        both.translate(SEGS[:1], CTX)
    assert e.value.retryable


def test_service_does_not_cache_fallback_translations(db):
    primary = Failing(TranslationError("bận", retryable=True))
    tr = FallbackTranslator(primary, MockTranslator(prefix="[local] "))
    service = TranslationService(tr, db)
    assert service.translate(SEGS[:1], CTX)[0].text == "[local] 鍛冶屋"
    hits, misses = service.lookup(SEGS[:1], CTX)
    assert hits == [] and len(misses) == 1  # không ghi bộ nhớ
    primary.error = None
    tr._skip_until = 0.0
    assert service.translate(SEGS[:1], CTX)[0].text == "[gemini] 鍛冶屋"
    hits, _ = service.lookup(SEGS[:1], CTX)
    assert hits and hits[0].text == "[gemini] 鍛冶屋"


def test_build_translator_choices(monkeypatch):
    pytest.importorskip("PySide6")
    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import build_translator

    s = Settings(ollama_model="m1")
    assert isinstance(build_translator("ollama", s), OllamaTranslator)
    # Không có key Gemini: dùng thẳng bộ dịch trên máy
    import dichtat.engines.translate.gemini as gem

    def no_key(*a, **k):
        raise TranslationError("Chưa có API key Gemini.")

    monkeypatch.setattr(gem, "GeminiTranslator", no_key)
    assert build_translator("gemini", s).model_id == "ollama:m1"
    s_off = Settings(local_fallback=False)
    with pytest.raises(TranslationError):
        build_translator("gemini", s_off)
    monkeypatch.setattr(gem, "GeminiTranslator", lambda **k: MockTranslator())
    assert isinstance(build_translator("gemini", s), FallbackTranslator)
    assert isinstance(build_translator("gemini", s_off), MockTranslator)


class Slow(Failing):
    """Bộ dịch trả lời sau `delay` giây (máy chủ chậm/treo), có thể kèm lỗi."""

    def __init__(self, delay, error=None, model="gemini:x", prefix="[gemini] "):
        super().__init__(error, model=model)
        self._prefix = prefix
        self.delay = delay
        self.started = 0
        self.finished = 0

    def translate(self, segments, ctx):
        self.started += 1
        time.sleep(self.delay)
        try:
            return super().translate(segments, ctx)
        finally:
            self.finished += 1


def test_fallback_hedges_slow_primary_with_local():
    primary = Slow(0.8)
    local = Slow(0.0, model="ollama:m", prefix="[local] ")
    tr = FallbackTranslator(primary, local, hedge_s=0.1)
    t0 = time.perf_counter()
    assert tr.translate(SEGS[:1], CTX) == {0: "[local] 鍛冶屋"}
    assert time.perf_counter() - t0 < 0.6  # không đợi bộ dịch chính
    assert not tr.last_cacheable and tr.last_used == "ollama:m"
    # Lượt gọi chính còn treo: lượt sau dùng thẳng bộ dịch trên máy, không gọi thêm
    assert tr.translate(SEGS[1:], CTX) == {1: "[local] 明日また来てください。"}
    assert primary.started == 1 and primary.finished == 0 and local.started == 2
    time.sleep(1.0)
    assert primary.finished == 1  # lượt chậm đã xong, thành công
    primary.delay = 0.0  # mạng ổn lại
    assert tr.translate(SEGS[:1], CTX) == {0: "[gemini] 鍛冶屋"}
    assert tr.last_cacheable


def test_fallback_hedge_prefers_primary_when_it_finishes_first():
    tr = FallbackTranslator(Slow(0.3), Slow(1.5, prefix="[local] "), hedge_s=0.05)
    t0 = time.perf_counter()
    assert tr.translate(SEGS[:1], CTX) == {0: "[gemini] 鍛冶屋"}
    assert time.perf_counter() - t0 < 1.0 and tr.last_cacheable
    # Bộ dịch trên máy lỗi trong lúc chờ: vẫn đợi bộ dịch chính
    tr2 = FallbackTranslator(
        Slow(0.3),
        Failing(TranslationError("Chưa mở Ollama.", retryable=True), model="ollama:m"),
        hedge_s=0.05,
    )
    assert tr2.translate(SEGS[:1], CTX) == {0: "[gemini] 鍛冶屋"}


def test_fallback_late_primary_failure_still_skips():
    down = TranslationError("Không kết nối được máy chủ Gemini.", retryable=True, server_busy=True)
    primary = Slow(0.3, error=down)
    tr = FallbackTranslator(primary, Slow(0.0, prefix="[local] "), hedge_s=0.05)
    assert tr.translate(SEGS[:1], CTX) == {0: "[local] 鍛冶屋"}
    time.sleep(0.6)
    tr.translate(SEGS[:1], CTX)
    assert primary.started == 1  # lỗi đến muộn vẫn được ghi nhận: không gọi lại ngay
    # Cả hai cùng lỗi: báo cả hai lý do
    both = FallbackTranslator(
        Slow(0.2, error=down),
        Failing(TranslationError("Chưa mở Ollama.", retryable=True), model="ollama:m"),
        hedge_s=0.05,
    )
    with pytest.raises(TranslationError, match="Gemini.*Chưa mở Ollama"):
        both.translate(SEGS[:1], CTX)


def test_fallback_skip_grows_with_consecutive_failures():
    now = [0.0]
    down = TranslationError("mất mạng", retryable=True, server_busy=True)
    primary = Failing(down)
    tr = FallbackTranslator(primary, MockTranslator(), clock=lambda: now[0])
    skips = []
    for _ in range(6):
        tr.translate(SEGS[:1], CTX)
        skips.append(tr._skip_until - now[0])
        now[0] = tr._skip_until
    assert skips == [30, 60, 120, 240, 300, 300]
    primary.error = None
    tr.translate(SEGS[:1], CTX)  # thành công: đếm lại từ đầu
    primary.error = down
    now[0] += 1
    tr.translate(SEGS[:1], CTX)
    assert tr._skip_until - now[0] == 30


def test_thread_count_is_fixed_for_every_call_or_left_to_ollama(ollama):
    """Đổi num_thread giữa các lượt làm Ollama nạp lại model 10-20 s: mọi lượt phải cùng một số."""
    ollama.reply = (200, chat_reply([{"id": 0, "text": "Thợ rèn"}]), 0)
    tr = OllamaTranslator(model="m", base_url=ollama.url, num_thread=3)
    tr.translate(SEGS[:1], CTX)
    tr.translate(SEGS[:1], CTX)
    assert [b["options"]["num_thread"] for _, b in ollama.requests] == [3, 3]
    OllamaTranslator(model="m", base_url=ollama.url, num_thread=None).translate(SEGS[:1], CTX)
    assert ollama.requests[-1][1]["options"] == {"temperature": 0}


def test_app_passes_thread_setting_to_ollama():
    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import build_translator

    assert build_translator("ollama", Settings())._options["num_thread"] == 2
    for auto in (-1, 0, 1000):
        assert (
            "num_thread" not in build_translator("ollama", Settings(ollama_threads=auto))._options
        )


def test_find_names_streams_and_stops_when_new_text_arrives():
    """Hỏi tên riêng đọc trả lời dần; có chữ mới thì đóng kết nối, Ollama ngừng sinh chữ."""
    answer = json.dumps({"names": [{"src": "如月", "vi": "Kisaragi"}, {"src": "x"}]})
    pieces = [answer[i : i + 5] for i in range(0, len(answer), 5)]
    sent, bodies = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()
            try:
                for i, piece in enumerate(pieces):
                    done = i == len(pieces) - 1
                    row = {"message": {"content": piece}, "done": done}
                    self.wfile.write(json.dumps(row).encode() + b"\n")
                    self.wfile.flush()
                    sent.append(piece)
                    time.sleep(0.01)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        tr = OllamaTranslator(base_url=f"http://127.0.0.1:{server.server_port}")
        lines = [("如月が来た。", "Kisaragi đã đến.")]
        assert tr.find_names(lines, "ja", lambda: False) == [("如月", "Kisaragi")]
        assert bodies[0]["stream"] is True and "Kisaragi đã đến." in str(bodies[0]["messages"])
        assert bodies[0]["options"]["num_thread"] == 2  # khác số luồng thì Ollama nạp lại model
        sent.clear()
        assert tr.find_names(lines, "ja", lambda: True) is None
        time.sleep(0.05)
        assert len(sent) < len(pieces)
    finally:
        server.shutdown()
        server.server_close()
    assert tr.find_names(lines, "ja", lambda: False) is None  # Ollama tắt: không văng lỗi
