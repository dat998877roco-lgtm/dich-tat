import json
import threading
import time
from dataclasses import replace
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


def chat_reply(items, names=None):
    """Câu trả lời của model: {"0": "...", "1": "..."}, id là số thứ tự trong lượt hỏi."""
    data = {str(i["id"]): i["text"] for i in items}
    if names is not None:
        data["names"] = names
    content = json.dumps(data, ensure_ascii=False)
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
    assert body["format"]["required"] == ["0", "1"]
    # Trần token theo độ dài chữ gửi: 64 + 2 đoạn x 40 + 4 x 14 ký tự
    assert body["options"] == {"temperature": 0, "num_thread": 2, "num_predict": 200}
    assert body["messages"][0]["role"] == "system" and "JSON" in body["messages"][0]["content"]
    assert "鍛冶屋" in body["messages"][1]["content"]
    assert tr.translate([], CTX) == {}


def test_large_numbers_are_written_out_before_asking(ollama):
    ollama.reply = (200, chat_reply([{"id": 0, "text": "Tổng cộng 637 triệu đô la."}]), 0)
    tr = OllamaTranslator(model="m", base_url=ollama.url)
    segments = [Segment(0, 1, "共达6.37亿美元"), Segment(1, 1, "ただの文")]
    tr.translate(segments, CTX)
    asked = ollama.requests[0][1]["messages"][1]["content"]
    assert "637 triệu美元" in asked and "ただの文" in asked
    assert segments[0].text == "共达6.37亿美元"


def test_idioms_are_put_plainly_before_asking(ollama):
    ollama.reply = (200, chat_reply([{"id": 0, "text": "Đừng cản trở."}]), 0)
    tr = OllamaTranslator(model="m", base_url=ollama.url)
    segments = [Segment(0, 1, "足を引っ張るな。")]
    tr.translate(segments, TranslationContext(source_lang="ja", target_lang="vi"))
    asked = ollama.requests[0][1]["messages"][1]["content"]
    assert "邪魔をするな。" in asked and "足を" not in asked
    assert segments[0].text == "足を引っ張るな。"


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
    segs = [Segment(1, 1, "鍛冶屋の娘")]  # "鍛冶屋" đứng một mình thì tra bảng nút
    assert service.translate(segs, CTX)[0].text == "[local] 鍛冶屋の娘"
    hits, misses = service.lookup(segs, CTX)
    assert hits == [] and len(misses) == 1  # không ghi bộ nhớ
    primary.error = None
    tr._skip_until = 0.0
    assert service.translate(segs, CTX)[0].text == "[gemini] 鍛冶屋の娘"
    hits, _ = service.lookup(segs, CTX)
    assert hits and hits[0].text == "[gemini] 鍛冶屋の娘"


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
    assert "num_thread" not in ollama.requests[-1][1]["options"]


def test_runaway_reply_is_capped_and_reported_as_a_bad_reply(ollama):
    """Laptop 25/12: mẩu OCR rác gửi riêng làm gemma4:e2b thoát khỏi JSON rồi lặp mãi dấu ```
    tới hết 60 s chờ. Có trần num_predict theo độ dài chữ, Ollama dừng sớm với done_reason
    "length": báo lỗi phản hồi hỏng (không thử lại), không đợi tới hết giờ."""
    from dichtat.engines.translate.ollama import predict_cap

    junk = [Segment(5, 1, "'_æy_2.E2_")]
    assert predict_cap(junk) == 64 + 40 + 4 * 10
    long = [Segment(i, 1, "x" * 25) for i in range(16)]
    assert predict_cap(long) > predict_cap(junk) * 10
    reply = {"message": {"role": "assistant", "content": '{"translations":[{"id":5,"text":"```'}}
    ollama.reply = (200, {**reply, "done": True, "done_reason": "length"}, 0)
    tr = OllamaTranslator(model="m", base_url=ollama.url)
    with pytest.raises(TranslationError, match="dài bất thường") as e:
        tr.translate(junk, CTX)
    assert not e.value.retryable and not e.value.fatal
    assert ollama.requests[-1][1]["options"]["num_predict"] == 144
    ollama.reply = (200, {**chat_reply([{"id": 0, "text": "x"}]), "done_reason": "stop"}, 0)
    assert tr.translate(junk, CTX) == {5: "x"}


def test_app_passes_thread_setting_to_ollama():
    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import build_translator

    assert build_translator("ollama", Settings())._options["num_thread"] == 2
    for auto in (-1, 0, 1000):
        assert (
            "num_thread" not in build_translator("ollama", Settings(ollama_threads=auto))._options
        )


def test_radio_calls_do_not_reach_the_model(ollama):
    ollama.reply = (200, chat_reply([{"id": 0, "text": "Hắn ở đâu?"}]), 0.0)
    t = OllamaTranslator("m", ollama.url)
    segs = [Segment(0, 1, "Frag out!"), Segment(1, 1, "Where is he?")]
    ctx = TranslationContext(source_lang="en")
    assert t.translate(segs, ctx) == {0: "Ném lựu đạn!", 1: "Hắn ở đâu?"}
    assert "Frag out" not in json.dumps(ollama.requests[-1][1])
    asked = len(ollama.requests)
    assert t.translate(segs[:1], ctx) == {0: "Ném lựu đạn!"}
    assert len(ollama.requests) == asked


def test_era_years_are_written_as_western_years(ollama):
    ollama.reply = (200, chat_reply([{"id": 0, "text": "Tôi sinh năm 1985."}]), 0.0)
    t = OllamaTranslator("m", ollama.url)
    t.translate([Segment(0, 1, "昭和60年に生まれました。")], CTX)
    sent = json.dumps(ollama.requests[-1][1], ensure_ascii=False)
    assert "1985年" in sent and "昭和" not in sent


def test_all_caps_line_is_sent_in_normal_case_and_shown_in_capitals(ollama):
    ollama.reply = (
        200,
        chat_reply([{"id": 0, "text": "Hắn đã bẫy chúng ta!"}, {"id": 1, "text": "Trò chơi mới"}]),
        0.0,
    )
    t = OllamaTranslator("m", ollama.url)
    segs = [Segment(0, 1, "HE'S TRAPPED US!"), Segment(1, 1, "New Game")]
    out = t.translate(segs, TranslationContext(source_lang="en"))
    sent = json.dumps(ollama.requests[-1][1], ensure_ascii=False)
    assert "He's trapped us!" in sent and "New Game" in sent
    assert out == {0: "HẮN ĐÃ BẪY CHÚNG TA!", 1: "Trò chơi mới"}


def test_region_ids_are_renumbered_for_the_model_and_mapped_back(ollama):
    ollama.reply = (200, chat_reply([{"id": 0, "text": "Một"}, {"id": 1, "text": "Hai"}]), 0)
    tr = OllamaTranslator(model="m", base_url=ollama.url)
    segments = [Segment(412, 1, "First line."), Segment(77, 1, "Second line.")]
    assert tr.translate(segments, TranslationContext(source_lang="en")) == {412: "Một", 77: "Hai"}
    content = ollama.requests[0][1]["messages"][1]["content"]
    asked = json.loads(content.split("\n\n", 1)[1])
    assert [s["id"] for s in asked["segments"]] == [0, 1]
    assert [s.region_id for s in segments] == [412, 77]


def test_names_written_by_the_model_are_kept(ollama):
    names = [{"src": "Ellie", "vi": "Ellie"}]
    ollama.reply = (200, chat_reply([{"id": 0, "text": "Ellie đâu?"}], names), 0)
    tr = OllamaTranslator(model="m", base_url=ollama.url)
    ctx = TranslationContext(source_lang="en", learn_names=True)
    out = tr.translate([Segment(3, 1, "Where is Ellie?")], ctx)
    assert out == {3: "Ellie đâu?"} and out.names == [("Ellie", "Ellie")]
    assert "names" in ollama.requests[0][1]["format"]["properties"]
    tr.translate([Segment(3, 1, "Where is Ellie?")], replace(ctx, learn_names=False))
    assert "names" not in ollama.requests[1][1]["format"]["properties"]


def test_the_long_reply_shape_is_still_read(ollama):
    long = {"translations": [{"id": 0, "text": "Một"}, {"id": 5, "text": "lạ"}]}
    message = {"role": "assistant", "content": json.dumps(long)}
    ollama.reply = (200, {"model": "m", "message": message, "done": True}, 0)
    tr = OllamaTranslator(model="m", base_url=ollama.url)
    assert tr.translate([Segment(9, 1, "One.")], CTX) == {9: "Một"}


def test_a_running_request_is_cut_when_the_game_opens():
    import time
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from dichtat.core.models import Segment, TranslationContext
    from dichtat.engines.translate.base import TranslationError
    from dichtat.engines.translate.ollama import OllamaTranslator

    asked = []

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            body = self.rfile.read(int(self.headers["Content-Length"]))
            asked.append(self.path)
            if b"Boom" in body:
                self.send_error(500)
                return
            if b"Wait" in body:
                time.sleep(2.5)
            reply = json.dumps({"translations": [{"id": 0, "text": "Ok"}]})
            data = json.dumps({"message": {"content": reply}}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    import threading

    server = HTTPServer(("127.0.0.1", 0), Slow)
    server.handle_error = lambda *a: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        tr = OllamaTranslator(base_url=f"http://127.0.0.1:{server.server_address[1]}")
        game = []
        tr.cancelled = lambda: bool(game)
        ctx = TranslationContext(source_lang="en")
        assert tr.translate([Segment(0, 1, "Hello there")], ctx) == {0: "Ok"}
        with pytest.raises(TranslationError, match="500"):
            tr.translate([Segment(0, 1, "Boom")], ctx)
        threading.Timer(0.3, game.append, [1]).start()
        t0 = time.monotonic()
        with pytest.raises(TranslationError, match="Đã dừng"):
            tr.translate([Segment(0, 1, "Wait for me")], ctx)
        assert time.monotonic() - t0 < 1.8
        count = len(asked)
        with pytest.raises(TranslationError, match="Đã dừng"):
            tr.translate([Segment(0, 1, "Hello there")], ctx)
        assert len(asked) == count  # đang mở game thì không gửi gì
    finally:
        server.shutdown()
