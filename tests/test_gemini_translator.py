import json
from types import SimpleNamespace

import pytest

pytest.importorskip("google.genai")

from google.genai import errors  # noqa: E402

from dichtat.core.models import Segment, TranslationContext  # noqa: E402
from dichtat.engines.translate.base import TranslationError  # noqa: E402
from dichtat.engines.translate.gemini import (  # noqa: E402
    GEMINI_SCHEMA,
    GeminiTranslator,
    map_api_error,
)


class FakeModels:
    def __init__(self, response=None, exc=None):
        self.response = response
        self.exc = exc
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append((model, contents, config))
        if self.exc:
            raise self.exc
        return self.response


def client_with(**kw):
    return SimpleNamespace(models=FakeModels(**kw))


def ok_response(payload):
    usage = SimpleNamespace(
        prompt_token_count=50, candidates_token_count=10, thoughts_token_count=0
    )
    return SimpleNamespace(text=json.dumps(payload), usage_metadata=usage)


SEGS = [Segment(0, 1, "Hello"), Segment(1, 1, "Quest accepted")]
CTX = TranslationContext(source_lang="en", glossary={"Quest": "Nhiệm vụ"})


def test_translate_ok_and_request_shape():
    resp = ok_response(
        {
            "translations": [
                {"id": 0, "text": "Xin chào"},
                {"id": 1, "text": "Đã nhận nhiệm vụ"},
                {"id": 7, "text": "lạ"},
            ]
        }
    )
    c = client_with(response=resp)
    tr = GeminiTranslator(model="gemini-test", client=c, thinking_level="minimal")
    assert tr.translate(SEGS, CTX) == {0: "Xin chào", 1: "Đã nhận nhiệm vụ"}
    model, contents, config = c.models.calls[0]
    assert model == "gemini-test"
    assert '"Quest accepted"' in contents
    assert "Quest => Nhiệm vụ" in config.system_instruction
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == GEMINI_SCHEMA
    assert "additionalProperties" not in json.dumps(GEMINI_SCHEMA)
    assert str(config.thinking_config.thinking_level).endswith("MINIMAL")
    assert tr.last_usage == {"input": 50, "output": 10, "thinking": 0}
    assert tr.model_id == "gemini:gemini-test"


def test_empty_segments_no_call():
    c = client_with(response=None)
    assert GeminiTranslator(client=c).translate([], CTX) == {}
    assert c.models.calls == []


def test_blocked_response():
    class Blocked:
        @property
        def text(self):
            raise ValueError("blocked")

        prompt_feedback = SimpleNamespace(block_reason="SAFETY")
        candidates = []

    with pytest.raises(TranslationError, match="SAFETY"):
        GeminiTranslator(client=client_with(response=Blocked())).translate(SEGS, CTX)


@pytest.mark.parametrize(
    "code, body, match, retryable",
    [
        (
            429,
            {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"},
            "Hết lượt",
            True,
        ),
        (
            400,
            {"code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT"},
            "không hợp lệ",
            False,
        ),
        (
            404,
            {"code": 404, "message": "models/x is not found", "status": "NOT_FOUND"},
            "check_gemini",
            False,
        ),
        (403, {"code": 403, "message": "denied", "status": "PERMISSION_DENIED"}, "quyền", False),
    ],
)
def test_client_errors(code, body, match, retryable):
    exc = errors.ClientError(code, {"error": body})
    with pytest.raises(TranslationError, match=match) as e:
        GeminiTranslator(client=client_with(exc=exc)).translate(SEGS, CTX)
    assert e.value.retryable is retryable


def test_server_and_network_errors():
    exc = errors.ServerError(503, {"error": {"code": 503, "message": "x", "status": "UNAVAILABLE"}})
    with pytest.raises(TranslationError) as e:
        GeminiTranslator(client=client_with(exc=exc)).translate(SEGS, CTX)
    assert e.value.retryable

    class ConnectTimeout(Exception):
        pass

    with pytest.raises(TranslationError, match="thời gian chờ"):
        GeminiTranslator(client=client_with(exc=ConnectTimeout())).translate(SEGS, CTX)
    with pytest.raises(KeyError):
        GeminiTranslator(client=client_with(exc=KeyError("bug"))).translate(SEGS, CTX)


def test_map_generic():
    err = map_api_error(418, "TEAPOT", "short and stout", "m")
    assert "418" in str(err) and "short and stout" in str(err)


def test_missing_key(tmp_path, monkeypatch):
    from dichtat import config

    monkeypatch.setattr(config.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("DICHTAT_GEMINI_API_KEY", raising=False)
    with pytest.raises(TranslationError, match="Chưa có API key Gemini"):
        GeminiTranslator()
    with pytest.raises(ValueError):
        GeminiTranslator(client=client_with(), thinking_level="huge")


class SequenceModels:
    """Lần lượt trả lỗi hoặc phản hồi theo danh sách, ghi lại model được gọi."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.models = []
        self.configs = []

    def generate_content(self, model, contents, config):
        self.models.append(model)
        self.configs.append(config)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def _busy():
    return errors.ServerError(
        503, {"error": {"code": 503, "message": "x", "status": "UNAVAILABLE"}}
    )


def test_fallback_model_on_server_busy():
    ok = ok_response({"translations": [{"id": 0, "text": "Xin chào"}, {"id": 1, "text": "Nhận"}]})
    m = SequenceModels([_busy(), ok])
    tr = GeminiTranslator(client=SimpleNamespace(models=m), model="a", fallback_model="b")
    assert tr.translate(SEGS, CTX) == {0: "Xin chào", 1: "Nhận"}
    assert m.models == ["a", "b"]
    assert tr.model_id == "gemini:a"  # cache vẫn theo model chính
    assert m.configs[0].http_options is None  # lượt chính dùng thời gian chờ chung (20 s)
    assert m.configs[1].http_options.timeout == 10000  # dự phòng: 10 s, mức tối thiểu Gemini nhận

    # Cả hai đều bận: báo lỗi bận, thử lại được
    m2 = SequenceModels([_busy(), _busy()])
    tr2 = GeminiTranslator(client=SimpleNamespace(models=m2), model="a", fallback_model="b")
    with pytest.raises(TranslationError) as e:
        tr2.translate(SEGS, CTX)
    assert e.value.server_busy and e.value.retryable and m2.models == ["a", "b"]


def test_no_fallback_on_quota_or_timeout():
    quota = errors.ClientError(
        429,
        {"error": {"code": 429, "message": "Please retry in 9s.", "status": "RESOURCE_EXHAUSTED"}},
    )
    m = SequenceModels([quota])
    tr = GeminiTranslator(client=SimpleNamespace(models=m), model="a", fallback_model="b")
    with pytest.raises(TranslationError) as e:
        tr.translate(SEGS, CTX)
    assert m.models == ["a"] and e.value.retry_after_s == 9.0

    class ReadTimeout(Exception):
        pass

    m2 = SequenceModels([ReadTimeout()])
    tr2 = GeminiTranslator(client=SimpleNamespace(models=m2), model="a", fallback_model="b")
    with pytest.raises(TranslationError, match="thời gian"):
        tr2.translate(SEGS, CTX)
    assert m2.models == ["a"]
    # Không đặt model dự phòng, hoặc trùng model chính: không thử lại
    m3 = SequenceModels([_busy()])
    with pytest.raises(TranslationError):
        GeminiTranslator(
            client=SimpleNamespace(models=m3), model="a", fallback_model="a"
        ).translate(SEGS, CTX)
    assert m3.models == ["a"]


def test_fallback_model_failure_still_reports_busy():
    """Model dự phòng lỗi không thử lại được (400) vẫn báo "bận" để chuyển sang dịch trên máy."""
    bad = errors.ClientError(
        400, {"error": {"code": 400, "message": "deadline too short", "status": "INVALID_ARGUMENT"}}
    )
    m = SequenceModels([_busy(), bad])
    tr = GeminiTranslator(
        client=SimpleNamespace(models=m), model="a", fallback_model="b", fallback_timeout_s=3
    )
    with pytest.raises(TranslationError) as e:
        tr.translate(SEGS, CTX)
    assert e.value.retryable and e.value.server_busy and "503" in str(e.value)
    assert m.configs[1].http_options.timeout == 10000  # không đặt dưới 10 s


def _daily(model="a"):
    return errors.ClientError(
        429,
        {
            "error": {
                "code": 429,
                "message": f"Quota exceeded, model: {model}. Please retry in 41s.",
                "status": "RESOURCE_EXHAUSTED",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                        "violations": [
                            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
                        ],
                    }
                ],
            }
        },
    )


@pytest.fixture(autouse=True)
def _fresh_daily_skip():
    from dichtat.engines.translate import gemini

    gemini._SHARED_SKIP.clear()
    yield
    gemini._SHARED_SKIP.clear()


def test_daily_quota_switch_is_shared_by_new_translators():
    """Bật chế độ khác tạo bộ dịch mới: không gọi lại model đã hết lượt ngày."""
    ok = ok_response({"translations": [{"id": 0, "text": "Xin chào"}, {"id": 1, "text": "Nhận"}]})
    now = [100.0]

    def clock():
        return now[0]

    m = SequenceModels([_daily(), ok, ok])
    first = GeminiTranslator(
        client=SimpleNamespace(models=m), model="a", fallback_model="b", clock=clock
    )
    first.translate(SEGS, CTX)
    second = GeminiTranslator(
        client=SimpleNamespace(models=m), model="a", fallback_model="b", clock=clock
    )
    second.translate(SEGS, CTX)
    assert m.models == ["a", "b", "b"]


def test_daily_quota_switches_to_fallback_model_for_an_hour():
    ok = ok_response({"translations": [{"id": 0, "text": "Xin chào"}, {"id": 1, "text": "Nhận"}]})
    now = [100.0]
    m = SequenceModels([_daily(), ok, ok, ok, ok])
    tr = GeminiTranslator(
        client=SimpleNamespace(models=m), model="a", fallback_model="b", clock=lambda: now[0]
    )
    assert tr.translate(SEGS, CTX) == {0: "Xin chào", 1: "Nhận"}
    assert m.models == ["a", "b"]
    assert m.configs[1].http_options is None  # thành model chính tạm thời: thời gian chờ chung
    now[0] += 3599
    tr.translate(SEGS, CTX)  # còn trong giờ đó: gọi thẳng model dự phòng, không phí lượt
    assert m.models == ["a", "b", "b"]
    now[0] += 2
    tr.translate(SEGS, CTX)  # hết giờ: thử lại model chính
    assert m.models == ["a", "b", "b", "a"]
    assert tr.model_id == "gemini:a"


def test_daily_quota_on_both_models_reports_daily():
    m = SequenceModels([_daily("a"), _daily("b"), _daily("b")])
    tr = GeminiTranslator(client=SimpleNamespace(models=m), model="a", fallback_model="b")
    with pytest.raises(TranslationError) as e:
        tr.translate(SEGS, CTX)
    assert e.value.daily_quota and "b" in str(e.value) and m.models == ["a", "b"]
    with pytest.raises(TranslationError) as e:
        tr.translate(SEGS, CTX)  # model chính vẫn đang nghỉ
    assert e.value.daily_quota and m.models == ["a", "b", "b"]

    # Không có model dự phòng: báo hết lượt ngày như cũ
    m2 = SequenceModels([_daily()])
    with pytest.raises(TranslationError) as e:
        GeminiTranslator(client=SimpleNamespace(models=m2), model="a").translate(SEGS, CTX)
    assert e.value.daily_quota and m2.models == ["a"]
