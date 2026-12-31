"""Dịch giọng nói: cắt câu, đổi tần số, lọc câu bịa, Whisper, luồng dịch, phụ đề, nối vào app."""

from __future__ import annotations

import sys
import threading
import time
import types

import numpy as np
import pytest

from dichtat.engines.audio.capture import StreamResampler, to_mono
from dichtat.engines.audio.vad import WINDOW, EnergyVad, UtteranceSegmenter
from dichtat.engines.stt.base import (
    FilterLimits,
    SttError,
    Transcript,
    is_hallucination,
    normalize,
)
from dichtat.storage.db import Database

# ----------------------------------------------------------------- cắt câu


class ScriptVad:
    """VAD giả: trả xác suất theo kịch bản, mỗi khung một giá trị (hết kịch bản thì 0)."""

    def __init__(self, probs):
        self.probs = list(probs)
        self.i = 0
        self.resets = 0

    def __call__(self, frame):
        assert frame.shape == (WINDOW,)
        p = self.probs[self.i] if self.i < len(self.probs) else 0.0
        self.i += 1
        return p

    def reset(self):
        self.resets += 1


def frames(n, value=0.0):
    return np.full(n * WINDOW, value, dtype=np.float32)


def test_segmenter_one_utterance_with_padding():
    # 10 khung im, 20 khung nói, 20 khung im (500 ms im = ~16 khung là đủ kết thúc)
    vad = ScriptVad([0.0] * 10 + [0.9] * 20 + [0.0] * 20)
    seg = UtteranceSegmenter(vad, silence_ms=500, pad_ms=200, min_speech_ms=250)
    out = []
    audio = np.concatenate([frames(10, 0.1), frames(20, 0.5), frames(20, 0.2)])
    for i in range(0, audio.size, 1000):  # mẩu lẻ, không chia hết cho WINDOW
        out += seg.feed(audio[i : i + 1000])
    assert len(out) == 1
    utt = out[0]
    pad = round(200 / 32)
    assert utt.size == (pad + 20 + 16) * WINDOW
    assert np.allclose(utt[: pad * WINDOW], 0.1)  # giữ âm đầu trước khi VAD bắt được
    assert not seg.active


def test_segmenter_drops_short_blip_and_cuts_long_speech():
    vad = ScriptVad([0.9] * 3 + [0.0] * 20)
    seg = UtteranceSegmenter(vad, min_speech_ms=250)
    assert seg.feed(frames(23)) == []  # 3 khung ~96 ms: tiếng click, bỏ

    vad = ScriptVad([0.9] * 400)
    seg = UtteranceSegmenter(vad, max_s=2.0, pad_ms=0)
    out = seg.feed(frames(400))
    max_frames = round(2000 / 32)
    assert len(out) == 400 // max_frames
    assert all(u.size == max_frames * WINDOW for u in out)


def test_segmenter_marks_very_short_speech():
    # 5 khung nói (160 ms) như "네.": trả về, đuôi lặng cắt còn 8 khung, đánh dấu là rất ngắn.
    probs = [0.0] * 4 + [0.9] * 5 + [0.0] * 30 + [0.9] * 20 + [0.0] * 30
    seg = UtteranceSegmenter(ScriptVad(probs), pad_ms=0)
    out = seg.feed(frames(len(probs)))
    assert [u.size // WINDOW for u in out] == [5 + 8, 20 + 22]
    assert seg.shorts == [True, False] and len(seg.gaps) == 2
    seg = UtteranceSegmenter(ScriptVad(probs), pad_ms=0, short_ms=None)
    assert len(seg.feed(frames(len(probs)))) == 1 and seg.shorts == [False]
    seg = UtteranceSegmenter(ScriptVad([0.9] * 5), pad_ms=0)
    assert seg.feed(frames(5)) == [] and seg.flush() is None  # tắt nghe giữa một tiếng cụt


def test_segmenter_hysteresis_and_flush():
    # Xác suất 0.4 (giữa ngưỡng tắt 0.35 và ngưỡng bật 0.5): vẫn tính là đang nói.
    vad = ScriptVad([0.9] * 5 + [0.4] * 30)
    seg = UtteranceSegmenter(vad, silence_ms=300, pad_ms=0)
    assert seg.feed(frames(35)) == []
    assert seg.active
    tail = seg.flush()
    assert tail is not None and tail.size == 35 * WINDOW
    assert not seg.active and seg.flush() is None
    assert seg.feed(np.zeros(0, dtype=np.float32)) == []


def test_energy_vad_tracks_noise_floor():
    vad = EnergyVad()
    rng = np.random.default_rng(1)
    noise = [vad((rng.standard_normal(WINDOW) * 0.002).astype(np.float32)) for _ in range(30)]
    assert max(noise) == 0.0
    t = np.arange(WINDOW) / 16000
    loud = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    assert vad(loud) == 1.0
    vad.reset()


def test_silero_vad_runs_streaming():
    pytest.importorskip("faster_whisper")
    from dichtat.engines.audio.vad import SileroVad, default_vad, silero_model_path

    path = silero_model_path()
    assert path is not None and path.name.startswith("silero_vad")
    vad = SileroVad(path)
    probs = [vad(np.zeros(WINDOW, dtype=np.float32)) for _ in range(10)]
    assert all(0.0 <= p < 0.5 for p in probs)
    with pytest.raises(ValueError):
        vad(np.zeros(100, dtype=np.float32))
    assert isinstance(default_vad(), SileroVad)


def test_default_vad_falls_back_without_silero(monkeypatch):
    from dichtat.engines.audio import vad as vad_mod

    monkeypatch.setattr(vad_mod, "silero_model_path", lambda: None)
    assert isinstance(vad_mod.default_vad(), EnergyVad)


# ----------------------------------------------------------------- âm thanh


def test_resampler_chunked_matches_tone_and_length():
    src = 48000
    t = np.arange(src * 2) / src
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    rs = StreamResampler(src)
    parts = [rs(x[i : i + 1024]) for i in range(0, x.size, 1024)]
    y = np.concatenate(parts)
    assert abs(y.size - x.size / 3) <= 3 + 1  # vài mẫu cuối giữ lại cho mẩu sau
    # Không gợn ở chỗ nối: so với sóng 440 Hz chuẩn ở 16 kHz (bỏ đoạn đầu do lọc).
    ref = np.sin(2 * np.pi * 440 * np.arange(y.size) / 16000)
    err = np.abs(y[100:] - ref[100:])
    assert err.max() < 0.05


def test_resampler_44k_and_passthrough():
    rs = StreamResampler(44100)
    total = sum(rs(np.zeros(441, dtype=np.float32)).size for _ in range(100))
    assert abs(total - 16000) <= 3
    same = StreamResampler(16000)
    x = np.arange(10, dtype=np.float32)
    assert np.array_equal(same(x), x)
    with pytest.raises(ValueError):
        StreamResampler(0)


def test_to_mono_averages_channels():
    stereo = np.array([1000, 3000, -2000, 0], dtype=np.int16).tobytes()
    out = to_mono(stereo, 2)
    assert np.allclose(out, [2000 / 32768, -1000 / 32768])
    odd = np.array([1, 2, 3], dtype=np.int16).tobytes()  # thiếu mẫu cuối của kênh 2
    assert to_mono(odd, 2).size == 1
    assert to_mono(np.array([16384], dtype=np.int16).tobytes(), 1)[0] == 0.5


def test_loopback_source_reports_missing_library(monkeypatch):
    from dichtat.engines.audio.capture import LoopbackSource

    monkeypatch.setitem(sys.modules, "pyaudiowpatch", None)
    src = LoopbackSource()
    with pytest.raises(RuntimeError, match="pyaudiowpatch"):
        src.start()
    assert src.read(0.01).size == 0
    src.stop()


def test_loopback_source_with_fake_pyaudio(monkeypatch):
    from dichtat.engines.audio.capture import LoopbackSource

    class FakeStream:
        def __init__(self, cb):
            self.cb = cb
            self.active = True

        def start_stream(self):
            pass

        def is_active(self):
            return self.active

        def stop_stream(self):
            self.active = False

        def close(self):
            pass

    class FakePA:
        terminated = 0

        def get_default_wasapi_loopback(self):
            return {"index": 3, "defaultSampleRate": 48000, "maxInputChannels": 2, "name": "Loa"}

        def open(self, **kw):
            assert kw["rate"] == 48000 and kw["channels"] == 2 and kw["input_device_index"] == 3
            self.stream = FakeStream(kw["stream_callback"])
            return self.stream

        def terminate(self):
            FakePA.terminated += 1

    pa = FakePA()
    mod = types.SimpleNamespace(PyAudio=lambda: pa, paInt16=8, paContinue=0)
    monkeypatch.setitem(sys.modules, "pyaudiowpatch", mod)
    src = LoopbackSource(max_queue_s=0.2)
    src.start()
    assert src.name == "Loa" and src.active()
    chunk = np.zeros(1024 * 2, dtype=np.int16).tobytes()
    for _ in range(20):
        assert pa.stream.cb(chunk, 1024, None, 0) == (None, 0)
    assert src.overflowed > 0  # hàng đợi đầy: bỏ mẩu cũ
    got = src.read(0.1)
    assert got.dtype == np.float32 and 0 < got.size <= 0.2 * 16000 + 2048
    src.stop()
    assert not src.active() and FakePA.terminated == 1


# ----------------------------------------------------------------- lọc câu bịa


@pytest.mark.parametrize(
    "text",
    [
        "",
        "...",
        "Thanks for watching!",
        "Subtitles by the Amara.org community",
        "ご視聴ありがとうございました",
        "la la la la la la la la",
        "ははははははははは",
        "The.",  # lọc nhạc nền trước VAD: nhạc không lời sinh "The."
    ],
)
def test_hallucinations_dropped(text):
    assert is_hallucination(Transcript(text, avg_logprob=-0.2))


def test_real_speech_kept_and_suspects_need_confidence():
    assert not is_hallucination(Transcript("Get to the bridge before the guards arrive!"))
    assert not is_hallucination(Transcript("Thank you.", no_speech_prob=0.05, avg_logprob=-0.2))
    assert is_hallucination(Transcript("Thank you.", no_speech_prob=0.5, avg_logprob=-0.2))
    assert is_hallucination(Transcript("Hello there", no_speech_prob=0.9, avg_logprob=-1.2))
    assert is_hallucination(Transcript("Hello there", avg_logprob=-1.8))
    assert normalize("  Hello,   WORLD! ") == "hello world"


# ----------------------------------------------------------------- Whisper


class FakeSeg:
    def __init__(self, text, nsp=0.1, lp=-0.3):
        self.text, self.no_speech_prob, self.avg_logprob = text, nsp, lp


def install_fake_whisper(monkeypatch, segments=None, fail_load=False, fail_run=False):
    calls = {}

    class FakeModel:
        def __init__(self, name, **kw):
            if fail_load:
                raise OSError("mất mạng")
            calls["init"] = (name, kw)

        def transcribe(self, audio, **kw):
            calls["run"] = kw
            if fail_run:
                raise RuntimeError("hỏng")
            return iter(segments or []), types.SimpleNamespace(language="en")

    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = FakeModel
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    return calls


def test_whisper_engine_transcribes_and_aggregates(monkeypatch, tmp_path):
    from dichtat.engines.stt.whisper import FasterWhisperEngine

    calls = install_fake_whisper(
        monkeypatch, [FakeSeg(" Run! ", 0.1, -0.2), FakeSeg("Now.", 0.3, -0.4)]
    )
    eng = FasterWhisperEngine("base", threads=3, download_root=tmp_path / "m")
    assert not eng.is_downloaded()
    tr = eng.transcribe(np.zeros(16000, dtype=np.float32), "en")
    assert tr.text == "Run! Now." and tr.language == "en"
    assert tr.no_speech_prob == 0.3 and abs(tr.avg_logprob + 0.3) < 1e-9
    assert tr.duration_s == 1.0
    name, kw = calls["init"]
    assert name == "base" and kw["device"] == "cpu" and kw["compute_type"] == "int8"
    assert kw["cpu_threads"] == 3 and kw["download_root"] == str(tmp_path / "m")
    assert calls["run"]["language"] == "en"
    assert calls["run"]["condition_on_previous_text"] is False
    snap = tmp_path / "m" / "models--Systran--faster-whisper-base" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "model.bin").write_bytes(b"x")
    assert eng.is_downloaded()


def test_whisper_engine_errors(monkeypatch, tmp_path):
    from dichtat.engines.stt.whisper import FasterWhisperEngine, default_threads

    assert 2 <= default_threads() <= 8
    with pytest.raises(ValueError):
        FasterWhisperEngine("huge")
    install_fake_whisper(monkeypatch, fail_load=True)
    with pytest.raises(SttError, match="Không nạp được"):
        FasterWhisperEngine("small", download_root=tmp_path).load()
    install_fake_whisper(monkeypatch, fail_run=True)
    with pytest.raises(SttError, match="Whisper lỗi"):
        FasterWhisperEngine("small", download_root=tmp_path).transcribe(np.zeros(10), None)
    install_fake_whisper(monkeypatch, [])
    tr = FasterWhisperEngine("tiny", download_root=tmp_path).transcribe(np.zeros(10), None)
    assert tr.text == "" and is_hallucination(tr)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(SttError, match="Chưa cài"):
        FasterWhisperEngine("small", download_root=tmp_path).load()


# ----------------------------------------------------------------- luồng dịch giọng nói


class FakeSource:
    name = "giả"

    def __init__(self, chunks, fail=None):
        self.chunks = list(chunks)
        self.fail = fail
        self.stopped = False

    def start(self):
        if self.fail:
            raise RuntimeError(self.fail)

    def read(self, timeout):
        if timeout == 0:  # app xả âm thanh lúc đang nạp model: giả như chưa có gì
            return np.zeros(0, dtype=np.float32)
        if self.chunks:
            return self.chunks.pop(0)
        time.sleep(min(timeout, 0.02))
        return np.zeros(0, dtype=np.float32)

    def stop(self):
        self.stopped = True


class FakeEngine:
    name = "giả"

    def __init__(self, texts, fail_load=None, lang="en"):
        self.texts = list(texts)
        self.fail_load = fail_load
        self.lang = lang
        self.langs = []

    def load(self):
        if self.fail_load:
            raise SttError(self.fail_load)

    def transcribe(self, audio, language):
        self.langs.append(language)
        text = self.texts.pop(0) if self.texts else "..."
        return Transcript(text, self.lang, 0.05, -0.2, audio.size / 16000)


class OneShotSegmenter:
    """Mỗi mẩu âm thanh khác rỗng là một câu."""

    def feed(self, audio):
        return [audio] if audio.size else []

    def flush(self):
        return None


def wait_for(qapp, cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def make_voice(source, engine, translator=None, **kw):
    from dichtat.app.voice_mode import VoiceTranslator
    from dichtat.engines.translate.mock import MockTranslator

    tr = translator or MockTranslator()
    v = VoiceTranslator(
        source_factory=lambda: source,
        engine_factory=lambda: engine,
        translator_factory=lambda name: tr,
        db_factory=lambda: Database(":memory:"),
        segmenter_factory=OneShotSegmenter,
        min_call_s=kw.pop("min_call_s", 0.0),
        **kw,
    )
    return v, tr


class MarkedSegmenter(OneShotSegmenter):
    """Mẩu 4.000 mẫu là tiếng rất ngắn; các mẩu cách nhau 0,2 giây."""

    def feed(self, audio):
        out = super().feed(audio)
        self.gaps = [0.2] * len(out)
        self.shorts = [a.size == 4000 for a in out]
        return out


@pytest.mark.parametrize(
    ("sure", "heard", "asked"),
    [
        # "Stop." chắc thì nhận; "Yeah." từ tiếng động thì bỏ mà không cắt đứt câu đang nói dở.
        (True, ["I wanted to go to the", "I wanted to go to the market with you.", "Stop."], 4),
        (False, ["I wanted to go to the", "I wanted to go to the market with you."], 2),
    ],
)
def test_very_short_sounds_only_count_when_sure(qapp, sure, heard, asked):
    from dichtat.core.models import TranslationContext

    sizes = [16000, 4000, 16000, 4000]
    texts = ["I wanted to go to the", "Yeah.", "market with you.", "Stop."]
    engine = FakeEngine(texts if sure else [texts[0], texts[2]])
    engine.filter_limits = FilterLimits(sure_replies=sure)
    source = FakeSource([np.ones(n, dtype=np.float32) for n in sizes])
    voice, _ = make_voice(source, engine)
    voice._segmenter_factory = MarkedSegmenter
    seen = []
    voice.line_heard.connect(lambda i, t: seen.append(t))
    voice.line_joined.connect(lambda i, before, whole: seen.append(whole))
    voice.start("mock", TranslationContext(), "en")
    try:
        assert wait_for(qapp, lambda: len(engine.langs) == asked and set(heard) <= set(seen))
    finally:
        voice.stop()
    assert "Yeah." not in seen
    assert voice.stats["filtered"] == 0


def test_voice_pipeline_end_to_end(qapp):
    from dichtat.core.models import TranslationContext

    chunks = [np.ones(8000, dtype=np.float32) for _ in range(3)]
    source = FakeSource(chunks)
    engine = FakeEngine(["Hello, traveler.", "Thanks for watching!", "Follow me."])
    voice, tr = make_voice(source, engine)
    heard, done, states = [], [], []
    voice.line_heard.connect(lambda i, t: heard.append((i, t)))
    voice.line_translated.connect(lambda i, t: done.append((i, t)))
    voice.state_changed.connect(states.append)
    voice.start("mock", TranslationContext(glossary={"traveler": "lữ khách"}), "en")
    try:
        assert wait_for(qapp, lambda: len(done) == 2)
    finally:
        voice.stop()
    assert [t for _, t in heard] == ["Hello, traveler.", "Follow me."]  # câu bịa bị lọc
    assert dict(done)[heard[0][0]] == "[vi] Hello, lữ khách."
    assert engine.langs == ["en", "en", "en"]
    assert voice.stats["filtered"] == 1 and voice.stats["lines"] == 2
    assert states[0] == "loading" and "listening" in states and states[-1] == "stopped"
    assert source.stopped and not voice.running


def test_voice_translates_what_the_speaker_meant(qapp):
    """Chỗ nói lặp ("we, we should") bỏ trước khi dịch (vòng 52)."""
    from dichtat.core.models import TranslationContext

    source = FakeSource([np.ones(100, np.float32)])
    voice, _ = make_voice(source, FakeEngine(["I, I think we, we should leave now."]))
    done = []
    voice.line_translated.connect(lambda i, t: done.append(t))
    voice.start("mock", TranslationContext(), None)
    try:
        assert wait_for(qapp, lambda: done == ["[vi] I think we should leave now."])
    finally:
        voice.stop()


def test_voice_rereads_finished_lines_with_the_better_model(qapp):
    """Bộ nhận giọng có refine(): câu đã nói xong được đọc lại, mỗi câu đúng đoạn tiếng của nó."""
    from dataclasses import replace

    from dichtat.core.models import TranslationContext

    class Better(FakeEngine):
        def refine(self, heard, audio):
            return replace(heard, text=f"{heard.text} {audio.size}")

    source = FakeSource([np.ones(100, np.float32), np.ones(200, np.float32)])
    voice, _ = make_voice(source, Better(["Come here.", "Go away."]))
    heard = []
    voice.line_heard.connect(lambda i, t: heard.append(t))
    voice.start("mock", TranslationContext(), None)
    try:
        assert wait_for(qapp, lambda: heard == ["Come here. 100", "Go away. 200"])
    finally:
        voice.stop()


def test_voice_skips_vietnamese_and_reports_errors(qapp):
    from dichtat.core.models import TranslationContext

    source = FakeSource([np.ones(100, np.float32)])
    voice, tr = make_voice(source, FakeEngine(["Xin chào"], lang="vi"))
    done = []
    voice.line_translated.connect(lambda i, t: done.append(t))
    voice.start("mock", TranslationContext(), None)
    try:
        assert wait_for(qapp, lambda: done == ["Xin chào"])
    finally:
        voice.stop()
    assert tr.calls == []

    for source, engine, expect in (
        (FakeSource([], fail="không có loa"), FakeEngine([]), "không có loa"),
        (FakeSource([]), FakeEngine([], fail_load="tải model hỏng"), "tải model hỏng"),
    ):
        voice, _ = make_voice(source, engine)
        finished = []
        voice.finished.connect(finished.append)
        voice.start("mock", TranslationContext(), None)
        try:
            assert wait_for(qapp, lambda f=finished: f)
        finally:
            voice.stop()
        assert expect in finished[0]


class FailingTranslator:
    model_id = "fail"

    def __init__(self, error):
        self.error = error
        self.calls = 0

    def translate(self, segments, ctx):
        self.calls += 1
        raise self.error


def test_translate_step_batches_respects_gate_and_drops_stale():
    from dichtat.app.voice_mode import VoiceLine
    from dichtat.core.models import TranslationContext
    from dichtat.core.service import TranslationService
    from dichtat.engines.translate.mock import MockTranslator

    now = [100.0]
    voice, _ = make_voice(
        FakeSource([]),
        FakeEngine([]),
        min_call_s=4.0,
        batch_max=2,
        stale_s=10.0,
        clock=lambda: now[0],
    )
    voice.ctx = TranslationContext()
    tr = MockTranslator()
    service = TranslationService(tr, Database(":memory:"), batch_size=2)
    done = []
    voice.line_translated.connect(lambda i, t: done.append(i))
    stop = threading.Event()
    # chữ không có số: câu chỉ khác con số sẽ lấy theo mẫu, không cần gọi model
    words = {1: "line one", 2: "line two", 3: "line three"}
    voice._pending = [VoiceLine(i, words[i], "en", now[0]) for i in range(1, 4)]
    voice._pending.insert(0, VoiceLine(9, "old", "en", now[0] - 30))
    assert voice.translate_step(service, stop) == 0.05  # còn câu chưa gửi
    assert done == [1, 2] and voice.stats["stale"] == 1 and len(tr.calls) == 1
    assert 0 < voice.translate_step(service, stop) <= 1.0  # chưa đủ 4 s: chờ
    assert done == [1, 2]
    now[0] += 4.0
    voice.translate_step(service, stop)
    assert done == [1, 2, 3] and voice._pending == []
    # câu lặp lại: lấy từ bộ nhớ, không gọi model
    voice._pending = [VoiceLine(5, "line one", "en", now[0])]
    voice.translate_step(service, stop)
    assert done[-1] == 5 and len(tr.calls) == 2
    assert voice.translate_step(service, stop) == 0.5  # không còn gì


def test_translate_step_error_backoff_and_block():
    from dichtat.app.voice_mode import VoiceLine
    from dichtat.core.models import TranslationContext
    from dichtat.core.service import TranslationService
    from dichtat.engines.translate.base import TranslationError

    now = [0.0]
    voice, _ = make_voice(FakeSource([]), FakeEngine([]), clock=lambda: now[0])
    voice.ctx = TranslationContext()
    notices = []
    voice.notice.connect(lambda t, s: notices.append((t, s)))
    stop = threading.Event()
    busy = FailingTranslator(TranslationError("bận", retryable=True, server_busy=True))
    service = TranslationService(busy, Database(":memory:"))
    voice._pending = [VoiceLine(1, "hi there", "en", now[0])]
    assert voice.translate_step(service, stop) == 1.0
    assert notices == [("bận", False)] and len(voice._pending) == 1  # thử lại sau
    # Một lượt hỏng (JSON hỏng): không khóa, câu vẫn chờ và lượt sau dịch được
    broken = FailingTranslator(TranslationError("Phản hồi JSON không hợp lệ."))
    service = TranslationService(broken, Database(":memory:"))
    now[0] += 10  # hết thời gian lùi sau lỗi bận, câu vẫn chưa quá cũ
    voice.translate_step(service, stop)
    assert notices[-1][0] == "Phản hồi JSON không hợp lệ." and len(voice._pending) == 1
    assert voice.gate.blocked_reason is None
    bad = FailingTranslator(TranslationError("sai key", fatal=True))
    service = TranslationService(bad, Database(":memory:"))
    now[0] += 10
    voice.translate_step(service, stop)
    assert notices[-1] == ("sai key", True)
    voice.translate_step(service, stop)  # bị chặn: bỏ câu chờ, chỉ còn chữ gốc
    assert voice._pending == [] and bad.calls == 1


def test_push_audio_drops_oldest_when_backlogged():
    voice, _ = make_voice(FakeSource([]), FakeEngine([]), max_pending_audio=2)
    for i in range(4):
        voice._push_audio(np.full(4, i, dtype=np.float32))
    assert voice.stats["dropped_audio"] == 2
    assert [a[0] for _, a, *_ in voice._audio] == [2, 3]


def test_next_batch_groups_waiting_audio_and_drops_stale(monkeypatch):
    import dichtat.app.voice_mode as vm

    voice, _ = make_voice(FakeSource([]), FakeEngine([]), stale_s=20.0)
    stop = threading.Event()
    sec = 16000
    for n in (2, 3, 4, 20):  # giây
        voice._push_audio(np.zeros(n * sec, dtype=np.float32))
    # 2 + 0,5 + 3 + 0,5 + 4 = 10 s; thêm câu 20 s thì quá 24 s: để lượt sau
    assert [a.size // sec for a in voice._next_batch(stop, 24.0)] == [2, 3, 4]
    assert [a.size // sec for a in voice._next_batch(stop, 24.0)] == [20]
    # max_s = 0: từng câu một (bộ nhận giọng không gộp được)
    voice._push_audio(np.zeros(sec, dtype=np.float32))
    voice._push_audio(np.zeros(sec, dtype=np.float32))
    assert len(voice._next_batch(stop, 0.0)) == 1
    assert len(voice._next_batch(stop, 0.0)) == 1
    # Câu chờ quá stale_s thì bỏ
    t = [1000.0]
    monkeypatch.setattr(vm.time, "monotonic", lambda: t[0])
    voice._push_audio(np.zeros(sec, dtype=np.float32))
    t[0] += 25
    voice._push_audio(np.full(sec, 0.5, dtype=np.float32))
    batch = voice._next_batch(stop, 24.0)
    assert len(batch) == 1 and batch[0][0] == 0.5
    assert voice.stats["dropped_audio"] == 1
    assert voice._next_batch(stop, 24.0) == []  # trống: đợi 0,3 s rồi trả rỗng


class BatchEngine(FakeEngine):
    """Bộ nhận giọng giả có transcribe_many: ghi lại mỗi lượt nhận bao nhiêu câu."""

    max_batch_s = 24.0

    def __init__(self, texts, lang="en", prob=0.9, delay=0.0):
        super().__init__(texts, lang=lang)
        self.prob = prob
        self.delay = delay
        self.batches = []

    def transcribe_many(self, audios, language):
        self.batches.append(len(audios))
        self.langs.append(language)
        time.sleep(self.delay)
        out = []
        for a in audios:
            text = self.texts.pop(0) if self.texts else "..."
            out.append(Transcript(text, self.lang, 0.05, -0.2, a.size / 16000, self.prob))
        return out

    def transcribe(self, audio, language):
        return self.transcribe_many([audio], language)[0]


def test_voice_batches_backlog_instead_of_dropping(qapp):
    from dichtat.core.models import TranslationContext

    # 8 câu tới cùng lúc, máy nhận giọng mất 0,3 s mỗi lượt: trước đây hàng đợi 3 câu bỏ mất
    # câu cũ; giờ gộp lại, không mất câu nào.
    chunks = [np.ones(16000, dtype=np.float32) for _ in range(8)]
    engine = BatchEngine([f"Line {i}." for i in range(8)], delay=0.3)
    voice, _ = make_voice(FakeSource(chunks), engine)
    heard = []
    voice.line_heard.connect(lambda i, t: heard.append(t))
    voice.start("mock", TranslationContext(), "en")
    try:
        assert wait_for(qapp, lambda: len(heard) == 8)
    finally:
        voice.stop()
    assert heard == [f"Line {i}." for i in range(8)]
    assert voice.stats["dropped_audio"] == 0
    assert max(engine.batches) > 1 and sum(engine.batches) == 8


def test_voice_short_lines_follow_the_heard_language(qapp):
    from dichtat.core.models import TranslationContext

    class SlowSource(FakeSource):  # một câu mỗi 0,15 s: không câu nào bị gộp
        def read(self, timeout):
            if timeout:
                time.sleep(0.15)
            return super().read(timeout)

    chunks = [np.ones(24000, dtype=np.float32) for _ in range(5)]
    engine = BatchEngine([f"Line {i}." for i in range(5)], lang="en", prob=0.8)
    voice, _ = make_voice(SlowSource(chunks), engine)
    heard = []
    voice.line_heard.connect(lambda i, t: heard.append(t))
    voice.start("mock", TranslationContext(), None)
    try:
        assert wait_for(qapp, lambda: len(heard) == 5)
    finally:
        voice.stop()
    # Ba lượt đầu tự nhận; đủ ba phiếu "en" thì các câu ngắn sau gửi "en"
    assert engine.langs[:3] == [None, None, None]
    assert engine.langs[3:] and set(engine.langs[3:]) == {"en"}


class SilentAfterSource(FakeSource):
    """Phát một đoạn rồi không gửi mẫu nào (WASAPI khi loa ngừng phát)."""

    def __init__(self, chunks):
        super().__init__(chunks)
        self.restarts = 0

    def restart(self):
        self.restarts += 1
        self.name = f"loa {self.restarts}"


def test_listen_loop_fills_silence_and_reopens_idle_source(qapp, monkeypatch):
    import dichtat.app.voice_mode as vm
    from dichtat.core.models import TranslationContext

    monkeypatch.setattr(vm, "REOPEN_AFTER_S", (0.6, 5.0))
    # Câu nói rồi loa im hẳn: không bơm im lặng thì câu cuối treo mãi trong bộ cắt câu
    probs = [0.9] * 20
    source = SilentAfterSource([np.full(20 * WINDOW, 0.3, dtype=np.float32)])
    engine = FakeEngine(["Last words."])
    from dichtat.app.voice_mode import VoiceTranslator
    from dichtat.engines.translate.mock import MockTranslator

    voice = VoiceTranslator(
        source_factory=lambda: source,
        engine_factory=lambda: engine,
        translator_factory=lambda name: MockTranslator(),
        db_factory=lambda: Database(":memory:"),
        segmenter_factory=lambda: UtteranceSegmenter(ScriptVad(probs), pad_ms=0),
        min_call_s=0.0,
    )
    heard, notices = [], []
    voice.line_heard.connect(lambda i, t: heard.append(t))
    voice.notice.connect(lambda t, s: notices.append(t))
    voice.start("mock", TranslationContext(), "en")
    try:
        assert wait_for(qapp, lambda: heard == ["Last words."], timeout=3.0)
        assert wait_for(qapp, lambda: source.restarts >= 1, timeout=3.0)
    finally:
        voice.stop()
    assert voice.stats["reopened"] >= 1
    assert any("loa 1" in n for n in notices)  # đổi loa thì báo đang nghe loa nào


# ----------------------------------------------------------------- phụ đề


def test_subtitle_board_lines_and_expiry():
    from dichtat.render.subtitle import SubtitleBoard

    b = SubtitleBoard(max_lines=2, min_show_s=3.0, chars_per_s=10.0, max_show_s=6.0)
    b.heard(1, "One", 0.0)
    b.heard(2, "Two", 1.0)
    b.heard(3, "Three", 2.0)
    assert [ln.line_id for ln in b.lines()] == [2, 3]
    assert not b.translated(1, "Một", 2.5)  # đã trôi khỏi màn hình
    assert b.translated(3, "Ba", 2.5)
    assert b.next_expiry() == 4.0
    assert b.expire(4.1) and [ln.line_id for ln in b.lines()] == [3]
    long = "x" * 200
    b.translated(3, long, 5.0)
    assert b.show_time(b.lines()[0]) == 6.0
    assert not b.expire(10.9) and b.expire(11.0) and b.next_expiry() is None


def test_subtitle_window_layout_and_paint(qapp):
    from PySide6.QtCore import QRect

    from dichtat.render.subtitle import SubtitleWindow, subtitle_rect

    r = subtitle_rect(QRect(0, 0, 1000, 800), 100)
    assert r == QRect(100, 800 - 100 - 64, 800, 100)
    assert subtitle_rect(QRect(10, 10, 100, 50), 100).y() == 10  # không vượt lên trên vùng
    w = SubtitleWindow(font_px=24, show_original=True)
    now = [0.0]
    w._clock = lambda: now[0]
    try:
        w.set_area(QRect(0, 0, 1280, 720))
        assert w.width() == 1024 and w.height() > 24 * 2
        w.on_heard(1, "Run!")
        assert w.paint_blocks() == [("Run!", False)]
        w.on_translated(1, "Chạy!")
        assert w.paint_blocks() == [("Run!", False), ("Chạy!", True)]
        w.show_original = False
        assert w.paint_blocks() == [("Chạy!", True)]
        w.on_translated(99, "lạc")
        img = w.grab()  # chạy paintEvent
        assert not img.isNull()
        assert w._timer.isActive()
        now[0] = 100.0
        w._on_timer()
        assert w.paint_blocks() == [] and not w._timer.isActive()
        w.grab()
        w.on_heard(2, "x")
        w.clear()
        assert w.paint_blocks() == []
    finally:
        w.close()
        w.deleteLater()


# ----------------------------------------------------------------- nối vào app


def test_controller_voice_toggle(qapp, monkeypatch):
    from PySide6.QtCore import QEvent

    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import SnipController
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map

    m = screen_map(qapp)
    source = FakeSource([np.ones(100, np.float32)])
    engine = FakeEngine(["Behind you!"])
    voice, _ = make_voice(source, engine)
    c = SnipController(
        qapp,
        Settings(translator="mock", voice_lang="ja"),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda s: None,
        db_factory=lambda: Database(":memory:"),
        voice=voice,
    )
    toggled, status = [], []
    c.voice_toggled.connect(toggled.append)
    c.status.connect(status.append)
    try:
        c.toggle_voice()
        assert c.voice_mode() and toggled == [True] and c.subtitles.isVisible()
        assert wait_for(qapp, lambda: any(t for t, ok in c.subtitles.paint_blocks() if ok))
        assert c.subtitles.paint_blocks()[-1] == ("[vi] Behind you!", True)
        assert engine.langs == ["ja"]
        assert any("Đang nghe" in s for s in status)
        c.toggle_voice()
        assert not c.voice_mode() and toggled == [True, False]
        assert not c.subtitles.isVisible() and status[-1] == "Đã tắt dịch giọng nói"
        c.stop_voice()  # tắt lần nữa: không làm gì
        assert toggled == [True, False]
        # luồng tự dừng vì lỗi: app tắt dịch giọng nói và báo lý do
        voice._source_factory = lambda: FakeSource([], fail="không có loa")
        c.set_voice(True)
        assert wait_for(qapp, lambda: not c.voice_mode())
        assert "không có loa" in status[-1] and toggled[-1] is False
    finally:
        c.stop()
        c.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_controller_voice_engine_cache_and_area(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QEvent

    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import SnipController
    from dichtat.core.models import Rect
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map

    monkeypatch.setenv("DICHTAT_HOME", str(tmp_path))
    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(translator="mock", voice_model="small"),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda s: None,
        db_factory=lambda: Database(":memory:"),
    )
    try:
        assert (
            Settings().voice_model == "sensevoice"
        )  # mặc định từ 24/12: nhanh hơn Whisper ~30 lần
        e1 = c._voice_engine()
        assert e1.model_name == "small" and c._voice_engine() is e1
        c.settings.voice_model = "base"
        assert c._voice_engine().model_name == "base"
        c.settings.voice_model = "khong-co"
        assert c.voice_engine_preview() is None
        assert c._voice_lang() is None
        c.settings.voice_lang = "ko"
        assert c._voice_lang() == "ko"

        class Api:
            def __init__(self, rect):
                self._rect = rect

            def alive(self, hwnd):
                return True

            def rect(self, hwnd):
                return self._rect

        lg = m.logical
        c._source_hwnd = 0
        area = c._subtitle_area()
        assert area.width() > 0
        c._source_hwnd = 5
        p = m.physical
        c.window_scanner._api_given = Api(Rect(p.x, p.y, p.w, p.h))
        area = c._subtitle_area()
        assert (area.x(), area.y(), area.width(), area.height()) == (lg.x, lg.y, lg.w, lg.h)
        c.window_scanner._api_given = Api(Rect(p.x, p.y, 100, 100))  # cửa sổ nhỏ: theo cả màn hình
        assert c._subtitle_area().width() == lg.w
    finally:
        c.stop()
        c.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_settings_dialog_voice_fields(qapp):
    from PySide6.QtCore import QEvent

    from dichtat.app.settings import Settings
    from dichtat.app.settings_dialog import SettingsDialog

    dlg = SettingsDialog(Settings(voice_model="base", voice_lang="ja", voice_font_px=30))
    try:
        assert dlg.voice_model.currentData() == "base" and dlg.voice_lang.currentData() == "ja"
        dlg.voice_model.setCurrentIndex(dlg.voice_model.findData("small"))
        dlg.voice_lang.setCurrentIndex(dlg.voice_lang.findData("auto"))
        dlg.voice_original.setChecked(False)
        dlg.voice_font.setValue(40)
        s = dlg.collect()
        assert (s.voice_model, s.voice_lang, s.voice_show_original, s.voice_font_px) == (
            "small",
            "auto",
            False,
            40,
        )
        assert s.hotkey_voice == "Ctrl+Alt+V"
    finally:
        dlg.close()
        dlg.deleteLater()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_voice_test_helpers(qapp, monkeypatch):
    from dichtat.app import self_test
    from dichtat.app.settings import Settings

    assert self_test.word_accuracy("Find the blacksmith", "find the Blacksmith!") == 1.0
    assert self_test.word_accuracy("find a smith", "find the blacksmith") == pytest.approx(1 / 3)
    assert self_test.word_accuracy("x", "") == 0.0
    assert self_test._ps_quote("O'Brien") == "'O''Brien'"
    monkeypatch.setattr(sys, "platform", "linux")
    assert self_test.run_voice_test(qapp, Settings()) == 1


def test_segmenter_cuts_long_speech_at_shorter_pause():
    # Câu ngắn (1 s) rồi lặng 400 ms: chưa cắt (có thể chỉ là ngắt hơi giữa câu).
    vad = ScriptVad([0.9] * 31 + [0.0] * 13)
    seg = UtteranceSegmenter(vad, silence_ms=700, long_after_s=3.0, long_silence_ms=400, pad_ms=0)
    assert seg.feed(frames(44)) == [] and seg.active
    # Câu đã dài (3,5 s) rồi lặng 400 ms: cắt luôn, không chờ đủ 700 ms.
    vad = ScriptVad([0.9] * 110 + [0.0] * 13)
    seg = UtteranceSegmenter(vad, silence_ms=700, long_after_s=3.0, long_silence_ms=400, pad_ms=0)
    out = seg.feed(frames(123))
    assert len(out) == 1 and out[0].size == (110 + round(400 / 32)) * WINDOW


def test_whisper_transcribe_many_splits_by_timestamps(monkeypatch, tmp_path):
    from dichtat.engines.stt.whisper import BATCH_GAP_S, FasterWhisperEngine, span_index

    def seg(text, start, end, ns=0.1, lp=-0.3):
        return types.SimpleNamespace(
            text=text, start=start, end=end, no_speech_prob=ns, avg_logprob=lp
        )

    # Hai câu 2 s và 1 s, cách 0,5 s: câu 1 là [0, 2], câu 2 là [2,5, 3,5]
    calls = install_fake_whisper(
        monkeypatch,
        [seg(" Where are you", 0.0, 1.2), seg("going?", 1.2, 2.0), seg("Home.", 2.6, 3.4, 0.2)],
    )
    eng = FasterWhisperEngine("small", download_root=tmp_path)
    a, b = np.zeros(32000, dtype=np.float32), np.zeros(16000, dtype=np.float32)
    out = eng.transcribe_many([a, b], None)
    assert [t.text for t in out] == ["Where are you going?", "Home."]
    assert [t.duration_s for t in out] == [2.0, 1.0]
    assert out[1].no_speech_prob == 0.2
    run = calls["run"]
    assert run["without_timestamps"] is False  # gộp thì cần mốc thời gian để tách
    assert run["temperature"] == 0.0
    total_s = 3.0 + BATCH_GAP_S
    assert run["max_new_tokens"] == int(10 * total_s) + 30
    # Một câu: không cần mốc thời gian; câu không ra chữ thì coi như im lặng
    install_fake_whisper(monkeypatch, [])
    (empty,) = FasterWhisperEngine("small", download_root=tmp_path).transcribe_many([a], "en")
    assert empty.text == "" and empty.no_speech_prob == 1.0 and empty.language_prob == 1.0
    assert span_index([(0.0, 2.0), (2.5, 3.5)], 2.0, 2.4) == 0  # giữa khoảng lặng: câu gần hơn
    assert span_index([(0.0, 2.0), (2.5, 3.5)], 2.3, 2.6) == 1


def test_segmenter_cuts_overlong_speech_at_quietest_frame():
    # 70 khung nói liền (quá 2 s), khung 55 gần như lặng: cắt ở đó, phần sau mở câu kế tiếp
    probs = [0.9] * 70
    probs[55] = 0.4
    vad = ScriptVad(probs + [0.0] * 30)
    seg = UtteranceSegmenter(vad, max_s=2.0, pad_ms=0, silence_ms=500, cut_window_s=1.5)
    out = seg.feed(frames(100))
    assert out[0].size == 56 * WINDOW
    assert len(out) == 2 and out[1].size == (70 - 56 + 16) * WINDOW


def test_wav_file_source_paces_in_real_time_and_goes_silent(tmp_path):
    import wave

    from dichtat.app.dialogue_test import WavFileSource, load_wav_16k

    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as w:  # 0,3 s stereo 32 kHz
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(32000)
        w.writeframes((np.full((9600, 2), 8000, dtype=np.int16)).tobytes())
    audio = load_wav_16k(path)
    assert abs(audio.size - 4800) <= 40 and abs(float(np.median(audio)) - 8000 / 32768) < 1e-3
    src = WavFileSource(audio, chunk_s=0.1)
    src.start()
    t0 = time.monotonic()
    got = 0
    while got < audio.size and time.monotonic() - t0 < 2.0:
        got += src.read(0.25).size
    assert got == audio.size
    assert 0.25 <= time.monotonic() - t0 <= 0.6  # đúng nhịp thời gian thật
    assert src.read(0.05).size == 0  # hết tệp: không gửi mẫu nào, như loa ngừng phát


def test_live_min_call_spacing_depends_on_translator():
    from dataclasses import replace

    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import live_min_call_s

    s = Settings()
    assert live_min_call_s(replace(s, translator="gemini", window_min_call_ms=4000)) == 2.0
    assert live_min_call_s(replace(s, translator="ollama", window_min_call_ms=4000)) == 0.3
    assert live_min_call_s(replace(s, translator="gemini", window_min_call_ms=1000)) == 1.0


def test_clean_transcript_trims_whisper_loops_instead_of_dropping():
    from dichtat.engines.stt.base import clean_transcript

    loop = Transcript(
        "We have to leave now. Thank you. Thank you. Thank you. Thank you. Thank you.",
        avg_logprob=-0.3,
    )
    got = clean_transcript(loop)
    assert got is not None and got.text == "We have to leave now. Thank you."
    # lặp mà cắt xong chỉ còn "la" là nhạc: bỏ như trước
    assert clean_transcript(Transcript("la la la la la la la la", avg_logprob=-0.2)) is None
    real = Transcript("Get to the bridge before the guards arrive!", avg_logprob=-0.2)
    assert clean_transcript(real) is real
    assert clean_transcript(Transcript("Thanks for watching!", avg_logprob=-0.2)) is None


def test_translate_context_skips_lines_heard_long_ago():
    from dichtat.app.voice_mode import CONTEXT_MAX_AGE_S, VoiceLine
    from dichtat.core.models import TranslationContext
    from dichtat.core.service import TranslationService
    from dichtat.engines.translate.mock import MockTranslator

    class CtxTranslator(MockTranslator):
        def __init__(self):
            super().__init__()
            self.contexts = []

        def translate(self, segments, ctx):
            self.contexts.append(ctx)
            return super().translate(segments, ctx)

    now = [1000.0]
    voice, _ = make_voice(
        FakeSource([]), FakeEngine([]), min_call_s=0.0, stale_s=600.0, clock=lambda: now[0]
    )
    voice.ctx = TranslationContext()
    tr = CtxTranslator()
    service = TranslationService(tr, Database(":memory:"))
    stop = threading.Event()
    old_t = now[0] - CONTEXT_MAX_AGE_S - 5
    voice._recent.extend([(1, "Old scene line", old_t), (2, "Just said this", now[0] - 3)])
    voice._recent_vi = {2: "Vừa nói câu này"}
    voice._recent.append((3, "What now?", now[0]))
    voice._pending = [VoiceLine(3, "What now?", "en", now[0])]
    voice.translate_step(service, stop)
    assert [c.recent_lines for c in tr.contexts] == [["Just said this => Vừa nói câu này"]]


def test_listening_status_names_sensevoice_languages(qapp):
    """SenseVoice đoán sai mọi tiếng ngoài 5 thứ tiếng nó biết: lúc bắt đầu nghe phải nói rõ."""
    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import SnipController
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map

    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(translator="mock", voice_model="sensevoice"),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda s: None,
        db_factory=lambda: Database(":memory:"),
    )
    got = []
    c.status.connect(got.append)
    try:
        c._voice_on = True
        c._on_voice_state("listening")
        assert "chỉ nghe Anh, Trung, Nhật, Hàn" in got[-1]
        c.settings.voice_model = "small"
        c._on_voice_state("listening")
        assert "SenseVoice" not in got[-1]
    finally:
        c._voice_on = False
        c.stop()


# ----------------------------------------------------------------- bản nháp


class SlowMock:
    model_id = "mock"

    def __init__(self, delay=0.0, error=None):
        self.delay, self.error, self.sent = delay, error, []

    def translate(self, segments, ctx):
        self.sent.append([s.text for s in segments])
        time.sleep(self.delay)
        if self.error is not None:
            raise self.error
        return {s.region_id: f"[vi] {s.text}" for s in segments}


class Drafter(SlowMock):
    model_id = "nhap"
    last_cacheable = False

    def translate(self, segments, ctx):
        return {k: v.replace("[vi]", "[nháp]") for k, v in super().translate(segments, ctx).items()}


def start_with_drafts(translator, drafter, langs, on=True):
    from dichtat.app.voice_mode import SOURCE_TEXT
    from dichtat.core.models import TranslationContext

    voice, _ = make_voice(
        None, None, translator, draft_factory=lambda lang: langs.append(lang) or drafter
    )
    voice.drafts_on = on
    shown = []
    voice.line_drafted.connect(lambda i, t: shown.append((i, t)))
    voice.line_translated.connect(lambda i, t: shown.append((i, t)))
    voice.start("x", TranslationContext(source_lang="en"), None, source=SOURCE_TEXT)
    return voice, shown


def test_draft_subtitle_shows_before_the_main_translation(qapp):
    langs = []
    voice, shown = start_with_drafts(SlowMock(0.5), Drafter(), langs)
    try:
        voice.add_text("Watch out!", "en")
        assert wait_for(qapp, lambda: len(shown) == 2, timeout=3.0)
        assert shown == [(1, "[nháp] Watch out!"), (1, "[vi] Watch out!")]
        voice.add_text("Behind you.")  # Live Captions không báo tiếng: dùng tiếng của hồ sơ
        assert wait_for(qapp, lambda: len(shown) == 4, timeout=3.0)
        assert langs == ["en"] and voice.stats["drafts"] == 2
    finally:
        voice.stop()


def test_draft_stays_when_the_main_translator_is_blocked(qapp):
    from dichtat.engines.translate.base import TranslationError

    voice, shown = start_with_drafts(
        SlowMock(error=TranslationError("hết lượt", fatal=True)), Drafter(), []
    )
    try:
        voice.add_text("Watch out!", "en")
        assert wait_for(qapp, lambda: shown == [(1, "[nháp] Watch out!")], timeout=3.0)
    finally:
        voice.stop()


def test_broken_or_disabled_drafts_leave_the_main_translation_alone(qapp):
    broken = Drafter(error=RuntimeError("không có mạng"))
    for drafter, on, tried in ((broken, True, 1), (None, True, 0), (Drafter(), False, 0)):
        voice, shown = start_with_drafts(SlowMock(), drafter, [], on)
        try:
            voice.add_text("One line.", "en")
            voice.add_text("Two lines.", "en")
            assert wait_for(qapp, lambda s=shown: len(s) == 2, timeout=3.0)
            assert [t for _, t in sorted(shown)] == ["[vi] One line.", "[vi] Two lines."]
            time.sleep(0.05)
            assert drafter is None or len(drafter.sent) == tried  # lỗi một lần thì thôi hẳn
        finally:
            voice.stop()


def test_board_keeps_the_real_translation_when_the_draft_comes_late():
    from dichtat.render.subtitle import SubtitleBoard

    board = SubtitleBoard()
    board.heard(1, "Hello", 0.0)
    assert board.drafted(1, "Xin chào (nháp)", 0.1)
    assert board.lines()[0].draft
    assert board.translated(1, "Chào cậu", 1.0)
    assert not board.lines()[0].draft
    assert not board.drafted(1, "Xin chào (nháp)", 1.1)
    assert board.lines()[0].translation == "Chào cậu"
    board.heard(2, "there", 2.0)
    board.joined(2, 1, "Hello there")
    assert board.drafted(2, "Chào đằng ấy", 2.1)  # bản nháp cả câu thay các mẩu
    assert [(ln.line_id, ln.original) for ln in board.lines()] == [(2, "Hello there")]
    assert not board.drafted(9, "x", 3.0)


def test_voice_follows_a_change_of_language(qapp):
    """Nghe tiếng Nhật rồi mở video tiếng Hàn: câu sau phải ghi là tiếng Hàn, không giữ "ja"."""
    from dichtat.core.models import TranslationContext

    class Ear:
        auto_min_s = 1.0
        lines = [("こんにちは", "ja")] * 4 + [("안녕하세요", "ko")] * 2

        def __init__(self):
            self.left = list(self.lines)

        def transcribe(self, audio, language):
            text, lang = self.left.pop(0)
            return Transcript(text, language or lang, 0.0, -0.1, audio.size / 16000, 0.95)

    chunks = [np.ones(24000, dtype=np.float32) for _ in range(6)]
    voice, _ = make_voice(FakeSource(chunks), Ear())
    voice.live_on = False
    seen = []
    add = voice._add_line
    voice._add_line = lambda text, lang, *rest: (seen.append(lang), add(text, lang, *rest))
    voice.start("mock", TranslationContext(), None)
    try:
        assert wait_for(qapp, lambda: len(seen) == 6)
    finally:
        voice.stop()
    assert seen == ["ja"] * 4 + ["ko"] * 2


def test_voice_pairs_the_reply_with_the_line_just_heard():
    from dichtat.app.voice_mode import VoiceLine
    from dichtat.core.models import TranslationContext
    from dichtat.core.service import TranslationService
    from dichtat.engines.translate.mock import MockTranslator

    now = [1000.0]
    voice, _ = make_voice(
        FakeSource([]), FakeEngine([]), min_call_s=0.0, stale_s=600.0, clock=lambda: now[0]
    )
    voice.ctx = TranslationContext()
    shown = {}
    voice.line_translated.connect(lambda i, t: shown.__setitem__(i, t))
    service = TranslationService(MockTranslator(), Database(":memory:"))
    voice._recent.append((1, "Have you eaten?", now[0] - 3))
    voice._recent_vi = {1: "Con ăn chưa?"}
    voice._recent.append((2, "I have.", now[0]))
    voice._pending = [VoiceLine(2, "I have.", "en", now[0])]
    voice.translate_step(service, threading.Event())
    assert shown[2] == "Rồi."
