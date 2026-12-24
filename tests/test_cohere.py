"""Bộ nhận giọng Cohere: tải model, tính đặc trưng, vòng giải mã, đoán tiếng (model giả)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from dichtat.engines.stt import cohere
from dichtat.engines.stt.base import SttError
from dichtat.engines.stt.cohere import CohereEngine, guess_language, install_model
from dichtat.engines.stt.factory import make_stt_engine, stt_label

VOCAB = {"<eos>": 3, "▁hello": 10, "▁there": 11, "<0xE4>": 12, "<0xBD>": 13, "<0xA0>": 14}


class FakeGraph:
    def __init__(self, run, outputs=()):
        self._run = run
        self._outputs = outputs

    def get_outputs(self):
        return [type("O", (), {"name": n})() for n in self._outputs]

    def run(self, names, feed):
        return self._run(names, feed)


def make_engine(script: list[int]) -> tuple[CohereEngine, list[int]]:
    """Máy giả: sau lời dẫn thì lần lượt nói các mẩu trong `script` (hết thì lặp mẩu cuối)."""
    eng = CohereEngine(threads=1, download_root=_nowhere())
    eng._prompts = {"en": [1, 2], "auto": [1, 9]}
    eng._eos = 3
    eng._tokens = {i: t for t, i in VOCAB.items()}
    eng._special = {3}
    eng._window = np.hanning(400).astype(np.float32)
    eng._mel = np.ones((128, 257), dtype=np.float32)
    fed: list[int] = []

    def encode(_names, feed):
        n = feed["input_features"].shape[1] // 8 + 1
        return [np.zeros((1, n, 768), np.float32), np.ones((1, n), np.int64)]

    cross = ["cache.cross_attention_cache.layers.0.keys"]

    def decode(names, feed):
        fed.append(int(feed["decoder_input_ids"][0, 0]))
        length = feed["input.cache.self_attention_cache.layers.0.keys"].shape[2]
        assert length == len(fed) - 1  # bộ nhớ tự chú ý dài thêm đúng một mỗi bước
        logits = np.zeros((1, 1, 20), np.float32)
        logits[0, 0, script[min(max(len(fed) - 2, 0), len(script) - 1)]] = 20.0
        cache = np.zeros((1, 4, length + 1, 128), np.float32)
        return [logits, *([cache] * (len(names) - 1))]

    eng._enc = FakeGraph(encode)
    eng._cache = FakeGraph(lambda _n, _f: [np.zeros((1, 8, 1, 128), np.float32)], cross)
    eng._dec = FakeGraph(decode)
    return eng, fed


def _nowhere():
    from pathlib import Path

    return Path("khong-co-that")


def test_decode_stops_at_eos_and_joins_byte_tokens():
    eng, fed = make_engine([10, 11, 12, 13, 14, 3])
    tr = eng.transcribe(np.random.default_rng(0).normal(0, 0.1, 16000), "en")
    assert tr.text == "hello there你"
    assert fed == [1, 2, 10, 11, 12, 13, 14]
    assert (tr.language, tr.language_prob, tr.no_speech_prob) == ("en", 1.0, 0.0)
    assert -0.01 < tr.avg_logprob <= 0


def test_endless_repetition_is_cut_by_audio_length():
    eng, fed = make_engine([10])  # không bao giờ kết thúc
    eng.transcribe(np.zeros(16000, np.float32), "en")
    assert len(fed) <= 2 + 16 + cohere._TOKENS_PER_S


def test_unknown_language_uses_auto_prompt():
    eng, fed = make_engine([10, 11, 3])
    tr = eng.transcribe(np.zeros(16000, np.float32), "th")
    assert fed[:2] == [1, 9]
    assert tr.language == "en"


def test_silence_text_and_too_short_audio():
    eng, _ = make_engine([3])
    tr = eng.transcribe(np.zeros(16000, np.float32), "en")
    assert (tr.text, tr.no_speech_prob) == ("", 1.0)
    assert eng.transcribe(np.zeros(100, np.float32), None).text == ""


def test_long_audio_is_split_under_35_seconds():
    eng, _ = make_engine([3])
    sizes = []
    eng._decode = lambda f, m, lang, limit: (sizes.append(f.shape[1]), ([10], 0.0))[1]
    tr = eng.transcribe(np.zeros(16000 * 70, np.float32), "en")
    assert len(sizes) == 3 and max(sizes) <= 3500
    assert tr.text == "hello hello hello"


def test_features_are_normalised_and_last_frame_is_masked():
    eng, _ = make_engine([3])
    eng._mel = np.random.default_rng(1).random((128, 257)).astype(np.float32)
    feats, mask = eng._features(np.random.default_rng(2).normal(0, 0.1, 8000).astype(np.float32))
    assert feats.shape == (1, 51, 128) and mask.sum() == 50 and not mask[0, -1]
    assert np.allclose(feats[0, :50].mean(axis=0), 0, atol=1e-3)
    assert np.allclose(feats[0, :50].std(axis=0, ddof=1), 1, atol=1e-2)
    assert not feats[0, 50].any()


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("그 환자는 왔다.", "ko"),
        ("それは本当ですか", "ja"),
        ("西班牙人开始了", "zh"),
        ("Hôm nay trời đẹp", "vi"),
        ("What are you doing?", "en"),
        ("Most districts are served", "en"),
        ("Los jugadores no llegaron a me", None),
        ("Okay.", None),
        ("", None),
    ],
)
def test_guess_language(text, lang):
    assert guess_language(text) == lang


def test_install_checks_hashes_and_resumes(tmp_path, monkeypatch):
    data = {"a/model.onnx": b"xin chao", "b.json": json.dumps({}).encode()}
    monkeypatch.setattr(
        cohere, "FILES", {n: hashlib.sha256(d).hexdigest() for n, d in data.items()}
    )
    asked = []

    def fetch(url, dest, _progress):
        name = url.removeprefix(cohere.MODEL_URL)
        asked.append(name)
        dest.write_bytes(data[name] if len(asked) != 2 else b"hong")

    with pytest.raises(SttError, match="b.json"):
        install_model(tmp_path / "m", fetch=fetch)
    assert not (tmp_path / "m" / "b.json").exists()
    install_model(tmp_path / "m", fetch=fetch)
    assert asked == ["a/model.onnx", "b.json", "b.json"]  # tệp đã tốt không tải lại
    assert sorted(p.name for p in (tmp_path / "m").rglob("*") if p.is_file()) == [
        "b.json",
        "model.onnx",
    ]


def test_factory_offers_cohere():
    eng = make_stt_engine("cohere-nano", threads=2)
    assert isinstance(eng, CohereEngine) and eng.model_name == "cohere-nano"
    assert stt_label("cohere-nano") == "Cohere Transcribe Nano"
