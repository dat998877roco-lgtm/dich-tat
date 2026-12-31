import hashlib
import io
import tarfile

import numpy as np
import pytest

from dichtat.engines.stt import sensevoice
from dichtat.engines.stt.base import WHISPER_LIMITS, SttError, Transcript, clean_transcript
from dichtat.engines.stt.factory import make_stt_engine, stt_label
from dichtat.engines.stt.sensevoice import (
    PACKAGE,
    SENSEVOICE_LIMITS,
    SenseVoiceEngine,
    install_model,
)


def _tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:bz2") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _fetcher(data: bytes, calls: list):
    def fetch(url, dest, progress):
        calls.append(url)
        dest.write_bytes(data)
        if progress is not None:
            progress(len(data), len(data))

    return fetch


@pytest.fixture
def fake_files(monkeypatch):
    content = {"model.int8.onnx": b"onnx-bytes", "tokens.txt": b"<blk> 0\n"}
    monkeypatch.setattr(
        sensevoice,
        "FILES",
        {k: hashlib.sha256(v).hexdigest() for k, v in content.items()},
    )
    return content


def test_install_model_takes_only_needed_files(tmp_path, fake_files):
    archive = _tar(
        {
            f"{PACKAGE}/model.int8.onnx": fake_files["model.int8.onnx"],
            f"{PACKAGE}/tokens.txt": fake_files["tokens.txt"],
            f"{PACKAGE}/test_wavs/en.wav": b"RIFF",
            f"{PACKAGE}/export-onnx.py": b"print()",
        }
    )
    calls: list = []
    target = tmp_path / "models" / PACKAGE
    install_model(target, fetch=_fetcher(archive, calls))
    assert calls == [sensevoice.MODEL_URL]
    assert sorted(p.name for p in target.iterdir()) == ["model.int8.onnx", "tokens.txt"]
    assert (target / "tokens.txt").read_bytes() == fake_files["tokens.txt"]
    # không để lại tệp tạm cạnh thư mục model
    assert sorted(p.name for p in target.parent.iterdir()) == [PACKAGE]


def test_install_model_rejects_corrupt_or_incomplete_package(tmp_path, fake_files):
    target = tmp_path / PACKAGE
    bad = _tar({"x/model.int8.onnx": b"other", "x/tokens.txt": fake_files["tokens.txt"]})
    with pytest.raises(SttError, match="hỏng"):
        install_model(target, fetch=_fetcher(bad, []))
    assert not target.exists() and list(tmp_path.iterdir()) == []
    partial = _tar({"x/tokens.txt": fake_files["tokens.txt"]})
    with pytest.raises(SttError, match="thiếu"):
        install_model(target, fetch=_fetcher(partial, []))
    with pytest.raises(SttError, match="Không tải được"):
        install_model(target, fetch=_fetcher(b"not a tarball", []))
    assert list(tmp_path.iterdir()) == []


class FakeSession:
    """Trả logits dựng sẵn: 4 nhãn đầu rồi chuỗi CTC."""

    def __init__(self, ids, vocab=8):
        self.ids = ids
        self.vocab = vocab
        self.inputs = []

    def run(self, _outputs, feeds):
        self.inputs.append(feeds)
        logits = np.full((len(self.ids), self.vocab), -10.0, dtype=np.float32)
        for row, i in enumerate(self.ids):
            logits[row, i] = 5.0
        return [logits[None]]


def _engine_with(ids):
    eng = SenseVoiceEngine(threads=1)
    eng._sess = FakeSession(ids)
    # 0 blank, 1 en, 2 NEUTRAL, 3 Speech, 4 woitn, 5 ▁hello, 6 ▁world, 7 nospeech
    eng._tokens = {
        0: "<blk>",
        1: "<|en|>",
        2: "<|NEUTRAL|>",
        3: "<|Speech|>",
        4: "<|woitn|>",
        5: "\u2581hello",
        6: "\u2581world",
        7: "<|nospeech|>",
    }
    eng._lang_ids = {"auto": 0, "en": 1, "nospeech": 7, "zh": 2, "ja": 3, "ko": 4, "yue": 5}
    eng._shift = np.zeros(560, dtype=np.float32)
    eng._scale = np.ones(560, dtype=np.float32)
    eng._lfr_m, eng._lfr_n, eng._itn = 7, 6, 1
    return eng


def test_transcribe_reads_tags_and_collapses_ctc():
    eng = _engine_with([1, 2, 3, 4, 5, 5, 0, 6, 6, 0])
    tr = eng.transcribe(np.zeros(16000, dtype=np.float32), None)
    assert tr.text == "hello world"
    assert tr.language == "en" and tr.language_prob > 0.99
    assert tr.no_speech_prob == 0.0 and tr.avg_logprob > -0.01
    assert tr.duration_s == pytest.approx(1.0)
    feeds = eng._sess.inputs[0]
    assert int(feeds["language"][0]) == 0  # tự nhận
    assert feeds["x"].shape[2] == 560  # 80 mel x 7 khung ghép


def test_transcribe_unknown_language_falls_back_to_auto_and_flags_no_speech():
    eng = _engine_with([7, 2, 3, 4, 0, 0])
    tr = eng.transcribe(np.zeros(8000, dtype=np.float32), "fr")
    assert int(eng._sess.inputs[0]["language"][0]) == 0
    assert tr.text == "" and tr.language is None and tr.no_speech_prob == 1.0
    assert clean_transcript(tr, eng.filter_limits) is None
    tr = eng.transcribe(np.zeros(8000, dtype=np.float32), "en")
    assert int(eng._sess.inputs[1]["language"][0]) == 1 and tr.language_prob == 1.0
    empty = eng.transcribe(np.zeros(0, dtype=np.float32), None)
    assert empty.text == "" and len(eng._sess.inputs) == 2


def test_sensevoice_filter_limits_drop_its_noise_guesses():
    # Số đo thật trên mẫu: im lặng/ồn ra "그." (-0,92), "." (-0,77); câu thật -0,01 đến -0,23.
    assert clean_transcript(Transcript("그.", "ko", 0.0, -0.92), SENSEVOICE_LIMITS) is None
    assert clean_transcript(Transcript("I.", "en", 0.0, -0.05), SENSEVOICE_LIMITS) is None
    real = Transcript("조금만 생각을 하면서 살면 훨씬 편할 거야.", "ko", 0.0, -0.023)
    assert clean_transcript(real, SENSEVOICE_LIMITS) is real
    zh = Transcript("开饭时间早上9点至下午5点。", "zh", 0.0, -0.23)
    assert clean_transcript(zh, SENSEVOICE_LIMITS) is zh


def test_factory_picks_engine_by_model_name():
    sv = make_stt_engine("sensevoice", threads=2)
    assert isinstance(sv, SenseVoiceEngine) and sv.model_name == "sensevoice"
    assert getattr(sv, "transcribe_many", None) is None  # mỗi câu một lượt
    wh = make_stt_engine("small", threads=2)
    assert wh.model_name == "small"
    with pytest.raises(ValueError):
        make_stt_engine("bogus")
    assert stt_label("sensevoice") == "SenseVoice" and stt_label("small") == "Whisper small"


# Lời đáp ngắn (đo 31/12/2026): số là độ chắc SenseVoice cho giọng đọc thật hoặc giọng máy.
@pytest.mark.parametrize(
    ("text", "lang", "logprob"),
    [("네.", "ko", -0.06), ("왜?", "ko", -0.13), ("え？", "ja", -0.15), ("好。", "zh", -0.02)],
)
def test_one_letter_answers_are_kept(text, lang, logprob):
    heard = Transcript(text, lang, 0.0, logprob, 1.2)
    assert clean_transcript(heard, SENSEVOICE_LIMITS) is heard


@pytest.mark.parametrize(
    ("text", "lang", "logprob"),
    [
        ("嗯。", "zh", -0.10),  # tiếng lợn kêu, tiếng ngáy
        ("是。", "zh", -0.28),  # tiếng hắt hơi
        ("야.", "ko", -0.49),  # tiếng bò kêu
        ("う。", "ja", -0.35),
        ("2.", "en", -0.02),
        (".", "ko", -0.10),
    ],
)
def test_one_letter_noise_guesses_are_dropped(text, lang, logprob):
    assert clean_transcript(Transcript(text, lang, 0.0, logprob, 1.2), SENSEVOICE_LIMITS) is None


def test_a_very_short_sound_is_only_trusted_when_the_words_are_sure():
    def kept(text, logprob, limits=SENSEVOICE_LIMITS):
        return clean_transcript(Transcript(text, None, 0.0, logprob, 0.6), limits, True) is not None

    assert kept("Stop.", -0.05) and kept("はい。", -0.03) and kept("응.", -0.28)
    assert not kept("Yeah.", -0.03)  # tiếng gõ cũng ra "Yeah." chắc như vậy
    assert not kept("うん。", -0.05) and not kept("嗯嗯。", -0.03)
    assert not kept("是。", -0.04)  # một chữ Hán từ tiếng quá ngắn thì không phân biệt được
    assert not kept("Look at that.", -0.39)
    assert not kept("Stop.", -0.05, WHISPER_LIMITS)  # thang điểm khác, chưa đo
