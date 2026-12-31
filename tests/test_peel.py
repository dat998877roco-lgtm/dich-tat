"""Đọc lại câu tiếng Anh bằng Peel Listen 1: tải model, dấu câu, lúc nào giữ câu SenseVoice."""

import hashlib
import threading
import time

import numpy as np
import pytest

import dichtat.engines.stt.peel as mod
from dichtat.engines.stt.base import Transcript, clean_transcript
from dichtat.engines.stt.sensevoice import SENSEVOICE_LIMITS, SenseVoiceEngine
from dichtat.engines.stt.spoken_numbers import to_digits

LONG = np.zeros(4 * mod.SAMPLE_RATE, np.float32)


@pytest.fixture
def fetch(monkeypatch):
    data = {name: name.encode() * 50 for name in mod.FILES}
    monkeypatch.setattr(mod, "FILES", {n: hashlib.sha256(b).hexdigest() for n, b in data.items()})

    def get(url, dest):
        assert mod.COMMIT in url
        dest.write_bytes(data[url.rsplit("/", 1)[1]])

    return get


def _wait(reader):
    for _ in range(200):
        if reader.state != "loading":
            return
        time.sleep(0.01)


def test_install_checks_the_files(fetch, tmp_path):
    folder = tmp_path / "Dữ liệu" / "peel"
    mod.install_model(folder, fetch)
    assert mod.is_downloaded(folder)
    assert [p.name for p in folder.parent.iterdir()] == ["peel"]  # không để lại tệp tạm


def test_install_refuses_a_changed_file(fetch, tmp_path):
    def broken(url, dest):
        fetch(url, dest)
        dest.write_bytes(dest.read_bytes()[:-1])

    with pytest.raises(OSError):
        mod.install_model(tmp_path / "peel", broken)
    assert list(tmp_path.iterdir()) == []


def test_reader_loads_in_the_background_and_skips_short_or_long_audio(fetch, tmp_path, monkeypatch):
    loading = threading.Event()  # giữ việc tải chưa xong tới khi thử xong câu đầu

    class Model:
        def __init__(self, folder, threads):
            assert mod.is_downloaded(folder)
            loading.wait(5)

        def read(self, audio):
            return "Hello there."

    monkeypatch.setattr(mod, "PeelListen", Model)
    reader = mod.EnglishReader(1, tmp_path / "peel", fetch)
    assert reader.read(LONG[: mod.SAMPLE_RATE]) is None and reader.state == "idle"
    assert reader.read(LONG) is None  # đang tải: câu này giữ của SenseVoice
    loading.set()
    _wait(reader)
    assert reader.read(LONG) == "Hello there."
    assert reader.read(np.zeros(26 * mod.SAMPLE_RATE, np.float32)) is None


def test_reader_gives_up_when_offline_or_broken(fetch, tmp_path):
    def offline(url, dest):
        raise OSError("mất mạng")

    for get in (offline, fetch):  # fetch đưa tệp không phải model
        reader = mod.EnglishReader(1, tmp_path / "peel", get)
        reader.read(LONG)
        _wait(reader)
        assert reader.state == "failed" and reader.read(LONG) is None


@pytest.mark.parametrize(
    ("raw", "text"),
    [
        ("hey <cap> peel <cap> <,> it 's me <.>", "Hey Peel, it 's me."),
        ("the nasa <upp> <?>", "the NASA?"),
        ("<.> <cap> <unk>", ""),
    ],
)
def test_tidy(raw, text):
    assert mod.tidy(raw) == text


@pytest.mark.parametrize(
    ("said", "text"),
    [
        ("Fifty three people at seven thirty pm.", "53 people at 7:30 pm."),
        ("In twenty twenty, one of them left.", "In 2020, one of them left."),
        ("I have two dogs.", "I have two dogs."),
        ("", ""),
    ],
)
def test_numbers_become_digits(said, text):
    assert to_digits(said) == text


def _search(frames):
    """Bộ dò chùm chạy với ba phần giả: mỗi khung là điểm của bốn mẩu chữ."""
    model = mod.PeelListen.__new__(mod.PeelListen)
    model._silent, model._seen = {0, 3}, {}

    class Decoder:
        def run(self, _, feed):
            return [np.zeros((len(feed["y"]), 1), np.float32)]

    class Joiner:
        def run(self, _, feed):
            return [np.pad(feed["encoder_out"], ((0, 0), (0, 4)), constant_values=-50.0)]

    model._decoder, model._joiner = Decoder(), Joiner()
    return model._search(np.array(frames, np.float32))


def test_search_drops_blank_and_unknown():
    assert _search([[0, 9, 0, 0], [9, 0, 0, 0], [0, 0, 0, 9], [0, 0, 9, 0]]) == (1, 2)
    assert _search([[9, 0, 0, 0]] * 3) == ()


@pytest.mark.parametrize(
    ("lang", "logprob", "again", "text"),
    [
        ("en", -0.1, "Zack can't be trusted.", "Zack can't be trusted."),
        ("ja", -0.1, "Zack can't be trusted.", "Zac can't be trust"),
        ("en", -0.9, "Zack can't be trusted.", "Zac can't be trust"),  # câu nghi bịa
        ("en", -0.1, None, "Zac can't be trust"),
        ("en", -0.1, "Yeah.", "Zac can't be trust"),  # nghe hụt
        ("en", -0.1, "", "Zac can't be trust"),  # câu dài: không bỏ chỉ vì Peel để trống
    ],
)
def test_refine_replaces_only_clear_english_lines(tmp_path, lang, logprob, again, text):
    engine = SenseVoiceEngine(threads=1, download_root=tmp_path)
    engine._english.read = lambda audio: again
    heard = Transcript("Zac can't be trust", lang, 0.0, logprob, 4.0, 1.0)
    assert engine.refine(heard, LONG).text == text


def test_noise_heard_as_yeah_is_dropped(tmp_path):
    engine = SenseVoiceEngine(threads=1, download_root=tmp_path)
    engine._english.read = lambda audio: ""
    out = engine.refine(Transcript("Yeah.", "en", 0.0, -0.1, 4.0, 1.0), LONG)
    assert clean_transcript(out, SENSEVOICE_LIMITS, False) is None
