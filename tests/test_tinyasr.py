"""Đọc lại câu tiếng Hàn bằng TinyASR: tải model, lúc nào dùng, lúc nào giữ câu SenseVoice."""

import gzip
import hashlib
import threading
import time

import numpy as np
import pytest

import dichtat.engines.stt.tinyasr as mod
from dichtat.engines.stt.base import Transcript
from dichtat.engines.stt.sensevoice import SenseVoiceEngine

LONG = np.zeros(4 * mod.SAMPLE_RATE, np.float32)


@pytest.fixture
def files(monkeypatch):
    data = {name: name.encode() * 50 for name in mod.FILES}
    monkeypatch.setattr(mod, "FILES", {n: hashlib.sha256(b).hexdigest() for n, b in data.items()})

    def fetch(url, dest):
        assert mod.COMMIT in url
        dest.write_bytes(gzip.compress(data[url.rsplit("/", 1)[1].removesuffix(".gz")]))

    return fetch


def test_install_unpacks_and_checks_the_files(files, tmp_path):
    folder = tmp_path / "Dữ liệu" / "tinyasr-ko"
    mod.install_model(folder, files)
    assert mod.is_downloaded(folder)
    assert [p.name for p in folder.parent.iterdir()] == ["tinyasr-ko"]  # không để lại tệp tạm


@pytest.mark.parametrize("damage", [lambda b: b[:-9], lambda b: gzip.compress(b"khac")])
def test_install_refuses_broken_files(files, tmp_path, damage):
    def fetch(url, dest):
        files(url, dest)
        dest.write_bytes(damage(dest.read_bytes()))

    folder = tmp_path / "tinyasr-ko"
    with pytest.raises(OSError):
        mod.install_model(folder, fetch)
    assert list(tmp_path.iterdir()) == []


def _wait(reader):
    for _ in range(200):
        if reader.state != "loading":
            return
        time.sleep(0.01)


def test_reader_loads_in_the_background_and_skips_short_audio(files, tmp_path, monkeypatch):
    loading = threading.Event()  # giữ việc tải chưa xong tới khi thử xong câu đầu

    class Asr:
        def __init__(self, folder, threads, library):
            assert mod.is_downloaded(folder)
            loading.wait(5)

        def read(self, audio):
            return "안녕하세요"

    monkeypatch.setattr(mod, "TinyAsr", Asr)
    lib = tmp_path / "tinyasr.dll"
    lib.write_bytes(b"x")
    reader = mod.KoreanReader(1, tmp_path / "ko", lib, files)
    assert reader.read(LONG[: 2 * mod.SAMPLE_RATE]) is None and reader.state == "idle"
    assert reader.read(LONG) is None  # đang tải: câu này giữ của SenseVoice
    loading.set()
    _wait(reader)
    assert reader.read(LONG) == "안녕하세요"


def test_reader_gives_up_without_library_or_network(tmp_path):
    assert mod.KoreanReader(1, tmp_path / "ko", tmp_path / "khong-co.dll").state == "failed"

    def offline(url, dest):
        raise OSError("mất mạng")

    lib = tmp_path / "tinyasr.dll"
    lib.write_bytes(b"x")
    reader = mod.KoreanReader(1, tmp_path / "ko", lib, offline)
    reader.read(LONG)
    _wait(reader)
    assert reader.state == "failed" and reader.read(LONG) is None


def test_reader_gives_up_when_the_library_does_not_load(files, tmp_path):
    lib = tmp_path / "tinyasr.dll"
    lib.write_bytes(b"khong phai thu vien")
    reader = mod.KoreanReader(1, tmp_path / "ko", lib, files)
    reader.read(LONG)
    _wait(reader)
    assert reader.state == "failed"


@pytest.mark.parametrize(
    ("lang", "logprob", "again", "text"),
    [
        ("ko", -0.1, "문명은 사람들이 만든다.", "문명은 사람들이 만든다."),
        ("en", -0.1, "문명은 사람들이 만든다.", "운명은 사람들이 만든다"),
        ("ko", -0.9, "문명은 사람들이 만든다.", "운명은 사람들이 만든다"),  # câu nghi bịa
        ("ko", -0.1, None, "운명은 사람들이 만든다"),
        ("ko", -0.1, "네.", "운명은 사람들이 만든다"),  # nghe hụt
    ],
)
def test_refine_replaces_only_clear_korean_lines(tmp_path, lang, logprob, again, text):
    engine = SenseVoiceEngine(threads=1, download_root=tmp_path)
    engine._korean.read = lambda audio: again
    heard = Transcript("운명은 사람들이 만든다", lang, 0.0, logprob, 4.0, 1.0)
    out = engine.refine(heard, LONG)
    assert (out.text, out.language, out.duration_s) == (text, lang, 4.0)
