"""Bản dịch nháp bằng model dịch Firefox: tải và kiểm model, tách câu, giao diện bộ dịch.

Phần chạy model thật chỉ thử khi có sẵn thư mục model (DICHTAT_FX_MODEL), vì model nặng 32 MB.
"""

import gzip
import hashlib
import os
from pathlib import Path

import pytest

from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate import firefox_mt
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.firefox_mt import (
    FirefoxDraftTranslator,
    install_model,
    split_sentences,
)


def _fake_files(monkeypatch):
    content = {"model.envi.intgemm.alphas.bin": b"model-bytes", "vocab.envi.spm": b"vocab"}
    monkeypatch.setattr(
        firefox_mt, "FILES", {k: hashlib.sha256(v).hexdigest() for k, v in content.items()}
    )
    return content


def test_install_model_checks_hashes_and_keeps_temp_next_to_target(monkeypatch, tmp_path):
    content = _fake_files(monkeypatch)
    seen = []

    def fetch(url, dest):
        seen.append((url, dest.parent.name))
        dest.write_bytes(content[url.rsplit("/", 1)[1].removesuffix(".gz")])

    target = tmp_path / "models" / "firefox-en-vi"
    install_model(target, base_url="https://x/", fetch=fetch)
    assert sorted(p.name for p in target.iterdir()) == sorted(content)
    assert all(parent == "firefox-en-vi.tai-ve" for _, parent in seen)
    assert seen[0][0] == "https://x/model.envi.intgemm.alphas.bin.gz"
    assert not (tmp_path / "models" / "firefox-en-vi.tai-ve").exists()


def test_install_model_rejects_corrupt_or_failed_download(monkeypatch, tmp_path):
    _fake_files(monkeypatch)
    target = tmp_path / "m"
    with pytest.raises(TranslationError, match="hỏng"):
        install_model(target, fetch=lambda url, dest: dest.write_bytes(b"sai"))
    assert not target.exists() and not (tmp_path / "m.tai-ve").exists()

    def offline(url, dest):
        raise OSError("mất mạng")

    with pytest.raises(TranslationError, match="Không tải được"):
        install_model(target, fetch=offline)

    def bad_gzip(url, dest):
        raise gzip.BadGzipFile("hỏng nén")

    with pytest.raises(TranslationError, match="Không tải được"):
        install_model(target, fetch=bad_gzip)


def test_download_gz_unpacks(monkeypatch, tmp_path):
    import io

    class Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.close()

    monkeypatch.setattr(
        firefox_mt.urllib.request, "urlopen", lambda req, timeout: Resp(gzip.compress(b"abc"))
    )
    dest = tmp_path / "f"
    firefox_mt._download_gz("https://x/f.gz", dest)
    assert dest.read_bytes() == b"abc"


def test_split_sentences_keeps_abbreviations_and_quotes():
    assert split_sentences('"My dear Mr. Bennet," said she. "Have you heard?" He had not.') == [
        '"My dear Mr. Bennet," said she.',
        '"Have you heard?"',
        "He had not.",
    ]
    assert split_sentences("Hello world") == ["Hello world"]
    assert split_sentences("") == []
    assert split_sentences("他来了。她走了。") == ["他来了。", "她走了。"]


def test_draft_translator_downloads_once_and_maps_segments(tmp_path):
    installs = []

    class FakeModel:
        def translate(self, texts):
            return [f"vi:{t}" if t != "skip" else "" for t in texts]

    def installer(root):
        installs.append(root)

    tr = FirefoxDraftTranslator(root=tmp_path / "m", installer=installer)
    assert tr.model_id == "firefox-en-vi" and tr.last_cacheable is False
    assert not tr.is_downloaded()
    with pytest.raises(TranslationError, match="nạp"):  # cài giả không tạo tệp: nạp lỗi rõ ràng
        tr.load()
    assert installs == [tmp_path / "m"]
    tr._model = FakeModel()
    segs = [Segment(1, 1, "Hello."), Segment(2, 1, "skip")]
    assert tr.translate(segs, TranslationContext()) == {1: "vi:Hello."}
    assert tr.translate([], TranslationContext()) == {}
    off = FirefoxDraftTranslator(root=tmp_path / "x", download=False)
    with pytest.raises(TranslationError, match="Chưa tải"):
        off.load()


def test_pivot_draft_goes_through_english_and_downloads_each_model_once(tmp_path):
    """Trung/Nhật/Hàn: model xx-en của Mozilla dịch sang tiếng Anh, rồi model Anh-Việt."""
    installs = []

    class Pivot:
        def translate(self, texts):
            return [f"en:{t}" if t != "trống" else "" for t in texts]

    class EnVi:
        def __init__(self):
            self.seen = []

        def translate(self, texts):
            self.seen.append(list(texts))
            return [f"vi:{t}" for t in texts]

    tr = FirefoxDraftTranslator(
        root=tmp_path / "envi",
        source="zh",
        pivot_root=tmp_path / "zhen",
        installer=lambda root: installs.append(("envi", root)),
        pivot_installer=lambda root: installs.append(("zhen", root)),
    )
    assert tr.model_id == "firefox-zh-en-vi" and not tr.is_downloaded()
    with pytest.raises(TranslationError, match="nạp"):  # cài giả không tạo tệp
        tr.load_pivot()
    assert installs == [("zhen", tmp_path / "zhen")]
    tr._pivot_model, envi = Pivot(), EnVi()
    tr._model = envi
    segs = [Segment(1, 1, "他来了。"), Segment(2, 1, "trống")]
    assert tr.translate(segs, TranslationContext()) == {1: "vi:en:他来了。"}
    assert envi.seen == [["en:他来了。"]]  # câu tiếng Anh rỗng không đưa sang Anh-Việt
    with pytest.raises(ValueError):
        FirefoxDraftTranslator(source="vi")
    assert FirefoxDraftTranslator(root=tmp_path / "x").load_pivot() is None


def test_pivot_model_files_are_pinned():
    for source, (url, files) in firefox_mt.PIVOTS.items():
        assert url.startswith(firefox_mt._STORE) and f"/{source}-en/" in url
        assert len(files) == 2 and all(len(h) == 64 for h in files.values())
        assert any(n.startswith("model.") for n in files) and any(n.endswith(".spm") for n in files)


@pytest.mark.skipif(
    not (os.environ.get("DICHTAT_FX_MODEL") and os.environ.get("DICHTAT_FX_ZH")),
    reason="cần thư mục model thật",
)
def test_real_chinese_draft_through_english():
    tr = FirefoxDraftTranslator(
        root=Path(os.environ["DICHTAT_FX_MODEL"]),
        source="zh",
        pivot_root=Path(os.environ["DICHTAT_FX_ZH"]),
        download=False,
    )
    out = tr.translate(
        [Segment(1, 1, "他看着她，轻声说：“别怕，我会保护你。”")], TranslationContext()
    )
    assert "Đừng sợ" in out[1]


@pytest.mark.skipif(not os.environ.get("DICHTAT_FX_MODEL"), reason="cần thư mục model thật")
def test_real_model_translates_story_lines():
    tr = FirefoxDraftTranslator(root=Path(os.environ["DICHTAT_FX_MODEL"]), download=False)
    out = tr.translate(
        [Segment(1, 1, "Get out of my way!"), Segment(2, 1, "CHAPTER II")], TranslationContext()
    )
    assert "Tránh" in out[1] and out[2] == "CHƯƠNG II"
