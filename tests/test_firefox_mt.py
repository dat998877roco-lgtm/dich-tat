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


def _shortlist_bytes(first, lists, vocab_src, magic=0xF11A48D5013417F5):
    import struct

    offsets, flat = [0], []
    for s in range(vocab_src):
        flat += lists.get(s, [])
        offsets.append(len(flat))
    head = struct.pack("<6Q", magic, 0, first, 50, len(offsets), len(flat))
    return head + struct.pack(f"<{len(offsets)}Q", *offsets) + struct.pack(f"<{len(flat)}I", *flat)


def test_shortlist_file_is_read_and_checked(tmp_path):
    f = tmp_path / "lex.50.50.envi.s2t.bin"
    f.write_bytes(_shortlist_bytes(3, {1: [10, 11], 4: [12]}, 6))
    first, offsets, lists = firefox_mt._read_shortlist(f, 20)
    assert first == 3 and list(offsets) == [0, 0, 2, 2, 2, 3, 3] and list(lists) == [10, 11, 12]
    with pytest.raises(ValueError, match="không khớp"):  # từ đích vượt cỡ từ vựng của model
        firefox_mt._read_shortlist(f, 12)
    f.write_bytes(_shortlist_bytes(3, {1: [10]}, 6, magic=1))
    with pytest.raises(ValueError, match="định dạng"):
        firefox_mt._read_shortlist(f, 20)
    f.write_bytes(_shortlist_bytes(3, {1: [10]}, 6)[:-2])
    with pytest.raises(ValueError, match="kích thước"):
        firefox_mt._read_shortlist(f, 20)


def test_shortlist_candidates_add_case_partners():
    """Shortlist chỉ có "▁tiếng" thì vẫn xét "▁Tiếng" (câu đầu đoạn từng ra "tiếng gầm...")."""
    from types import SimpleNamespace

    import numpy as np

    pair = np.full(20, -1)
    pair[10], pair[15] = 15, 10  # 10 = "▁tiếng", 15 = "▁Tiếng"
    model = SimpleNamespace(
        _shortlist=(2, np.array([0, 0, 2, 2]), np.array([10, 11])),
        _always=np.array([0, 1, 5]),
        _case_pair=pair,
    )
    words = firefox_mt.MarianModel._candidates(model, np.array([[1, 2, 99]]))
    assert list(words) == [0, 1, 5, 10, 11, 15]


def test_match_case_keeps_sentence_initial_capital():
    assert firefox_mt.match_case("The dragon roared.", "tiếng gầm.") == "Tiếng gầm."
    assert firefox_mt.match_case('"Get out!"', '"tránh ra!"') == '"Tránh ra!"'
    assert firefox_mt.match_case("iPhone sales", "doanh số") == "doanh số"
    assert firefox_mt.match_case("123", "") == ""


def test_shortlist_downloaded_next_to_existing_model_only(monkeypatch, tmp_path):
    import hashlib

    data = b"shortlist"
    monkeypatch.setitem(
        firefox_mt.SHORTLISTS,
        "en",
        ("https://x/", "lex.t.s2t.bin", hashlib.sha256(data).hexdigest()),
    )
    calls = []

    def fetch(url, dest):
        calls.append(url)
        dest.write_bytes(data)

    root = tmp_path / "envi"
    tr = FirefoxDraftTranslator(root=root, installer=lambda r: None, shortlist_fetch=fetch)
    with pytest.raises(TranslationError):  # chưa có model: không tải shortlist
        tr.load()
    assert calls == []
    root.mkdir()
    for name in firefox_mt.FILES:
        (root / name).write_bytes(b"x")
    with pytest.raises(TranslationError):  # model giả nạp lỗi, nhưng shortlist đã được tải
        tr.load()
    assert calls == ["https://x/lex.t.s2t.bin.gz"] and (root / "lex.t.s2t.bin").read_bytes() == data
    (root / "lex.t.s2t.bin").unlink()
    bad = FirefoxDraftTranslator(
        root=root, installer=lambda r: None, shortlist_fetch=lambda u, d: d.write_bytes(b"sai")
    )
    with pytest.raises(TranslationError):
        bad.load()
    assert not (root / "lex.t.s2t.bin").exists() and not list(root.glob("*.tai-ve"))


def test_pivot_model_files_are_pinned():
    assert set(firefox_mt.SHORTLISTS) == set(firefox_mt.SOURCE_LANGS)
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


class _OracleModel:
    """Giả bộ giải mã: trạng thái ở mỗi bước (khi các từ trước đúng) là one-hot của từ đúng, nên
    phép chiếu cả bảng từ (ma trận đơn vị) chọn đúng; trong tập từ thiếu từ đúng thì chọn từ 1 (sai)
    rồi kết thúc câu."""

    _eos = 0
    _shortlist = (0, None, None)
    _fast = None
    _best = firefox_mt.MarianModel._best

    def __init__(self, truth):
        import numpy as np

        self.truth, self.calls = truth, []
        self._out_t, self._out_b = np.eye(8, dtype=np.float32), np.zeros(8, np.float32)

    def _candidates(self, ids):  # noqa: ARG002
        import numpy as np

        return np.array([0, 1, 3])

    def _decode(self, batch, words, prefixes):
        import numpy as np

        self.calls.append(([r[0] for r in batch], None if words is None else words.tolist()))
        outs, states, ended = [], [], []
        for row, prefix in zip(batch, prefixes, strict=True):
            want = [*self.truth[row[0]], 0]
            seq, h = [], []
            for s, good in enumerate(want):
                right = seq == want[:s]
                h.append(np.eye(8, dtype=np.float32)[good if right else 0])
                if s < len(prefix):
                    tok = prefix[s]
                elif right and (words is None or good in words):
                    tok = good
                else:
                    tok = 1 if right else 0
                if tok == 0:
                    break
                seq.append(tok)
            outs.append(seq)
            states.append(np.stack(h))
            ended.append(True)
        return outs, states, ended


def test_shortlist_choice_is_checked_against_full_vocabulary():
    """Bản shortlist chọn sai ở bước nào thì ép từ đúng ở bước đó và giải mã lại riêng câu ấy."""
    model = _OracleModel({7: [3, 4, 5], 8: [3]})
    out = firefox_mt.MarianModel._greedy(model, [[7], [8]])
    assert out == [[3, 4, 5], [3]]
    assert model.calls == [([7, 8], [0, 1, 3]), ([7], [0, 1, 3, 4]), ([7], [0, 1, 3, 4, 5])]


def test_shortlist_falls_back_to_full_vocabulary_after_too_many_fixes(monkeypatch):
    monkeypatch.setattr(firefox_mt, "SHORTLIST_FIXES", 1)
    model = _OracleModel({7: [3, 4, 5]})
    assert firefox_mt.MarianModel._greedy(model, [[7]]) == [[3, 4, 5]]
    assert model.calls == [([7], [0, 1, 3]), ([7], None)]


@pytest.mark.skipif(not os.environ.get("DICHTAT_FX_MODEL"), reason="cần thư mục model thật")
def test_real_model_shortlist_output_matches_full_vocabulary(monkeypatch):
    """Laptop 24/12: shortlist không kiểm lại cho 10/60 đoạn khác bản đầy đủ ("ngớn", "xiếm").
    Thu nhỏ shortlist (không thêm từ đầu bảng) để bước kiểm phải sửa nhiều lần."""
    model = firefox_mt.MarianModel(os.environ["DICHTAT_FX_MODEL"])
    if model._shortlist is None:
        pytest.skip("thư mục model không có tệp lex")
    texts = [
        "Dine out with us tonight, Jane.",
        "His impertinence was matched only by the slyness with which he concealed it.",
        "What a silly, rattling creature she is, and how garish her bonnet looked!",
        "The carriage rattled over the cobbles. Mud splashed the startled pedestrians.",
    ]
    monkeypatch.setattr(firefox_mt, "SHORTLIST_TOP", 0)
    model._always, model._case_pair = model._shortlist_extras()
    # Từng câu một: bản 8 bit làm tròn theo cả lô, câu khác lô có thể khác vài chữ
    small = model.translate(texts, batch_size=1)
    model._shortlist = None
    assert small == model.translate(texts, batch_size=1)


def test_a_call_to_a_brother_is_drafted_like_a_child_to_a_father(monkeypatch) -> None:
    seen: list[str] = []
    table = {"お父さん、助けて！": "Bố, cứu con!", "お兄ちゃん、助けて！": "Anh ơi, cứu anh!"}

    def fake(texts):  # noqa: ANN001, ANN202
        seen.extend(texts)
        return [table.get(t, "Tuyết rơi") for t in texts]

    draft = FirefoxDraftTranslator(source="ja", download=False)
    monkeypatch.setattr(draft, "_translate_model", fake)
    assert draft._translate_rest(["雪が降る", "お兄ちゃん、助けて！"]) == [
        "Tuyết rơi",
        "Anh ơi, cứu em!",
    ]
    assert seen == ["雪が降る", "お兄ちゃん、助けて！", "お父さん、助けて！"]
