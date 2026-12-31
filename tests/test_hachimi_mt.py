"""Bản nháp tiếng Trung bằng HachimiMT (engines/translate/hachimi_mt.py).

Phần chạy model thật chỉ thử khi có sẵn thư mục model (DICHTAT_TEST_HACHIMI), vì model nặng 33 MB.
"""

import hashlib
import os
from pathlib import Path

import pytest

from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate import hachimi_mt
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.hachimi_mt import (
    FallbackDraftTranslator,
    HachimiDraftTranslator,
    install_model,
)


def _fake_files(monkeypatch):
    content = {name: f"noi dung {name}".encode() for name in hachimi_mt.FILES}
    monkeypatch.setattr(
        hachimi_mt,
        "FILES",
        {name: hashlib.sha256(data).hexdigest() for name, data in content.items()},
    )
    return content


def test_install_checks_every_file_before_replacing_the_model(tmp_path, monkeypatch):
    content = _fake_files(monkeypatch)
    target = tmp_path / "models" / "hachimi"
    install_model(target, "u/", lambda url, dest: dest.write_bytes(content[url.rsplit("/", 1)[1]]))
    assert sorted(p.name for p in target.iterdir()) == sorted(content)
    # Một tệp hỏng: báo lỗi, model cũ còn nguyên, không để lại thư mục tạm.
    bad = dict(content, **{"model.bin": b"hong"})
    with pytest.raises(TranslationError, match="model.bin"):
        install_model(target, "u/", lambda url, dest: dest.write_bytes(bad[url.rsplit("/", 1)[1]]))
    assert (target / "model.bin").read_bytes() == content["model.bin"]
    assert sorted(p.name for p in target.parent.iterdir()) == ["hachimi"]

    def offline(url, dest):
        raise OSError("mất mạng")

    with pytest.raises(TranslationError, match="mất mạng"):
        install_model(tmp_path / "khac", "u/", offline)
    assert not (tmp_path / "khac").exists()


def test_traditional_characters_become_simplified():
    table = hachimi_mt._simplified()
    assert "國們說這個".translate(table) == "国们说这个"
    assert "魔女 Komona".translate(table) == "魔女 Komona"


def test_spaces_before_punctuation_are_removed():
    """Laptop 25/12: '什么？！！' -> 'Cái gì? ! !'."""
    tidy = hachimi_mt._tidy
    assert tidy("Cái gì? ! !") == "Cái gì?!!"
    assert tidy("Hắn nói : được .") == "Hắn nói: được."
    assert tidy("... Gió lớn quá!") == "... Gió lớn quá!"  # chấm lửng đầu câu giữ nguyên
    assert tidy("Ta... Ta nhất định ngủ thiếp đi rồi!") == "Ta... Ta nhất định ngủ thiếp đi rồi!"
    # Hachimi2 dịch "……" thành "......"
    assert tidy("quần áo và mũ của ta......") == "quần áo và mũ của ta..."


def test_draft_without_model_and_without_download_is_fatal(tmp_path):
    draft = HachimiDraftTranslator(root=tmp_path / "chua-co", download=False)
    assert not draft.is_downloaded() and draft.model_id == "hachimi2-30-qt-zh-vi"
    with pytest.raises(TranslationError) as err:
        draft.translate([Segment(1, 1, "你好")], TranslationContext())
    assert err.value.fatal
    assert draft.translate([], TranslationContext()) == {}


class _Broken:
    model_id = "hong"

    def translate(self, segments, ctx):
        raise TranslationError("không tải được", fatal=True)


class _Echo:
    model_id = "du-phong"

    def __init__(self):
        self.calls = 0

    def translate(self, segments, ctx):
        self.calls += 1
        return {s.region_id: f"[vi] {s.text}" for s in segments}


def test_fallback_draft_switches_for_good_when_the_main_model_fails():
    made = []

    def make():
        made.append(_Echo())
        return made[-1]

    draft = FallbackDraftTranslator(_Broken(), make)
    assert draft.model_id == "hong"
    seg = [Segment(7, 1, "你好")]
    assert draft.translate(seg, TranslationContext()) == {7: "[vi] 你好"}
    assert draft.translate(seg, TranslationContext()) == {7: "[vi] 你好"}
    assert draft.model_id == "du-phong" and len(made) == 1 and made[0].calls == 2
    assert not draft.is_downloaded()  # bộ dịch không có model tải về
    draft._active.is_downloaded = lambda: True
    assert draft.is_downloaded()
    alone = FallbackDraftTranslator(_Broken(), None)
    with pytest.raises(TranslationError):
        alone.translate(seg, TranslationContext())


@pytest.mark.skipif(not os.environ.get("DICHTAT_TEST_HACHIMI"), reason="cần thư mục model thật")
def test_real_model_translates_simplified_and_traditional_alike():
    draft = HachimiDraftTranslator(root=Path(os.environ["DICHTAT_TEST_HACHIMI"]), download=False)
    segs = [
        Segment(1, 1, "市长邀请了四位魔女作为参赛者。"),
        Segment(2, 1, "市長邀請了四位魔女作為參賽者。"),  # phồn thể
        Segment(3, 1, "别插手，\n这是我和他之间的事。"),  # OCR xuống dòng giữa câu
        Segment(4, 1, "これは何ですか"),  # tiếng Nhật: bỏ qua
        Segment(5, 1, "Komona"),  # không có chữ Hán: bỏ qua
    ]
    out = draft.translate(segs, TranslationContext())
    assert set(out) == {1, 2, 3}
    assert out[1] == out[2] and "Thị trưởng" in out[1]
    assert out[3].startswith("Đừng nhúng tay")
