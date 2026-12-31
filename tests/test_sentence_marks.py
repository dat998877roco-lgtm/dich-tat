"""Phụ đề tiếng Anh không dấu câu: thêm dấu, rồi cắt đúng câu."""

import hashlib
import threading

import pytest

from dichtat.core.rolling import CaptionStream
from dichtat.engines.stt.peel import install_model
from dichtat.engines.translate import sentence_marks
from dichtat.engines.translate.sentence_marks import EnglishMarks

SPEECH = (
    "we walked along the river until night then we went home and slept "
    "the next day it rained so nobody wanted to leave the house"
).split()
ENDS = {"slept": ".", "rained": ","}


def _marks(words):
    return [ENDS.get(w, "") for w in words]


def _play(stream, step=2):
    """Mỗi giây thêm `step` từ, hai dòng cuối, mỗi dòng 6 từ. Trả về các câu đã đưa ra."""
    seen = []
    for t, n in enumerate(range(step, len(SPEECH) + step, step)):
        words = SPEECH[:n]
        rows = [" ".join(words[i : i + 6]) for i in range(0, len(words), 6)][-2:]
        stream.feed(rows, float(t))
        if unit := stream.unit(float(t)):
            seen.append(unit)
    for t in (100.0, 102.0, 104.0):
        if unit := stream.unit(t):
            seen.append(unit)
    return seen


def test_units_follow_the_added_marks():
    texts = [u.text for u in _play(CaptionStream(_marks))]
    assert "We walked along the river until night then we went home and slept." in texts
    assert any(t.startswith("The next day it rained, so nobody") for t in texts)
    assert not any("slept. " in t for t in texts)


def test_without_the_model_nothing_changes():
    plain = _play(CaptionStream())
    assert _play(CaptionStream(lambda words: None)) == plain
    assert not any("." in u.text for u in plain)


def test_a_mark_that_comes_late_does_not_freeze_the_caption():
    """Dấu chấm chỉ có khi đã thấy 5 từ sau nó: vài từ câu sau đã hiện chung rồi."""

    def late(words):
        return [m if i < len(words) - 5 else "" for i, m in enumerate(_marks(words))]

    texts = [u.text for u in _play(CaptionStream(late))]
    assert texts[-1].endswith("wanted to leave the house")


def test_marks_already_placed_do_not_move():
    calls = []

    def fickle(words):
        calls.append(len(words))
        return ["." if w == ("slept" if len(calls) < 9 else "home") else "" for w in words]

    texts = [u.text for u in _play(CaptionStream(fickle))]
    assert "leave the house" in texts[-1]


def test_captions_with_their_own_marks_are_left_alone():
    asked = []
    stream = CaptionStream(lambda words: asked.append(words) or [""] * len(words))
    stream.feed(["We went home. Then it rained", "and we slept."], 0.0)
    unit = stream.unit(0.0)
    assert unit is not None and unit.text.startswith("We went home. Then")
    assert not asked


def test_other_languages_never_load_the_model():
    marks = EnglishMarks(fetch=lambda url, dest: pytest.fail("không được tải"))
    assert marks(["xin", "chào"]) is None
    assert marks.state == "idle"


def test_failed_download_keeps_the_old_way(tmp_path):
    tried = threading.Event()

    def fetch(url, dest):
        tried.set()
        raise OSError("mất mạng")

    marks = EnglishMarks(tmp_path / "m", fetch)
    assert marks(["hello", "there"]) is None
    assert tried.wait(5)
    for t in threading.enumerate():
        if t.name == "marks-load":
            t.join(5)
    assert marks.state == "failed" and marks(["hello", "there"]) is None


def test_install_checks_every_file(tmp_path):
    def fetch(url, dest):
        assert url.startswith(sentence_marks.URL)
        dest.write_bytes(b"x")

    good = {"a": hashlib.sha256(b"x").hexdigest()}
    install_model(tmp_path / "ok", fetch, good, sentence_marks.URL)
    assert (tmp_path / "ok" / "a").read_bytes() == b"x"
    with pytest.raises(OSError):
        install_model(tmp_path / "bad", fetch, sentence_marks.FILES, sentence_marks.URL)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    ("word", "after", "goes_on"),
    [
        ("are", ["we"], True),
        ("are", ["so"], False),
        ("are", [], False),
        ("the", ["we"], True),
        ("I\u2019m".lower(), [], True),
        ("river", ["we"], False),
    ],
)
def test_words_that_cannot_end_a_sentence(word, after, goes_on):
    assert sentence_marks._goes_on(word, after) is goes_on


def test_a_sentence_inside_the_unit_starts_with_a_capital():
    stream = CaptionStream(lambda ws: ["." if w == "right" else "" for w in ws])
    stream.feed(["right well then we walked along", "the river until"], 0.0)
    unit = stream.unit(5.0)
    assert unit is not None and unit.text.startswith("Right. Well then we")
