"""Dịch dần câu đang nói dở: chữ nào đã chắc, lúc nào nghe thử, phụ đề đổi ra sao."""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
import pytest

from dichtat.app import voice_mode
from dichtat.context.live_text import LiveText
from dichtat.core.models import TranslationContext
from dichtat.engines.audio import vad as voice_vad
from dichtat.engines.audio.vad import WINDOW, UtteranceSegmenter
from dichtat.engines.stt.base import Transcript
from dichtat.engines.stt.sensevoice import _sentence_ends
from dichtat.render.subtitle import SubtitleBoard
from tests.test_voice import Drafter, make_voice


def _feed(lang, *heard):
    live = LiveText()
    return [live.feed(text, lang) for text in heard]


def test_only_words_heard_twice_the_same_are_translated():
    assert _feed(
        "en",
        "Your ability to.",
        "Their ability to fly.",  # đổi chữ đầu: chưa chắc
        "Their ability to fly helped even.",
        "Their ability to fly helped them evade enemies.",
        "Their ability to fly helped them evade enemies.",
    ) == [
        None,
        None,
        "Their ability to fly",
        None,  # mới thêm được một chữ
        "Their ability to fly helped them evade enemies",
    ]


def test_dangling_words_wait():
    assert _feed("en", "We have to go to the", "We have to go to the")[-1] == "We have to go"
    # Tiếng Nhật, Hàn: động từ ở cuối, chưa hết vế thì chưa dịch.
    assert _feed("ja", "昨日新しい映画を", "昨日新しい映画を")[-1] is None
    whole = "昨日新しい映画を見たけど、あまり"
    assert _feed("ja", whole, whole)[-1] == "昨日新しい映画を見たけど"
    assert _feed("ko", "어제 새 영화를", "어제 새 영화를")[-1] is None
    assert (
        _feed("ko", "어제 영화를 봤는데 별로", "어제 영화를 봤는데 별로")[-1]
        == "어제 영화를 봤는데"
    )
    # Tiếng Trung: chữ cuối có thể là nửa từ.
    assert _feed("zh", "路上有两个残疾人坐", "路上有两个残")[-1] == "路上有两个"


def test_segmenter_shows_the_open_utterance_only_while_speech_goes_on():
    probs = iter([0.9] * 40 + [0.0] * 40)
    seg = UtteranceSegmenter(
        vad=type("V", (), {"__call__": lambda s, f: next(probs), "reset": lambda s: None})()
    )
    assert seg.so_far() is None and seg.seconds == 0
    seg.feed(np.ones(WINDOW * 40, np.float32))
    assert seg.so_far().size == WINDOW * 40
    assert seg.seconds == pytest.approx(40 * 0.032)
    seg.feed(np.zeros(WINDOW * 8, np.float32))
    assert seg.active and seg.so_far() is None  # vừa ngừng nói: đợi cả câu


class _Open:
    """Bộ cắt câu có một câu đang nói dài `seconds` giây."""

    def __init__(self, seconds):
        self.seconds = seconds

    def so_far(self):
        return np.ones(int(self.seconds * 16000), np.float32)


class _Hearing:
    name = "fake"

    def __init__(self, texts):
        self.texts = list(texts)

    def transcribe(self, audio, language=None):
        return Transcript(self.texts.pop(0), "en", 0.05, -0.2, audio.size / 16000)


@pytest.fixture
def live(qapp):  # noqa: ARG001
    drafter = Drafter()
    voice, _ = make_voice(None, None, draft_factory=lambda lang: drafter)  # noqa: ARG005
    voice.ctx = TranslationContext(source_lang="en")
    shown = []
    voice.line_live.connect(lambda a, b: shown.append((a, b)))
    voice._hear_s = 0.2
    return voice, shown


def _round(voice, seconds, engine):
    voice._offer_live(_Open(seconds))
    if voice._live_audio is None:
        return False
    voice._hear_live(engine, None)
    voice.live_step({}, threading.Event())
    return True


def test_live_translation_grows_while_speaking(live):
    voice, shown = live
    engine = _Hearing(["I told you", "I told you never to come", "I told you never to come here"])
    assert not _round(voice, 0.6, engine)  # chưa đủ một giây
    assert _round(voice, 1.1, engine) and shown == []
    assert not _round(voice, 1.6, engine)  # chưa thêm đủ một giây
    assert _round(voice, 2.2, engine) and _round(voice, 3.3, engine)
    assert shown == [
        ("I told you", "[nháp] I told you"),
        ("I told you never to come", "[nháp] I told you never to come"),
    ]
    assert voice.stats["live_heard"] == 3


def test_no_live_listening_on_slow_machines_or_when_busy(live):
    voice, _ = live
    voice._hear_s = None
    voice._offer_live(_Open(3.0))
    assert voice._live_audio is None  # chưa đo được máy nhanh chậm
    voice._hear_s = voice_mode.LIVE_MAX_S + 0.1
    voice._offer_live(_Open(3.0))
    assert voice._live_audio is None
    voice._hear_s = 0.6
    voice._offer_live(_Open(1.5))
    assert voice._live_audio is None  # nghe mất 0,6 s thì 1,8 s mới nghe thử một lần
    voice._offer_live(_Open(1.9))
    assert voice._live_audio is not None
    voice._push_audio(np.ones(16000, np.float32))  # câu đã xong: phần nghe thử bỏ
    assert voice._live_audio is None
    voice._offer_live(_Open(2.5))
    assert voice._live_audio is None  # còn câu trọn đang chờ nhận


def test_finished_utterance_cancels_a_late_live_draft(live):
    voice, shown = live
    voice._live_draft = (voice._utterance, "I told you never", "en")
    voice._utterance += 1
    voice.live_step({}, threading.Event())
    assert shown == []


def test_board_keeps_the_live_text_until_the_sentence_is_translated():
    board = SubtitleBoard(max_lines=2)
    for i in (1, 2):
        board.heard(i, f"câu {i}", 0.0)
        board.translated(i, f"dịch {i}", 0.0)
    board.live("I told you", "Tôi đã bảo", 1.0)
    assert [ln.translation for ln in board.lines()] == ["dịch 1", "dịch 2", "Tôi đã bảo"]
    board.heard(3, "I told you never to come here.", 2.0)
    assert [ln.translation for ln in board.lines()] == ["dịch 2", "Tôi đã bảo"]
    assert board.drafted(3, "Tôi đã bảo đừng đến đây", 2.1)
    assert board.translated(3, "Đã bảo đừng bao giờ tới đây", 3.0)
    assert not board.drafted(3, "muộn", 3.1)
    board.live("Hey", "Này", 4.0)
    board.live("", "", 4.1)
    assert board.lines()[-1].line_id == 3
    board.live("Hey", "Này", 5.0)
    assert board.expire(5.0 + 10.1) and board.lines() == [] and board.next_expiry() is None


def test_live_draft_gets_the_names_the_app_learned(live, monkeypatch):
    """Nửa câu được dịch với cùng tên đã nhớ như câu trọn (TranslationService._with_known_names)."""
    from dataclasses import replace

    from dichtat.core.service import TranslationService

    voice, shown = live
    seen = []
    monkeypatch.setattr(
        TranslationService,
        "_with_known_names",
        lambda self, batch, ctx: replace(ctx, known_names=["Kisaragi => Kisaragi"]),  # noqa: ARG005
    )
    real = voice._draft_factory("en")
    keep = real.translate
    real.translate = lambda segs, ctx: seen.append(ctx.known_names) or keep(segs, ctx)
    engine = _Hearing(["Kisaragi told you", "Kisaragi told you never to come"])
    assert _round(voice, 1.1, engine) and _round(voice, 2.2, engine)
    assert shown and seen == [["Kisaragi => Kisaragi"]]


def test_live_draft_that_only_swaps_filler_words_is_not_shown(live):
    """Laptop 25/12: "chuyển đến thành phố năm ngoái" <-> "... vào năm ngoái" đổi qua lại."""
    voice, shown = live
    drafter = voice._draft_factory("vi")
    said = iter(
        [
            "chuyển đến thành phố năm ngoái",
            "đã chuyển đến thành phố vào năm ngoái",
            "chuyển đến thành phố năm ngoái, nhưng",
            "chuyển đến thành phố năm ngoái, nhưng vẫn về nhà",
        ]
    )
    drafter.translate = lambda segs, ctx: {s.region_id: next(said) for s in segs}  # noqa: ARG005
    engine = _Hearing(
        [
            "My sister moved to the city",
            "My sister moved to the city last year",
            "My sister moved to the city last year but she",
            "My sister moved to the city last year but she still comes",
            "My sister moved to the city last year but she still comes home every",
        ]
    )
    for seconds in (1.1, 2.2, 3.3, 4.4, 5.5):
        _round(voice, seconds, engine)
    assert [b for _, b in shown] == [  # bản thứ hai chỉ thêm "đã", "vào": không hiện
        "chuyển đến thành phố năm ngoái",
        "chuyển đến thành phố năm ngoái, nhưng",
        "chuyển đến thành phố năm ngoái, nhưng vẫn về nhà",
    ]


class _Levels:
    def __init__(self, probs):
        self.probs = iter(probs)

    def __call__(self, frame):
        return next(self.probs)

    def reset(self):
        pass


def _talking(probs):
    seg = UtteranceSegmenter(vad=_Levels(probs))
    seg.feed(np.ones(WINDOW * len(probs), np.float32))
    return seg


def test_open_utterance_is_cut_at_the_pause_beside_a_sentence_mark():
    # 4 s nói liền, hụt tiếng ở khung 70 (2,24 s).
    seg = _talking([0.9] * 70 + [0.1] * 3 + [0.9] * 52)
    done = seg.cut_at(2.2)
    assert done is not None and done.size == WINDOW * 73 and seg.gaps == [None]
    assert seg.active and seg.seconds == pytest.approx(52 * WINDOW / 16000)
    rest = seg.flush()
    assert rest is not None and rest.size == WINDOW * 52
    assert seg.gaps[-1] == voice_vad.PAUSE_S


def test_no_cut_in_the_middle_of_a_word():
    seg = _talking([0.9] * 125)
    assert seg.cut_at(2.2) is None and seg.seconds == pytest.approx(125 * WINDOW / 16000)
    assert _talking([0.9] * 70 + [0.1] + [0.9] * 54).cut_at(3.5) is None  # chỗ hụt ở xa dấu
    assert UtteranceSegmenter(vad=_Levels([])).cut_at(2.0) is None  # không có câu nào đang nói


class _Marked(_Hearing):
    def __init__(self, ends):
        super().__init__(["It is done. And then we"])
        self.ends = ends

    def transcribe(self, audio, language=None):
        return replace(super().transcribe(audio, language), sentence_ends=self.ends)


@pytest.mark.parametrize(("ends", "cut"), [((2.2,), 1), ((0.8,), 0), ((3.9,), 0), ((), 0)])
def test_sentence_mark_in_the_live_hearing_ends_the_sentence(live, ends, cut):
    voice, _ = live
    seg = _talking([0.9] * 70 + [0.1] * 3 + [0.9] * 52)
    voice._offer_live(seg)
    voice._hear_live(_Marked(ends), None)
    voice._cut_sentence(seg)
    assert voice.stats["sentence_cuts"] == len(voice._audio) == cut
    voice._cut_sentence(seg)  # chỉ cắt một lần cho một dấu
    assert len(voice._audio) == cut


def test_mark_from_an_earlier_sentence_is_ignored(live):
    voice, _ = live
    seg = _talking([0.9] * 70 + [0.1] * 3 + [0.9] * 52)
    voice._offer_live(seg)
    voice._hear_live(_Marked((2.2,)), None)
    voice._push_audio(np.ones(16000, np.float32))  # câu đó đã xong theo đường thường
    voice._cut_sentence(seg)
    assert voice.stats["sentence_cuts"] == 0 and len(voice._audio) == 1


def test_sentence_ends_skip_numbers_and_the_last_mark():
    pieces = ["\u2581Pi", "\u2581is", "\u25813", ".", "1", "4", ".", "\u2581Yes", "。", "好", "."]
    at = np.arange(len(pieces)) * 0.5
    assert _sentence_ends(pieces, at) == (3.0, 4.0)
