"""Câu dài bị bộ cắt câu chia thành mẩu: nối lại rồi dịch cả câu (nghe giọng)."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from dichtat.app.voice_mode import VoiceTranslator
from dichtat.context.unfinished import fits, join_pieces, unfinished
from dichtat.core.models import TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.audio.vad import WINDOW, UtteranceSegmenter
from dichtat.render.subtitle import SubtitleBoard
from dichtat.storage.db import Database


@pytest.mark.parametrize(
    ("text", "after", "language", "expect"),
    [
        # SenseVoice đặt dấu chấm cuối mọi mẩu
        ("ほとんどの標識が。", "カタルーニャ語のみで表示されています。", "ja", True),
        ("15位に終わりました。", "ニュージーランドの選手は", "ja", False),
        ("주둔군이 요구했고.", "피에인은", "ko", True),
        ("눈이 쌀쌀해지기도 한다.", "영하 이하로", "ko", False),
        ("西米诺夫曾表示。", "公司成立之初", "zh", True),
        ("因此当地有很多海滩。", "其中最有人气的", "zh", False),
        ("What it consists of.", "Kundalini", "en", True),
        ("Food that came from America.", "Or from Asia.", "en", True),
        ("I said no.", "You never let me go.", "en", False),
        # Laptop 25/12, --voice-dialogue-test: hai câu riêng bị nối nhầm
        ("Sure.", "Which numbers exactly?", "en", False),
        ("Sure it was.", "See you later.", "en", False),
        ("Yes I can.", "Let's go.", "en", False),
        ("I told her that the meeting was.", "Moved to Friday.", "en", True),
        ("The house which.", "We bought last year.", "en", True),
        ("I bought the one.", "Which you liked.", "en", True),
        ("Well,", "I think so.", "fr", True),  # dấu phẩy: tiếng nào cũng còn dở
        ("Je viens de.", "Paris", "fr", False),  # tiếng chưa có luật
        ("。", "はい", "ja", False),
        ("", "はい", "ja", False),
    ],
)
def test_unfinished(text, after, language, expect):
    assert unfinished(text, after, language) is expect


def test_join_and_length_limit():
    assert join_pieces("標識が。", "表示されています。", "ja") == "標識が表示されています。"
    assert join_pieces("from America.", "Or from Asia.", "en") == "from America Or from Asia."
    assert fits("a" * 300, 3) and not fits("a" * 301, 2) and not fits("a", 4)
    assert fits("あ" * 150, 2) and not fits("あ" * 151, 2)


class Loud:
    """Khung có tiếng khi biên độ lớn."""

    def __call__(self, frame):
        return 1.0 if float(np.max(np.abs(frame))) > 0.1 else 0.0

    def reset(self):
        pass


def _frames(level, n):
    return np.full(n * WINDOW, level, np.float32)


def test_segmenter_tells_the_silence_before_each_utterance():
    seg = UtteranceSegmenter(vad=Loud(), silence_ms=320, max_s=3.2, min_speech_ms=96)
    assert len(seg.feed(np.concatenate([_frames(0.5, 20), _frames(0, 10)]))) == 1
    assert seg.gaps == [None]
    # Lặng thêm 5 khung: tổng 15 khung, tiếng động ngắn bị bỏ ở giữa vẫn tính là lặng
    out = seg.feed(np.concatenate([_frames(0, 5), _frames(0.5, 20), _frames(0, 10)]))
    assert len(out) == 1 and seg.gaps == [pytest.approx(15 * WINDOW / 16000)]
    out = seg.feed(np.concatenate([_frames(0.5, 1), _frames(0, 10), _frames(0.5, 20)]))
    assert out == [] and seg.gaps == []
    assert len(seg.feed(_frames(0, 10))) == 1
    assert seg.gaps == [pytest.approx(21 * WINDOW / 16000)]
    # Nói liền quá dài: cắt ép, phần sau nối ngay
    assert len(seg.feed(_frames(0.5, 230))) == 2
    assert seg.gaps[1] == 0.0


def test_board_swaps_the_pieces_for_the_whole_sentence_only_when_translated():
    board = SubtitleBoard(max_lines=2)
    board.heard(1, "Part one", 0.0)
    board.translated(1, "Phần một", 0.1)
    board.heard(2, "part two", 1.0)
    board.joined(2, 1, "Part one part two")
    assert [ln.line_id for ln in board.lines()] == [1, 2]  # chưa dịch: mẩu đầu còn đó
    board.heard(3, "part three", 2.0)
    board.joined(3, 2, "Part one part two part three")
    board.translated(3, "Cả câu", 2.5)
    assert [(ln.original, ln.translation) for ln in board.lines()] == [
        ("Part one part two part three", "Cả câu")
    ]
    board.joined(9, 3, "x")  # câu đã trôi mất: bỏ qua


class Echo:
    model_id = "giả"

    def __init__(self):
        self.sent = []
        self.context = []

    def translate(self, segments, ctx):
        self.sent.append([s.text for s in segments])
        self.context.append(list(ctx.recent_lines))
        return {s.region_id: f"bản dịch {s.region_id}" for s in segments}


@pytest.fixture
def voice(qapp):
    v = VoiceTranslator(None, None, None, None, min_call_s=0)
    v.ctx = TranslationContext(source_lang="ja")
    v.seen = []
    v.line_joined.connect(lambda *a: v.seen.append(a))
    v.engine = Echo()
    service = TranslationService(v.engine, Database(":memory:"))
    v.step = lambda: v.translate_step(service, threading.Event())
    return v


def test_piece_is_translated_again_with_the_sentence_it_belongs_to(voice):
    voice._add_line("ほとんどの標識が。", "ja")
    voice.step()
    voice._add_line("日本語で表示されています。", "ja", None, 0.5)
    voice.step()
    whole = "ほとんどの標識が日本語で表示されています。"
    assert voice.engine.sent == [["ほとんどの標識が。"], [whole]]
    assert voice.engine.context[1] == []  # mẩu cũ không gửi kèm làm câu trước nữa
    assert voice.seen == [(2, 1, whole)] and voice.stats["joined"] == 1


def test_waiting_piece_is_not_translated_alone(voice):
    voice._add_line("ほとんどの標識が。", "ja")
    voice._add_line("日本語で表示されています。", "ja", None, 0.0)
    voice.step()
    assert voice.engine.sent == [["ほとんどの標識が日本語で表示されています。"]]


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (("標識が。", "ja"), ("表示されています。", "ja", None, None)),  # không biết lặng bao lâu
        (("標識が。", "ja"), ("表示されています。", "ja", None, 1.5)),  # lặng lâu
        (("標識が。", "ja", 1), ("表示されています。", "ja", 2, 0.0)),  # hai người
        (("標識が。", "ja", 1), ("表示されています。", "ja", None, 0.5)),  # không rõ ai nói
        (("終わりました。", "ja"), ("次の方どうぞ。", "ja", None, 0.5)),  # câu trước đã hết
        (("標識が。", "ja"), ("It says so.", "en", None, 0.0)),  # đổi tiếng
        (("標識が" * 60, "ja"), ("表示されています。", "ja", None, 0.0)),  # quá dài
    ],
)
def test_separate_sentences_stay_separate(voice, first, second):
    voice._add_line(*first)
    voice._add_line(*second)
    assert voice.seen == [] and voice.stats["joined"] == 0


def test_cut_in_the_middle_of_speech_always_joins_the_same_speaker(voice):
    voice._add_line("終わりました。", "ja", 1)
    voice._add_line("と言いました。", "ja", None, 0.0)
    voice._add_line("本当です。", "ja", 1, 0.0)
    voice._add_line("四つ目。", "ja", 1, 0.0)  # đủ ba mẩu rồi: câu mới
    assert [s[:2] for s in voice.seen] == [(2, 1), (3, 2)]
    assert voice._pending[0].speaker == 1 and voice._pending[0].fresh == voice.seen[1][2]


def test_dropped_audio_breaks_the_chain(voice):
    voice._max_pending_audio = 1
    voice._push_audio(np.zeros(16000, np.float32), None)
    voice._push_audio(np.zeros(16000, np.float32), 0.0)
    assert [gap for _, _, gap, _ in voice._audio] == [None]


def test_whole_sentence_the_model_skips_is_translated_piece_by_piece(voice):
    whole = "ほとんどの標識が日本語で表示されています。"
    answer = voice.engine.translate
    voice.engine.translate = lambda segments, ctx: {
        s.region_id: t
        for s, t in zip(segments, answer(segments, ctx).values(), strict=True)
        if s.text != whole
    }
    shown = []
    voice.line_translated.connect(lambda *a: shown.append(a))
    voice._add_line("ほとんどの標識が。", "ja")
    voice._add_line("日本語で表示されています。", "ja", None, 0.0)
    voice.step()
    assert voice.engine.sent == [[whole], ["ほとんどの標識が。", "日本語で表示されています。"]]
    assert shown == [(2, "Bản dịch 0 Bản dịch 1")] and not voice._pending
