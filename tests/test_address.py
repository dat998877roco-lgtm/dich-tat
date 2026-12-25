"""Nhận ra ai đang nói và xưng hô đúng vai khi nghe hội thoại."""

import hashlib
import json
import threading

import numpy as np
import pytest

from dichtat.context.address import AddressBook, enforce, parse_address
from dichtat.context.prompt import build_user_message
from dichtat.core.models import Address, ContentKind, Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.audio import speaker
from dichtat.engines.audio.speaker import SpeakerId, SpeakerTracker, split_voices
from dichtat.storage.db import Database
from tests.test_voice import FakeEngine, FakeSource, make_voice, wait_for

MOM = Address("mẹ", "con")
KID = Address("con", "mẹ")


def said(one, two, sure=True):
    keys = ("xung", "goi")
    return {
        "quan_he": "",
        "nguoi_1": dict(zip(keys, one, strict=True)),
        "nguoi_2": dict(zip(keys, two, strict=True)),
        "ro": sure,
    }


@pytest.mark.parametrize(
    ("one", "two", "expect"),
    [
        (("mẹ", "con"), ("con", "mẹ"), (MOM, KID)),
        # Model hay lẫn một trong bốn từ: từ để gọi đáng tin hơn từ tự xưng
        (("con", "con"), ("con", "bố"), (Address("bố", "con"), Address("con", "bố"))),
        (("tôi", "cậu"), ("đệ", "sư phụ"), (Address("ta", "con"), Address("con", "sư phụ"))),
        (("cháu", "bà"), ("tôi", "cháu"), (Address("cháu", "bà"), Address("bà", "cháu"))),
        # Đã khớp thì giữ
        (("tôi", "cậu"), ("em", "sếp"), (Address("tôi", "cậu"), Address("em", "sếp"))),
        (("tôi", "anh"), ("tôi", "cô"), (Address("tôi", "anh"), Address("tôi", "cô"))),
    ],
)
def test_parse_address_makes_both_directions_agree(one, two, expect):
    assert parse_address(said(one, two)) == expect


def test_sir_is_not_always_a_teacher():
    answer = said(("tôi", "thầy"), ("tôi", "cậu"))
    officer = (Address("tôi", "chỉ huy"), Address("tôi", "cậu"))
    assert parse_address(answer | {"quan_he": "Chỉ huy và cấp dưới"}) == officer
    boss = (Address("tôi", "sếp"), Address("tôi", "cậu"))
    assert parse_address(answer | {"quan_he": "Cấp trên"}) == boss
    teacher = (Address("em", "thầy"), Address("thầy", "em"))
    assert parse_address(answer | {"quan_he": "Học sinh và giáo viên"}) == teacher


def test_parse_address_rejects_guesses_and_broken_answers():
    assert parse_address(said(("mẹ", "con"), ("con", "mẹ"), sure=False)) is None
    assert parse_address(said(("nhân viên", "con"), ("con", "mẹ"))) is None
    assert parse_address({"ro": True, "nguoi_1": "mẹ"}) is None
    assert parse_address(["mẹ"]) is None


def test_book_asks_after_a_few_lines_and_only_with_two_voices():
    book = AddressBook()
    for i, who in enumerate((1, 2, 1)):
        book.heard(who, f"câu {i}", float(i))
    assert book.question(3.0) is None
    book.heard(2, "câu 3", 3.0)
    pair, lines = book.question(3.0)
    assert pair == (1, 2) and lines[0] == (1, "câu 0") and lines[-1] == (2, "câu 3")
    assert book.answer(pair, (MOM, KID))
    assert book.of(1, 4.0) == MOM
    assert book.of(2, 4.0) == KID
    assert book.question(4.0) is None  # vừa hỏi xong
    assert book.of(None, 4.0) is None
    # Người thứ ba xen vào: không biết ai nói với ai
    book.heard(3, "câu 4", 4.0)
    assert book.of(1, 4.0) is None and book.question(4.0) is None
    # Cảnh cũ đã qua lâu
    assert book.of(1, 500.0) is None


def test_book_changes_its_mind_only_after_two_equal_answers():
    book = AddressBook()
    for i in range(4):
        book.heard(1 + i % 2, "x", 0.0)
    other = (Address("chị", "em"), Address("em", "chị"))
    assert book.answer((1, 2), (MOM, KID))
    assert not book.answer((1, 2), other)
    assert book.of(1, 0.0) == MOM
    assert book.answer((1, 2), other)
    assert book.of(1, 0.0) == other[0]
    for i in range(8):
        book.heard(1 + i % 2, "x", 0.0)
    assert book.question(0.0) is None  # đã hỏi đủ số lần


def test_book_keeps_a_known_relation_when_later_lines_lack_clues():
    book = AddressBook()
    for i in range(4):
        book.heard(1 + i % 2, f"đầu {i}", 0.0)
    book.answer((1, 2), (MOM, KID))
    plain = (Address("tôi", "cậu"), Address("tôi", "cậu"))
    assert not book.answer((1, 2), plain) and not book.answer((1, 2), plain)
    assert book.of(1, 0.0) == MOM
    # Hỏi lại thì vẫn gửi cả câu đầu cảnh, nơi hay có tiếng gọi
    book = AddressBook()
    for i in range(10):
        book.heard(1 + i % 2, f"câu {i}", 0.0)
    assert book.question(0.0)[1][0] == (1, "câu 0")


def test_book_asks_again_sooner_when_the_model_was_not_sure():
    book = AddressBook()
    for i in range(4):
        book.heard(1 + i % 2, "x", 0.0)
    book.answer((1, 2), None)
    assert book.of(1, 0.0) is None
    for i in range(3):
        assert book.question(0.0) is None
        book.heard(1 + i % 2, "x", 0.0)
    assert book.question(0.0) is not None


def test_same_words_by_two_people_get_two_translations():
    class Echo:
        model_id = "echo"
        calls = 0

        def translate(self, segments, ctx):
            Echo.calls += 1
            return {s.region_id: f"{s.speaker and s.speaker.me}: {s.text}" for s in segments}

    service = TranslationService(Echo(), Database(":memory:"))
    segs = [
        Segment(1, 1, "I know.", ContentKind.DIALOGUE, speaker=MOM),
        Segment(2, 1, "I know.", ContentKind.DIALOGUE, speaker=KID),
        Segment(3, 1, "I know.", ContentKind.DIALOGUE),
    ]
    ctx = TranslationContext()
    texts = {t.region_id: t.text for t in service.translate(segs, ctx)}
    assert len(set(texts.values())) == 3
    again, missing = service.lookup(segs, ctx)
    assert not missing and {t.region_id: t.text for t in again} == texts and Echo.calls == 1


def test_neutral_words_become_the_known_ones():
    assert enforce("Tôi lo cho cậu đấy.", MOM) == "Mẹ lo cho con đấy."
    assert enforce("Chúng tôi gặp cậu ấy rồi, tôi kể cho.", KID) == (
        "Chúng tôi gặp cậu ấy rồi, con kể cho."
    )
    boss = Address("tôi", "cậu")
    assert enforce("Tôi đợi cậu.", boss) == "Tôi đợi cậu."
    assert enforce("Tối nay bạn trai tôi đến.", KID) == "Tối nay bạn trai con đến."


def test_prompt_mentions_speaker_only_when_known():
    ctx = TranslationContext()
    plain = build_user_message([Segment(1, 1, "Hi", ContentKind.DIALOGUE)], ctx)
    assert "speaker" not in plain
    told = build_user_message([Segment(1, 1, "Hi", ContentKind.DIALOGUE, speaker=KID)], ctx)
    body = json.loads(told[told.index("\n\n{") + 2 :])
    assert body["segments"][0]["speaker"] == KID.note()


def _voice(*xy):
    v = np.array(xy, np.float32)
    return v / np.linalg.norm(v)


def test_tracker_numbers_voices_in_order_and_forgets_the_oldest():
    tracker = SpeakerTracker(max_speakers=2)
    a, b, c = _voice(1, 0, 0), _voice(0, 1, 0), _voice(0, 0, 1)
    assert [tracker.assign(v, 2.0) for v in (a, b, _voice(1, 0.4, 0), None, b)] == [
        1,
        2,
        1,
        None,
        2,
    ]
    assert tracker.assign(c, 2.0) == 3  # quá số người: quên người 1, lâu không nói nhất
    assert tracker.assign(b, 2.0) == 2
    assert tracker.assign(a, 2.0) == 4


def _tone(level, seconds):
    """Tiếng giả: đều đều một mức, mức nào là giọng người nấy."""
    return np.full(int(seconds * 16000), level, np.float32)


def _by_level(audio):
    heard = audio[audio > 0]  # đoạn có hai giọng: giọng nói nhiều hơn
    return np.array([1.0, 0.0]) if heard.size and np.median(heard) > 0.35 else np.array([0.0, 1.0])


def test_two_people_in_one_utterance_are_split_at_the_pause():
    pause = np.zeros(6400, np.float32)
    both = np.concatenate([_tone(0.5, 1.5), pause, _tone(0.2, 1.5), pause, _tone(0.5, 1.5)])
    parts = split_voices(both, _by_level)
    assert len(parts) == 3 and sum(p.size for p in parts) == both.size
    assert np.array_equal(np.concatenate(parts), both)
    # Một người ngắt hơi, câu quá ngắn, toàn im lặng: để nguyên
    alone = np.concatenate([_tone(0.5, 1.5), pause, _tone(0.4, 1.5)])
    for audio in (alone, _tone(0.5, 1.0), np.zeros(48000, np.float32), np.zeros(0, np.float32)):
        assert len(split_voices(audio, _by_level)) == 1
    # Lời đáp ngắn hơn 0,9 giây: không đủ nghe ra giọng, không cắt
    short = np.concatenate([_tone(0.5, 1.5), pause, _tone(0.2, 0.4)])
    assert len(split_voices(short, _by_level)) == 1


def test_split_failure_keeps_the_whole_utterance():
    who = SpeakerId()
    audio = _tone(0.5, 3)
    assert who.split(audio)[0] is audio
    who._embed = lambda a: 1 / 0
    quiet = np.concatenate([audio, np.zeros(6400, np.float32), audio])
    assert who.split(quiet)[0] is quiet


def test_speaker_id_works_only_after_the_model_is_there(tmp_path):
    gate = threading.Event()

    def ensure():
        gate.wait(5)
        return tmp_path

    who = SpeakerId(ensure=ensure, factory=lambda path: lambda audio: _voice(1, 0))
    who.start()
    audio = np.ones(16000, np.float32)
    assert who(audio) is None
    gate.set()
    who._thread.join(5)
    assert who(audio) == 1

    broken = SpeakerId(ensure=lambda: tmp_path, factory=lambda path: 1 / 0)
    broken.start()
    broken._thread.join(5)
    assert broken(audio) is None
    offline = SpeakerId(ensure=lambda: None)
    offline.start()
    offline._thread.join(5)
    assert offline(audio) is None


def test_model_download_checks_hash(tmp_path, monkeypatch):
    target = tmp_path / "m" / "a.onnx"

    def fetch(url, dest):
        dest.write_bytes(b"model")

    assert speaker.ensure_model(target, fetch=fetch) is None
    assert not target.exists() and list(target.parent.iterdir()) == []
    monkeypatch.setattr(speaker, "MODEL_SHA256", hashlib.sha256(b"model").hexdigest())
    assert speaker.ensure_model(target, fetch=fetch) == target


class TwoPeople:
    """Bộ dịch trên máy giả: nhớ các đoạn được gửi, trả lời câu hỏi xưng hô."""

    model_id = "giả"

    def __init__(self):
        self.sent = []
        self.asked = []

    def translate(self, segments, ctx):
        self.sent += [(s.text, s.speaker) for s in segments]
        return {s.region_id: f"vi {s.text}" for s in segments}

    def find_address(self, lines):
        self.asked.append(list(lines))
        return MOM, KID


def _run_voice(qapp, translator, *, on=True, n=6):
    class Turns:
        """Câu chẵn người 1, câu lẻ người 2 (biên độ của mẩu âm thanh)."""

        started = 0
        ready = threading.Event()

        def start(self):
            self.started += 1
            self.ready.set()

        def split(self, audio):
            return [audio]

        def __call__(self, audio):
            return int(audio[0] * 10)

    who = Turns()
    chunks = [np.full(16000, 0.1 + 0.1 * (i % 2), np.float32) for i in range(n)]
    engine = FakeEngine([f"line number {i}" for i in range(n)])
    if on:  # nghe câu đầu sau khi luồng dịch đã bật phần nhận người nói, như khi nạp model thật
        engine.load = lambda: who.ready.wait(5)
    voice, _ = make_voice(FakeSource(chunks), engine, translator)
    voice._speaker_id = who
    voice.speakers_on = on
    done = []
    voice.line_translated.connect(lambda i, t: done.append(t))
    voice.start("giả", TranslationContext(), "en")
    try:
        assert wait_for(qapp, lambda: len(done) == n and (not on or voice.stats["address_asked"]))
        voice._add_line("last line", "en", 2)
        assert wait_for(qapp, lambda: len(done) == n + 1)
    finally:
        voice.stop()
    return who


def test_voice_mode_asks_once_then_tells_who_speaks(qapp):
    tr = TwoPeople()
    who = _run_voice(qapp, tr)
    assert who.started == 1 and len(tr.asked) == 1
    assert {w for w, _ in tr.asked[0]} == {1, 2}
    assert dict(tr.sent)["last line"] == KID


def test_voice_mode_without_the_option_or_with_a_cloud_translator_is_unchanged(qapp):
    tr = TwoPeople()
    who = _run_voice(qapp, tr, on=False)
    assert who.started == 0 and tr.asked == [] and {s for _, s in tr.sent} == {None}

    from dichtat.engines.translate.mock import MockTranslator

    who = _run_voice(qapp, MockTranslator(), on=False)
    assert who.started == 0
