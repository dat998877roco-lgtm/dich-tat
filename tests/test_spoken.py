"""Để "Tự nhận": câu dài đổi tiếng theo lời nói, câu ngắn nghe theo tiếng đang nghe."""

import numpy as np

from dichtat.engines.stt.base import Transcript
from dichtat.engines.stt.spoken import SpokenLanguage


class Ear:
    """Bộ nhận giọng giả: khi tự nhận thì trả các (tiếng, độ chắc) cho sẵn theo thứ tự."""

    auto_min_s = 1.5

    def __init__(self, *guesses):
        self.guesses = list(guesses)
        self.asked = []

    def transcribe(self, audio, language):
        self.asked.append(language)
        lang, prob = (language, 1.0) if language else self.guesses.pop(0)
        return Transcript("lời", lang, 0.0, -0.1, audio.size / 16000, prob)


class BatchEar(Ear):
    """Như Whisper: gộp nhiều câu một lượt, nhận tiếng một lần cho cả lượt."""

    auto_min_s = 4.0

    def transcribe_many(self, audios, language):
        tr = self.transcribe(np.concatenate(audios), language)
        return [
            Transcript("lời", tr.language, 0.0, -0.1, a.size / 16000, tr.language_prob)
            for a in audios
        ]


def _say(spoken, ear, *seconds):
    out = []
    for tr, heard_s in spoken.hear(ear, [np.ones(int(s * 16000), np.float32) for s in seconds]):
        spoken.note(ear, tr, heard_s)
        out.append(tr.language)
    return out


def test_long_line_switches_language_at_once():
    spoken, ear = SpokenLanguage(), Ear(("ja", 0.98), ("ko", 0.95))
    assert _say(spoken, ear, 3.0) == ["ja"]
    assert _say(spoken, ear, 0.8) == ["ja"]  # câu ngắn: chỉ rõ tiếng đang nghe
    assert _say(spoken, ear, 2.0) == ["ko"]  # đổi video sang tiếng Hàn
    assert _say(spoken, ear, 0.8) == ["ko"]
    assert ear.asked == [None, "ja", None, "ko"]


def test_unsure_guess_is_heard_again_in_the_known_language():
    spoken, ear = SpokenLanguage(), Ear(("en", 0.9), ("de", 0.4), ("en", 0.5))
    assert _say(spoken, ear, 3.0) == ["en"]
    assert _say(spoken, ear, 3.0) == ["en"]
    assert ear.asked == [None, None, "en"]
    assert _say(spoken, ear, 3.0) == ["en"]  # đúng tiếng đang nghe thì không nghe lại
    assert ear.asked[3:] == [None]


def test_only_short_lines_vote():
    ear = Ear(("cy", 0.51), ("en", 0.9), ("de", 0.21), ("en", 0.95), ("en", 0.9), ("en", 0.9))
    spoken = SpokenLanguage()
    for _ in range(4):
        _say(spoken, ear, 1.2)
    _say(spoken, ear, 0.5)  # quá ngắn: không tính phiếu
    assert spoken.current is None
    _say(spoken, ear, 1.2)
    assert spoken.current == "en"
    shaky, ear = SpokenLanguage(), Ear(*[("pt", 0.3)] * 3)
    for _ in range(3):
        _say(shaky, ear, 1.2)
    assert shaky.current is None  # đoán không chắc thì không theo


def test_language_chosen_by_the_user_is_never_guessed():
    spoken, ear = SpokenLanguage("ja"), Ear()
    assert _say(spoken, ear, 5.0, 0.5) == ["ja", "ja"]
    assert ear.asked == ["ja", "ja"] and spoken.current is None


def test_batching_engine_judges_the_whole_batch():
    spoken, ear = SpokenLanguage(), BatchEar(("ko", 0.9), ("ja", 0.9))
    assert _say(spoken, ear, 5.0) == ["ko"]
    assert _say(spoken, ear, 1.0, 2.0) == ["ko", "ko"]  # 3 giây: chưa đủ dài để tin
    assert _say(spoken, ear, 2.0, 2.5) == ["ja", "ja"]
    assert ear.asked == [None, "ko", None] and spoken.current == "ja"


def test_silence_keeps_the_language():
    class Mute(Ear):
        def transcribe(self, audio, language):
            self.asked.append(language)
            return Transcript("", language, 1.0, 0.0, audio.size / 16000, 0.0)

    spoken = SpokenLanguage()
    _say(spoken, Ear(("zh", 0.99)), 2.0)
    mute = Mute()
    _say(spoken, mute, 2.0)
    assert mute.asked == [None] and spoken.current == "zh"
