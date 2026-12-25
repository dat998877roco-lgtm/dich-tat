"""Đang nghe tiếng gì khi người dùng để "Tự nhận".

Bộ nhận giọng tự nhận tiếng rất chắc ở câu dài, hay nhầm ở câu ngắn (đo 25/12 bằng FLEURS, giọng
thật bốn thứ tiếng: SenseVoice đúng 397/397 đoạn từ 1,5 giây, nhưng tiếng Hàn dưới 0,8 giây nhầm một
nửa). Nên câu dài luôn để tự nhận, đổi video sang tiếng khác thì theo ngay; câu ngắn nghe theo tiếng
của câu dài gần nhất. Trước đây app khóa một tiếng tới lúc tắt nghe.

Ý "câu ngắn dựa vào tiếng vừa nghe, câu dài tin bộ nhận giọng" lấy từ varkrus/BabelBuddy (MIT).
"""

from __future__ import annotations

from collections import deque

import numpy as np

from dichtat.engines.stt.base import SttEngine, Transcript, transcribe_batch

SAMPLE_RATE = 16000
SURE_S = 4.0  # câu từ chừng này giây thì tin bộ nhận giọng; bộ nào chắc hơn tự khai auto_min_s
SURE_PROB = 0.7  # ... và nó phải chắc chừng này mới đổi sang tiếng khác
VOTES = 5  # chưa có câu dài nào: xét chừng ấy câu ngắn gần nhất
VOTE_HITS = 3  # ... cùng một tiếng từ chừng ấy câu thì nghe theo tiếng đó
VOTE_MIN_S = 1.0  # câu ngắn hơn nữa thì không tính phiếu


class SpokenLanguage:
    """Nhớ tiếng đang nghe. fixed: tiếng người dùng chọn sẵn, khi đó không đoán gì."""

    def __init__(self, fixed: str | None = None) -> None:
        self.fixed = fixed
        self.current: str | None = None
        self._votes: deque[tuple[str, float]] = deque(maxlen=VOTES)

    def hear(self, engine: SttEngine, audios: list[np.ndarray]) -> list[tuple[Transcript, float]]:
        """Nhận giọng một lượt. Trả về mỗi câu một cặp (lời, số giây bộ nhận giọng đã nghe để
        nhận ra tiếng): bộ gộp câu (Whisper) nhận tiếng một lần cho cả lượt."""
        together = hasattr(engine, "transcribe_many")
        out = []
        for group in [audios] if together else [[a] for a in audios]:
            seconds = sum(a.size for a in group) / SAMPLE_RATE
            out += [(tr, seconds) for tr in self._hear(engine, group, seconds)]
        return out

    def _hear(
        self, engine: SttEngine, audios: list[np.ndarray], seconds: float
    ) -> list[Transcript]:
        known = self.fixed or self.current
        if self.fixed or not known or not _sure(engine, seconds):
            return transcribe_batch(engine, audios, known)
        results = transcribe_batch(engine, audios, None)
        if all(tr.language == known or _clear(tr) for tr in results if tr.text):
            return results
        return transcribe_batch(engine, audios, known)  # đoán ra tiếng khác mà không chắc

    def note(self, engine: SttEngine, tr: Transcript, seconds: float) -> bool:
        """Ghi nhận một câu nghe được (đã qua lọc câu bịa). True khi vừa đổi tiếng đang nghe.
        seconds: như hear() trả về."""
        if self.fixed or not tr.language or tr.language == self.current:
            return False
        if _sure(engine, seconds) and _clear(tr):
            self.current = tr.language
            return True
        if self.current is None and tr.duration_s >= VOTE_MIN_S:
            self._votes.append((tr.language, tr.language_prob))
            probs = [p for lang, p in self._votes if lang == tr.language]
            if len(probs) >= VOTE_HITS and (not any(probs) or sum(probs) / len(probs) >= 0.5):
                self.current = tr.language
                return True
        return False


def _sure(engine: SttEngine, seconds: float) -> bool:
    return seconds >= float(getattr(engine, "auto_min_s", SURE_S))


def _clear(tr: Transcript) -> bool:
    return tr.language is not None and tr.language_prob >= SURE_PROB
