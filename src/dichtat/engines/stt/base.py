"""Giao diện chung cho bộ chuyển giọng nói thành chữ, và bộ lọc câu "ảo" của Whisper.

Whisper hay tự bịa câu khi gặp nhạc nền, tiếng động hoặc im lặng ("Thanks for watching!",
"Subtitles by..."), nên mọi kết quả đều đi qua `is_hallucination` trước khi đem dịch.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from dichtat.context.repetition import collapse_repeats
from dichtat.engines.stt.short_reply import is_sure_reply


class SttError(Exception):
    """Lỗi bộ nhận giọng (chưa cài, tải model hỏng, Ollama tắt...)."""


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str | None = None  # mã ngôn ngữ nhận ra được, vd "en", "ja"
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0
    duration_s: float = 0.0
    language_prob: float = 0.0  # độ chắc của ngôn ngữ tự nhận (1.0 khi đã chỉ định)
    # Giây thứ mấy có dấu hết câu mà sau đó còn chữ. Trống: bộ nhận giọng không cho biết.
    sentence_ends: tuple[float, ...] = ()


class SttEngine(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        """audio: 16 kHz mono float32. language: None = tự nhận."""
        ...


def transcribe_batch(
    engine: SttEngine, audios: list[np.ndarray], language: str | None
) -> list[Transcript]:
    """Nhận nhiều câu một lượt nếu bộ nhận giọng hỗ trợ (`transcribe_many`), không thì
    từng câu một. Trả về đúng một Transcript cho mỗi câu, theo thứ tự."""
    many = getattr(engine, "transcribe_many", None)
    if many is not None and len(audios) > 1:
        out = list(many(audios, language))
        if len(out) == len(audios):
            return out
    return [engine.transcribe(a, language) for a in audios]


# Câu Whisper hay bịa ra, lấy từ dữ liệu phụ đề YouTube nó học. So sánh sau khi chuẩn hóa.
_KNOWN_FAKE = {
    "thanks for watching",
    "thank you for watching",
    "please subscribe",
    "like and subscribe",
    "subscribe to my channel",
    "see you next time",
    "see you in the next video",
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録お願いします",
    "请不吝点赞 订阅 转发 打赏支持明镜与点点栏目",
    "谢谢观看",
    "字幕由amaraorg社区提供",
    "시청해주셔서 감사합니다",
    "구독과 좋아요 부탁드립니다",
    # Lọc nhạc nền (GTCRN) trước VAD: 10 phút chỉ có nhạc sinh 17 câu "The." (thread nghiên cứu
    # 24/12; không lọc thì 0 câu). Không ai nói riêng một chữ "the".
    "the",
}
# Câu ngắn có thật trong hội thoại nhưng Whisper cũng hay bịa lúc im lặng: chỉ bỏ khi
# máy không chắc (xác suất "không có tiếng nói" cao hoặc độ tin thấp).
_SUSPECT_SHORT = {"you", "thank you", "thank you very much", "thanks", "bye", "okay", "so"}
_FAKE_PREFIXES = (
    "subtitles by",
    "subtitles made by",
    "transcribed by",
    "captions by",
    "translated by",
    "amaraorg",
    "字幕",
    "詞曲",
    "作词",
)


def normalize(text: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = "".join(ch for ch in t if ch.isalnum() or ch.isspace())
    return re.sub(r"\s+", " ", t).strip()


def _repetitive(text: str) -> bool:
    """Một từ/cụm lặp lại nhiều lần ("la la la la la", "ははははは")."""
    words = text.split()
    if len(words) >= 4 and len(set(words)) <= max(1, len(words) // 4):
        return True
    compact = text.replace(" ", "")
    if len(compact) >= 8:
        for size in range(1, 5):
            unit = compact[:size]
            if unit * (len(compact) // size) == compact[: size * (len(compact) // size)]:
                return True
    return False


@dataclass(frozen=True)
class FilterLimits:
    """Ngưỡng lọc câu bịa. Mỗi bộ nhận giọng có thang điểm logprob riêng."""

    max_no_speech: float = 0.6  # "không có tiếng nói" cao hơn mức này ...
    min_avg_logprob: float = -1.0  # ... mà điểm chắc chắn thấp hơn mức này: bỏ
    drop_below: float = -1.5  # điểm chắc chắn thấp hơn mức này thì bỏ luôn
    suspect_no_speech: float = 0.3  # câu ngắn hay bị bịa ("Thank you") cần chắc hơn
    suspect_logprob: float = -0.7
    min_letters: int = 1  # ít chữ cái hơn thì bỏ, trừ câu đáp chắc chắn khi sure_replies bật
    sure_replies: bool = False  # nhận câu một chữ, câu rất ngắn khi máy chắc (short_reply.py)


WHISPER_LIMITS = FilterLimits()


def is_hallucination(
    t: Transcript,
    max_no_speech: float = 0.6,
    min_avg_logprob: float = -1.0,
    limits: FilterLimits | None = None,
    short: bool = False,
) -> bool:
    """True nếu câu nên bỏ: rỗng, máy chắc là không có tiếng nói, câu bịa quen thuộc, lặp.
    short: tiếng ngắn hơn mức một câu thường (bộ cắt câu), chỉ nhận khi là câu đáp chắc chắn."""
    if limits is None:
        limits = FilterLimits(
            max_no_speech=max_no_speech,
            min_avg_logprob=min_avg_logprob,
            drop_below=min_avg_logprob - 0.5,
        )
    norm = normalize(t.text)
    few = sum(ch.isalpha() for ch in norm) < max(1, limits.min_letters)
    if few or short:
        if not limits.sure_replies or not is_sure_reply(t.text, t.avg_logprob, short):
            return True
    if t.no_speech_prob > limits.max_no_speech and t.avg_logprob < limits.min_avg_logprob:
        return True
    if t.avg_logprob < limits.drop_below:  # quá không chắc chắn
        return True
    if norm in _KNOWN_FAKE or norm.replace(" ", "") in _KNOWN_FAKE:
        return True
    if norm in _SUSPECT_SHORT and (
        t.no_speech_prob > limits.suspect_no_speech or t.avg_logprob < limits.suspect_logprob
    ):
        return True
    if any(norm.startswith(p) for p in _FAKE_PREFIXES):
        return True
    return _repetitive(norm)


# Whisper lặp một cụm từ chừng này lần liền trở lên là vòng lặp của model, không phải lời nói.
STT_REPEAT_RUN = 4
# Cắt lặp xong mà chỉ còn ít chữ cái hơn chừng này ("la", "haha") thì là nhạc/tiếng động: bỏ.
MIN_LETTERS_AFTER_TRIM = 6


# Chữ Hán, kana và dấu câu Nhật, Trung (không có chữ số, chữ Latin toàn cỡ).
_CJ = r"[\u3000-\u30ff\u3400-\u9fff\uff01-\uff0f\uff1a-\uff20\uff66-\uff9f]"
_CJ_GAP = re.compile(rf"(?<={_CJ}) +(?={_CJ})")


def clean_transcript(
    t: Transcript, limits: FilterLimits | None = None, short: bool = False
) -> Transcript | None:
    """Câu đem dịch được, hoặc None nếu nên bỏ.

    Whisper đôi khi nghe đúng câu đầu rồi lặp mãi ("Thank you. Thank you. Thank you. ...").
    Trước đây cả câu bị bỏ vì lặp; giờ cắt phần lặp về một lần rồi mới lọc câu bịa, để câu
    thật không bị mất.
    """
    # SenseVoice hay trả tiếng Nhật có dấu cách giữa các từ ("装備 を 着用"): bản nháp Firefox ra
    # rác. Chữ Nhật, Trung không viết cách nên bỏ; dấu cách cạnh chữ Latin, số, Hàn giữ nguyên.
    if (joined := _CJ_GAP.sub("", t.text)) != t.text:
        t = replace(t, text=joined)
    text = collapse_repeats(t.text, min_run=STT_REPEAT_RUN)
    if text != t.text:
        letters = sum(ch.isalpha() for ch in normalize(text))
        if letters < MIN_LETTERS_AFTER_TRIM:
            return None
        t = replace(t, text=text)
    return None if is_hallucination(t, limits=limits or WHISPER_LIMITS, short=short) else t
