"""Chọn bộ nhận giọng theo tên model trong Cài đặt (voice_model)."""

from __future__ import annotations

from dichtat.engines.stt.base import SttEngine
from dichtat.engines.stt.sensevoice import MODEL_NAME as SENSEVOICE

STT_MODELS = ("tiny", "base", "small", "medium", "large-v3-turbo", SENSEVOICE)


def make_stt_engine(model: str, threads: int | None = None) -> SttEngine:
    """ "sensevoice" là SenseVoice; còn lại là tên model Whisper. ValueError nếu tên lạ."""
    if model == SENSEVOICE:
        from dichtat.engines.stt.sensevoice import SenseVoiceEngine

        return SenseVoiceEngine(threads=threads)
    from dichtat.engines.stt.whisper import FasterWhisperEngine

    return FasterWhisperEngine(model=model, threads=threads)


def stt_label(model: str) -> str:
    return "SenseVoice" if model == SENSEVOICE else f"Whisper {model}"
