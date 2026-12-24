"""Chọn bộ nhận giọng theo tên model trong Cài đặt (voice_model)."""

from __future__ import annotations

from dichtat.engines.stt.base import SttEngine
from dichtat.engines.stt.cohere import MODEL_NAME as COHERE
from dichtat.engines.stt.sensevoice import MODEL_NAME as SENSEVOICE

STT_MODELS = ("tiny", "base", "small", "medium", "large-v3-turbo", SENSEVOICE, COHERE)


def make_stt_engine(model: str, threads: int | None = None) -> SttEngine:
    """ "sensevoice", "cohere-nano"; còn lại là tên model Whisper. ValueError nếu tên lạ."""
    if model == SENSEVOICE:
        from dichtat.engines.stt.sensevoice import SenseVoiceEngine

        return SenseVoiceEngine(threads=threads)
    if model == COHERE:
        from dichtat.engines.stt.cohere import CohereEngine

        return CohereEngine(threads=threads)
    from dichtat.engines.stt.whisper import FasterWhisperEngine

    return FasterWhisperEngine(model=model, threads=threads)


def stt_label(model: str) -> str:
    names = {SENSEVOICE: "SenseVoice", COHERE: "Cohere Transcribe Nano"}
    return names.get(model, f"Whisper {model}")
