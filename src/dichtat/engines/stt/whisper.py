"""Nhận giọng bằng faster-whisper (Whisper chạy trên máy, miễn phí, không gửi âm thanh đi đâu).

- Mặc định chạy CPU int8: không tranh VRAM với Ollama (gemma4 đã chiếm gần hết 4 GB của
  RTX 3050) và không cần cài thêm thư viện CUDA của NVIDIA.
- Model tải từ Hugging Face lần đầu dùng, lưu ở ~/.dichtat/models (base ~145 MB,
  small ~480 MB), các lần sau chạy không cần mạng.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np

from dichtat.engines.stt.base import SttError, Transcript

log = logging.getLogger(__name__)

WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3-turbo")


def models_dir() -> Path:
    return Path(os.environ.get("DICHTAT_HOME", Path.home() / ".dichtat")) / "models"


def default_threads() -> int:
    """Dùng nửa số nhân: phần còn lại để game và OCR chạy mượt."""
    return max(2, min(8, (os.cpu_count() or 4) // 2))


class FasterWhisperEngine:
    def __init__(
        self,
        model: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        threads: int | None = None,
        download_root: Path | None = None,
    ) -> None:
        if model not in WHISPER_MODELS:
            raise ValueError(f"Model Whisper không hợp lệ: {model}")
        self.name = f"whisper-{model}"
        self.model_name = model
        self._device = device
        self._compute = compute_type
        self._threads = threads or default_threads()
        self._root = download_root or models_dir()
        self._model = None
        self._lock = threading.Lock()

    def is_downloaded(self) -> bool:
        """Đã có model trên máy chưa (để báo trước "đang tải lần đầu")."""
        target = self._root / f"models--Systran--faster-whisper-{self.model_name}"
        if self.model_name == "large-v3-turbo":
            target = self._root / "models--mobiuslabsgmbh--faster-whisper-large-v3-turbo"
        return any(target.glob("snapshots/*/model.bin"))

    def load(self) -> None:
        """Nạp model (tải về nếu chưa có). Chậm lần đầu, nên gọi ở luồng nền."""
        with self._lock:
            if self._model is not None:
                return
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise SttError(
                    "Chưa cài faster-whisper. Cài lại bản đầy đủ của app để dùng dịch giọng nói."
                ) from e
            self._root.mkdir(parents=True, exist_ok=True)
            try:
                self._model = WhisperModel(
                    self.model_name,
                    device=self._device,
                    compute_type=self._compute,
                    cpu_threads=self._threads,
                    download_root=str(self._root),
                )
            except Exception as e:  # noqa: BLE001 - mất mạng, thiếu DLL CUDA, file hỏng
                raise SttError(f"Không nạp được model Whisper '{self.model_name}': {e}") from e
            log.info(
                "Đã nạp Whisper %s (%s, %s, %d luồng)",
                self.model_name,
                self._device,
                self._compute,
                self._threads,
            )

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        self.load()
        assert self._model is not None
        try:
            segments, info = self._model.transcribe(
                audio.astype(np.float32),
                language=language,
                beam_size=1,  # nhanh gấp mấy lần beam 5, chất lượng câu ngắn gần như nhau
                condition_on_previous_text=False,  # không để câu trước kéo câu sau bịa theo
                vad_filter=False,  # đã cắt câu bằng VAD trước rồi
                without_timestamps=True,
                temperature=[0.0, 0.4],
            )
            parts = list(segments)
        except Exception as e:  # noqa: BLE001
            raise SttError(f"Whisper lỗi: {e}") from e
        text = " ".join(s.text.strip() for s in parts if s.text.strip())
        if parts:
            no_speech = max(s.no_speech_prob for s in parts)
            logprob = sum(s.avg_logprob for s in parts) / len(parts)
        else:
            no_speech, logprob = 1.0, -10.0
        return Transcript(
            text=text,
            language=getattr(info, "language", None),
            no_speech_prob=no_speech,
            avg_logprob=logprob,
            duration_s=audio.size / 16000,
        )
