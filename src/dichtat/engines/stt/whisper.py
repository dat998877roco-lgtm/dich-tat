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
SAMPLE_RATE = 16000
# Whisper luôn chạy phần mã hóa trên cả khung 30 s, nên câu 1,5 s cũng tốn gần bằng câu 8 s
# (laptop: small CPU 3,3-4,6 s mỗi câu). Khi máy nghe chậm hơn người nói, gộp các câu đang
# chờ thành một khung (chèn khoảng lặng giữa hai câu) để nhận cùng lúc với giá của một câu.
BATCH_GAP_S = 0.5
MAX_BATCH_S = 24.0  # cộng khoảng lặng vẫn dưới 30 s: một khung, một lượt mã hóa
# Chặn câu bịa lặp vô tận (một câu 1,8 s từng ra 84 từ, tốn 9 s): tối đa chừng ấy token
# cho mỗi giây âm thanh, cộng phần đầu.
TOKENS_PER_S = 10
MAX_TOKENS = 400


def models_dir() -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models"


def default_threads() -> int:
    """Dùng nửa số nhân: phần còn lại để game và OCR chạy mượt."""
    return max(2, min(8, (os.cpu_count() or 4) // 2))


class FasterWhisperEngine:
    max_batch_s = MAX_BATCH_S  # VoiceTranslator gộp các câu đang chờ tới chừng này giây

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
        return self.transcribe_many([audio], language)[0]

    def transcribe_many(self, audios: list[np.ndarray], language: str | None) -> list[Transcript]:
        """Nhận nhiều câu trong một lượt (gộp thành một khung, tổng nên dưới MAX_BATCH_S).

        Mỗi đoạn Whisper trả về được gán cho câu chứa điểm giữa của đoạn đó (theo mốc thời
        gian), nên mỗi câu vẫn ra một dòng phụ đề riêng.
        """
        if not audios:
            return []
        self.load()
        assert self._model is not None
        gap = np.zeros(int(BATCH_GAP_S * SAMPLE_RATE), dtype=np.float32)
        pieces: list[np.ndarray] = []
        spans: list[tuple[float, float]] = []
        pos = 0
        for i, a in enumerate(audios):
            a = np.asarray(a, dtype=np.float32).reshape(-1)
            if i:
                pieces.append(gap)
                pos += gap.size
            spans.append((pos / SAMPLE_RATE, (pos + a.size) / SAMPLE_RATE))
            pieces.append(a)
            pos += a.size
        audio = np.concatenate(pieces) if len(pieces) > 1 else pieces[0]
        single = len(audios) == 1
        seconds = audio.size / SAMPLE_RATE
        try:
            segments, info = self._model.transcribe(
                audio,
                language=language,
                beam_size=1,  # nhanh gấp mấy lần beam 5, chất lượng câu ngắn gần như nhau
                condition_on_previous_text=False,  # không để câu trước kéo câu sau bịa theo
                vad_filter=False,  # đã cắt câu bằng VAD trước rồi
                without_timestamps=single,  # gộp nhiều câu thì cần mốc thời gian để tách lại
                # Một lượt giải mã: giải mã lại ở nhiệt độ cao chỉ tốn thêm vài giây cho câu bịa.
                temperature=0.0,
                max_new_tokens=min(MAX_TOKENS, int(TOKENS_PER_S * seconds) + 30),
            )
            parts = list(segments)
        except Exception as e:  # noqa: BLE001
            raise SttError(f"Whisper lỗi: {e}") from e
        texts: list[list[str]] = [[] for _ in audios]
        no_speech: list[list[float]] = [[] for _ in audios]
        logprob: list[list[float]] = [[] for _ in audios]
        for s in parts:
            text = s.text.strip()
            if not text:
                continue
            i = 0 if single else span_index(spans, getattr(s, "start", 0.0), getattr(s, "end", 0.0))
            texts[i].append(text)
            no_speech[i].append(s.no_speech_prob)
            logprob[i].append(s.avg_logprob)
        lang = getattr(info, "language", None)
        prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        out = []
        for i, a in enumerate(audios):
            out.append(
                Transcript(
                    text=" ".join(texts[i]),
                    language=lang,
                    no_speech_prob=max(no_speech[i]) if no_speech[i] else 1.0,
                    avg_logprob=sum(logprob[i]) / len(logprob[i]) if logprob[i] else -10.0,
                    duration_s=np.asarray(a).size / SAMPLE_RATE,
                    language_prob=1.0 if language else prob,
                )
            )
        return out


def span_index(spans: list[tuple[float, float]], start: float, end: float) -> int:
    """Câu (khoảng [đầu, cuối] trong khung gộp) gần điểm giữa của đoạn [start, end] nhất."""
    mid = (start + end) / 2
    best, best_d = 0, float("inf")
    for i, (a, b) in enumerate(spans):
        d = 0.0 if a <= mid <= b else min(abs(mid - a), abs(mid - b))
        if d < best_d:
            best, best_d = i, d
    return best
