"""Tìm đoạn có tiếng nói trong luồng âm thanh 16 kHz và cắt thành từng câu (utterance).

- `SileroVad`: model Silero VAD (file .onnx đi kèm gói faster-whisper), phân biệt tiếng nói
  với nhạc nền, tiếng động trong game tốt hơn nhiều so với đo độ to.
- `EnergyVad`: dự phòng khi không có Silero, chỉ dựa vào độ to so với mức ồn nền.
- `UtteranceSegmenter`: nhận âm thanh từng mẩu, trả về câu hoàn chỉnh khi người nói ngừng
  đủ lâu, hoặc khi câu quá dài (cắt ép để phụ đề không trễ quá).
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
WINDOW = 512  # Silero chấm điểm từng khung 512 mẫu (32 ms ở 16 kHz)
_SHORT_TAIL = 8  # số khung lặng giữ lại sau tiếng rất ngắn


class FrameVad(Protocol):
    def __call__(self, frame: np.ndarray) -> float:
        """Xác suất có tiếng nói trong một khung WINDOW mẫu float32 [-1, 1]."""
        ...

    def reset(self) -> None: ...


def silero_model_path() -> Path | None:
    """Đường dẫn file silero_vad*.onnx trong gói faster-whisper (None nếu chưa cài)."""
    try:
        from faster_whisper.utils import get_assets_path
    except Exception:  # noqa: BLE001 - chưa cài faster-whisper
        return None
    files = sorted(Path(get_assets_path()).glob("silero_vad*.onnx"))
    return files[-1] if files else None


class SileroVad:
    """Chạy Silero VAD từng khung, giữ trạng thái giữa các khung (dùng cho luồng trực tiếp)."""

    CONTEXT = 64

    def __init__(self, model_path: str | Path) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self._session = onnxruntime.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"], sess_options=opts
        )
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        if frame.shape != (WINDOW,):
            raise ValueError(f"khung phải có {WINDOW} mẫu")
        x = np.concatenate([self._context, frame.astype(np.float32)])[None, :]
        out, self._h, self._c = self._session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._context = frame[-self.CONTEXT :].astype(np.float32)
        return float(np.asarray(out).reshape(-1)[0])


class EnergyVad:
    """Dự phòng: khung to hơn mức ồn nền `ratio` lần (và trên ngưỡng tuyệt đối) là có tiếng."""

    def __init__(self, ratio: float = 3.0, floor: float = 0.004) -> None:
        self._ratio = ratio
        self._floor = floor
        self.reset()

    def reset(self) -> None:
        self._noise = self._floor

    def __call__(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
        speech = rms > max(self._floor, self._noise * self._ratio)
        if not speech:  # mức ồn nền đi theo những khung im lặng
            self._noise = 0.95 * self._noise + 0.05 * max(rms, self._floor)
        return 1.0 if speech else 0.0


def default_vad(denoise: Path | None = None) -> FrameVad:
    """Silero VAD (dự phòng: VAD theo độ to). `denoise`: đường dẫn model GTCRN đã tải thì lọc
    nhạc nền trước khi chấm điểm (xem denoise.py); không chạy được thì dùng Silero như cũ."""
    path = silero_model_path()
    if path is None:
        log.info("Chưa có Silero VAD (faster-whisper chưa cài), dùng VAD theo độ to")
        return EnergyVad()
    try:
        vad: FrameVad = SileroVad(path)
    except Exception as e:  # noqa: BLE001
        log.warning("Không chạy được Silero VAD (%s), dùng VAD theo độ to", e)
        return EnergyVad()
    if denoise is not None:
        from dichtat.engines.audio.denoise import DenoisedVad

        try:
            return DenoisedVad(vad, denoise)
        except Exception as e:  # noqa: BLE001 - tệp model hỏng, onnxruntime lỗi
            log.warning("Không chạy được bộ lọc nhạc nền (%s), nghe không lọc nhạc", e)
    return vad


# Cắt theo dấu hết câu của bản nghe thử: tìm chỗ lặng quanh dấu, vì dấu hiện ra sớm hay muộn hơn
# chỗ ngừng thật một chút.
END_BEFORE_S, END_AFTER_S = 0.25, 0.35
PAUSE_S = 0.2  # khoảng lặng ghi cho câu sau chỗ cắt đó: ngắn, nhưng không phải cắt ép giữa lời


class UtteranceSegmenter:
    """Gom khung có tiếng nói thành câu.

    - Bắt đầu câu khi xác suất >= `threshold`.
    - Kết thúc khi im lặng (xác suất < `threshold - 0.15`) liên tục `silence_ms`. 500 ms từng
      cắt giữa câu (mất "last night" khi giọng đọc ngắt hơi), nên mặc định 700 ms. Nhưng 700 ms
      lại gộp hai câu liền nhau thành một đoạn 6 s (phụ đề đầu chậm thêm 2,5 s), nên khi câu đã
      dài quá `long_after_s` thì chỉ cần lặng `long_silence_ms`.
    - Câu dài quá `max_s` thì cắt ép (người nói liền mạch, nhạc có lời...), nhưng cắt ở khung
      nhỏ tiếng nhất trong `cut_window_s` giây cuối để không đứt giữa từ; phần sau chỗ cắt mở
      đầu câu kế tiếp (ý tưởng quietest_cut của bilingual-subtitle-app, MIT, viết lại).
    - Tiếng ngắn hơn `min_speech_ms` thường là tiếng click, tiếng súng, nhưng cũng có thể là "네.",
      "はい", "Up!". Từ `short_ms` trở lên thì vẫn trả về, cắt bớt đuôi lặng, và ghi True ở
      `shorts` để người gọi chỉ tin khi bộ nhận giọng rất chắc. Ngắn hơn nữa, hoặc
      `short_ms=None`, thì bỏ.
    - Giữ `pad_ms` âm thanh trước khi bắt đầu để không mất âm đầu.
    - `gaps`: với mỗi câu lượt `feed` vừa trả về, số giây lặng giữa nó và câu trước; 0 khi câu
      trước bị cắt ép ngay chỗ đó, None khi là câu đầu.
    """

    def __init__(
        self,
        vad: FrameVad | None = None,
        threshold: float = 0.5,
        silence_ms: int = 700,
        long_after_s: float = 3.0,
        long_silence_ms: int = 400,
        max_s: float = 8.0,
        min_speech_ms: int = 250,
        pad_ms: int = 200,
        on_level: Callable[[float], None] | None = None,
        cut_window_s: float = 1.5,
        short_ms: int | None = 130,
    ) -> None:
        self._vad = vad or default_vad()
        self._on = threshold
        self._off = max(0.05, threshold - 0.15)
        frame_ms = WINDOW * 1000 / SAMPLE_RATE
        self._silence_frames = max(1, round(silence_ms / frame_ms))
        # Câu đã dài: ngắt ở khoảng lặng ngắn hơn để phụ đề không phải chờ cả đoạn văn.
        self._long_frames = max(1, round(long_after_s * 1000 / frame_ms))
        self._long_silence_frames = max(
            1, min(self._silence_frames, round(long_silence_ms / frame_ms))
        )
        self._max_frames = max(1, round(max_s * 1000 / frame_ms))
        self._cut_frames = max(1, min(self._max_frames - 1, round(cut_window_s * 1000 / frame_ms)))
        self._min_frames = max(1, round(min_speech_ms / frame_ms))
        self._short_frames = self._min_frames
        if short_ms is not None:
            self._short_frames = min(self._min_frames, max(1, round(short_ms / frame_ms)))
        self._pad = deque(maxlen=max(0, round(pad_ms / frame_ms)))
        self._on_level = on_level
        self.gaps: list[float | None] = []
        self.shorts: list[bool] = []
        self.reset()

    def reset(self) -> None:
        self._vad.reset()
        self._buf = np.zeros(0, dtype=np.float32)
        self._frames: list[np.ndarray] = []
        self._probs: list[float] = []
        self._speech_frames = 0
        self._silence = 0
        self._active = False
        self._pad.clear()
        self._quiet: int | None = None  # số khung lặng từ câu trước tới giờ
        self._gap: float | None = None

    @property
    def active(self) -> bool:
        """Đang ở giữa một câu."""
        return self._active

    def so_far(self) -> np.ndarray | None:
        """Phần đã thu của câu đang nói, để nghe thử trước. None khi không có câu nào, hoặc người
        nói vừa ngừng: câu sắp xong, đợi cả câu thì hơn."""
        if not self._active or self._silence >= self._long_silence_frames // 2:
            return None
        return np.concatenate(self._frames)

    @property
    def seconds(self) -> float:
        """Câu đang nói đã dài bao nhiêu giây."""
        return len(self._frames) * WINDOW / SAMPLE_RATE if self._active else 0.0

    def cut_at(self, second: float) -> np.ndarray | None:
        """Cắt câu đang nói ở chỗ lặng quanh giây `second` (bản nghe thử thấy hết một câu ở đó),
        phần sau thành đầu câu kế tiếp. None khi quanh đó không có chỗ lặng: cắt thì đứt từ."""
        per_s = SAMPLE_RATE / WINDOW
        start = max(1, int((second - END_BEFORE_S) * per_s))
        stop = min(len(self._frames) - 1, int((second + END_AFTER_S) * per_s))
        if not self._active or start >= stop:
            return None
        best = min(range(start, stop), key=self._loudness)
        if self._probs[best] >= self._off:
            return None
        self.gaps, self.shorts = [], []
        return self._cut(best, PAUSE_S)

    def _loudness(self, i: int) -> tuple[float, float, int]:
        # Hòa nhau thì lấy khung muộn nhất: tiếng đều thì cắt ở cuối như trước.
        return round(self._probs[i], 2), round(float(np.mean(np.abs(self._frames[i]))), 4), -i

    def feed(self, audio: np.ndarray) -> list[np.ndarray]:
        """Đưa thêm âm thanh 16 kHz mono float32; trả về các câu vừa hoàn chỉnh."""
        self.gaps, self.shorts = [], []
        if audio.size == 0:
            return []
        self._buf = np.concatenate([self._buf, audio.astype(np.float32).reshape(-1)])
        out: list[np.ndarray] = []
        n = self._buf.size // WINDOW
        for i in range(n):
            frame = self._buf[i * WINDOW : (i + 1) * WINDOW]
            done = self._step(frame)
            if done is not None:
                out.append(done)
        self._buf = self._buf[n * WINDOW :]
        return out

    def flush(self) -> np.ndarray | None:
        """Lấy nốt câu đang dở (khi tắt nghe)."""
        done = self._finish() if self._active else None
        if self.shorts and self.shorts[-1]:
            done = None  # tiếng quá ngắn lúc tắt nghe: không đáng đợi
        self.reset()
        return done

    def _step(self, frame: np.ndarray) -> np.ndarray | None:
        prob = self._vad(frame)
        if self._on_level is not None:
            self._on_level(prob)
        if not self._active:
            if prob >= self._on:
                self._active = True
                self._frames = [*self._pad, frame]
                self._probs = [0.0] * len(self._pad) + [prob]
                self._speech_frames = 1
                self._silence = 0
                self._pad.clear()
                self._gap = None if self._quiet is None else self._quiet * WINDOW / SAMPLE_RATE
            else:
                self._pad.append(frame)
                if self._quiet is not None:
                    self._quiet += 1
            return None
        self._frames.append(frame)
        self._probs.append(prob)
        if prob >= self._off:
            self._speech_frames += 1
            self._silence = 0
        else:
            self._silence += 1
        need = (
            self._long_silence_frames
            if len(self._frames) - self._silence >= self._long_frames
            else self._silence_frames
        )
        if self._silence >= need:
            return self._finish()
        if len(self._frames) >= self._max_frames:
            return self._cut_quietest()
        return None

    def _cut_quietest(self) -> np.ndarray | None:
        """Câu quá dài: cắt ở khung ít tiếng nói nhất (rồi nhỏ tiếng nhất) trong đoạn cuối,
        phần sau chỗ cắt giữ lại làm đầu câu kế tiếp."""
        n = len(self._frames)
        start = n - self._cut_frames
        return self._cut(min(range(start, n), key=self._loudness), 0.0)

    def _cut(self, best: int, gap: float) -> np.ndarray | None:
        """Trả về phần tới hết khung `best`; phần sau là câu đang nói, cách phần trước `gap`."""
        head_frames, head_probs = self._frames[: best + 1], self._probs[: best + 1]
        tail_frames, tail_probs = self._frames[best + 1 :], self._probs[best + 1 :]
        self._frames, self._probs = head_frames, head_probs
        self._speech_frames = sum(1 for p in head_probs if p >= self._off)
        done = self._finish()
        if tail_frames:
            self._active = True
            self._gap = None if done is None else gap
            self._frames, self._probs = tail_frames, tail_probs
            self._speech_frames = sum(1 for p in tail_probs if p >= self._off)
            silence = 0
            for p in reversed(tail_probs):
                if p >= self._off:
                    break
                silence += 1
            self._silence = silence
        return done

    def _finish(self) -> np.ndarray | None:
        frames, speech, silence = self._frames, self._speech_frames, self._silence
        total = len(frames)
        self._frames = []
        self._probs = []
        self._speech_frames = 0
        self._silence = 0
        self._active = False
        short = speech < self._min_frames
        if short:
            frames = frames[: len(frames) - max(0, silence - _SHORT_TAIL)]
        if speech < self._short_frames or not frames:
            if self._quiet is not None:
                self._quiet += total
            return None
        self.gaps.append(self._gap)
        self.shorts.append(short)
        self._quiet = silence
        return np.concatenate(frames)
