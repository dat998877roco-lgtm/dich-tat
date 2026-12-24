"""Thu "tiếng máy đang phát" (WASAPI loopback) để dịch giọng nói trong game, video.

Dùng PyAudioWPatch (bản PortAudio có WASAPI loopback), chỉ chạy trên Windows. Âm thanh
được trộn về một kênh và đổi về 16 kHz trước khi đưa cho VAD và bộ nhận giọng.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable
from typing import Protocol

import numpy as np

from dichtat.engines.audio.vad import SAMPLE_RATE

log = logging.getLogger(__name__)


class AudioSource(Protocol):
    """Nguồn âm thanh: `read()` trả về mẩu 16 kHz mono float32 (rỗng nếu chưa có)."""

    name: str

    def start(self) -> None: ...
    def read(self, timeout: float) -> np.ndarray: ...
    def stop(self) -> None: ...


class StreamResampler:
    """Đổi tần số lấy mẫu từng mẩu liên tiếp mà không bị gợn ở chỗ nối giữa hai mẩu."""

    def __init__(self, src_rate: int, dst_rate: int = SAMPLE_RATE) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("tần số lấy mẫu phải > 0")
        self._ratio = src_rate / dst_rate
        self._k = max(1, int(round(self._ratio)))
        self._tail = np.zeros(0, dtype=np.float32)  # mẫu cuối mẩu trước, để lọc và nội suy
        self._pos = 0.0  # vị trí (theo mẫu nguồn, tính từ đầu _tail) của mẫu đích kế tiếp

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float32).reshape(-1)
        if self._ratio == 1.0:
            return x
        data = np.concatenate([self._tail, x])
        if self._k > 1:  # lọc trung bình trượt: chặn tần số cao trước khi lấy mẫu thưa
            data_f = np.convolve(data, np.ones(self._k, dtype=np.float32) / self._k, mode="same")
        else:
            data_f = data
        # Chỉ nội suy tới mẫu thứ len-k để mẫu cuối (lọc chưa đủ) được tính lại ở mẩu sau.
        limit = data.size - self._k - 1
        if limit <= self._pos:
            self._tail = data
            return np.zeros(0, dtype=np.float32)
        idx = np.arange(self._pos, limit, self._ratio)
        out = np.interp(idx, np.arange(data.size), data_f).astype(np.float32)
        next_pos = self._pos + idx.size * self._ratio
        keep_from = max(0, int(next_pos) - self._k)
        self._tail = data[keep_from:]
        self._pos = next_pos - keep_from
        return out


def to_mono(raw: bytes, channels: int) -> np.ndarray:
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = data.size - data.size % channels
        data = data[:usable].reshape(-1, channels).mean(axis=1)
    return data


class LoopbackSource:
    """Thu loa mặc định đang phát. Đổi loa mặc định (cắm tai nghe) thì gọi lại start()."""

    def __init__(self, max_queue_s: float = 30.0) -> None:
        self.name = ""
        self._q: queue.Queue[np.ndarray] = queue.Queue()
        self._max_chunks = int(max_queue_s * SAMPLE_RATE / 1024) + 1
        self._pa = None
        self._stream = None
        self._lock = threading.Lock()
        self.overflowed = 0

    def start(self) -> None:
        try:
            import pyaudiowpatch as pyaudio
        except ImportError as e:
            raise RuntimeError(
                "Chưa cài thư viện thu âm thanh (pyaudiowpatch). Cài lại bản đầy đủ của app."
            ) from e
        self.stop()
        pa = pyaudio.PyAudio()
        try:
            dev = pa.get_default_wasapi_loopback()
        except Exception as e:  # noqa: BLE001
            pa.terminate()
            raise RuntimeError(f"Không tìm thấy loa để nghe: {e}") from e
        rate = int(dev["defaultSampleRate"])
        channels = max(1, int(dev["maxInputChannels"]))
        resample = StreamResampler(rate)
        q = self._q
        max_chunks = self._max_chunks

        def callback(in_data, frame_count, time_info, status):  # noqa: ANN001, ARG001
            chunk = resample(to_mono(in_data, channels))
            if chunk.size:
                if q.qsize() >= max_chunks:  # bộ nhận giọng chậm quá: bỏ phần cũ nhất
                    try:
                        q.get_nowait()
                        self.overflowed += 1
                    except queue.Empty:
                        pass
                q.put(chunk)
            return (None, pyaudio.paContinue)

        stream = pa.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=rate,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=1024,
            stream_callback=callback,
        )
        stream.start_stream()
        with self._lock:
            self._pa, self._stream = pa, stream
        self.name = str(dev.get("name", "loa mặc định"))
        log.info("Bắt đầu nghe '%s' (%d Hz, %d kênh)", self.name, rate, channels)

    def restart(self) -> None:
        """Mở lại loa mặc định. stop() trả PortAudio về trạng thái chưa khởi động nên lần mở
        này đọc lại danh sách loa: tai nghe vừa cắm, loa mặc định vừa đổi đều thấy."""
        self.start()

    def read(self, timeout: float) -> np.ndarray:
        try:
            first = self._q.get(timeout=timeout)
        except queue.Empty:
            return np.zeros(0, dtype=np.float32)
        parts = [first]
        while True:
            try:
                parts.append(self._q.get_nowait())
            except queue.Empty:
                break
        return np.concatenate(parts)

    def active(self) -> bool:
        with self._lock:
            return self._stream is not None and bool(self._stream.is_active())

    def stop(self) -> None:
        with self._lock:
            stream, pa = self._stream, self._pa
            self._stream, self._pa = None, None
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:  # noqa: BLE001
                log.exception("Lỗi khi đóng luồng thu âm thanh")
        if pa is not None:
            pa.terminate()


SourceFactory = Callable[[], AudioSource]
