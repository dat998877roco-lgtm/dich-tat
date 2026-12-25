"""Nhận ra ai đang nói bằng giọng (nghe giọng): mỗi câu một véc tơ giọng, gom câu cùng giọng.

Vì sao có bộ này: tiếng Việt phải biết ai nói với ai mới xưng hô đúng. Chỉ có chữ thì model trên
máy dịch lời mẹ nói với con thành "Tôi lo cho cậu đấy". Biết hai giọng thì context/address.py hỏi
được model quan hệ của hai người rồi dặn cách xưng hô cho từng câu.

- Model: CAM++ của 3D-Speaker (iic/speech_campplus_sv_zh_en_16k-common_advanced, Alibaba, giấy phép
  Apache-2.0), bản ONNX do k2-fsa/sherpa-onnx phát hành, 28 MB, tải lần đầu vào thư mục dữ liệu app.
- Đặc trưng: fbank 80 kiểu Kaldi, cửa sổ povey, trừ trung bình cả câu, như mã 3D-Speaker.
- Cách gom tới đâu biết tới đó (câu mới vào người giống nhất nếu đủ giống, không thì là người mới;
  câu quá ngắn thì không đoán) theo mostafizurdev/streaming-asr-diarization (MIT), viết lại.
- Hai người nói nối nhau bị gộp một câu: cắt lại ở chỗ lặng mà hai bên khác giọng (`split_voices`).

Đo 25/12 trên cuộc nói chuyện ghép từ giọng thật tiếng Anh (LibriSpeech test-clean, 2-3 người, nhạc
giả), chưa đo giọng Nhật, Hàn, Trung hay phim thật:
- câu cắt sẵn 1-4 giây: đúng người 98,0 % ở ngưỡng 0,30 (0,45: 94,2 %);
- âm liền qua bộ cắt câu của app, nghỉ 0,3-0,45 giây giữa hai người: 73-85 % khi không cắt lại,
  95-100 % khi có cắt lại; nghỉ 0,8 giây thì cách nào cũng đủ;
- một người đọc liền 4-8 giây, 139 câu, có và không có nhạc: không cắt nhầm câu nào.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dichtat.engines.audio.denoise import _download, install_model
from dichtat.engines.audio.vad import SAMPLE_RATE
from dichtat.engines.stt.sensevoice import _mel_banks

log = logging.getLogger(__name__)

MODEL_DIR = "speaker-campplus"
MODEL_FILE = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
# "recongition" là lỗi chính tả có sẵn trong tên bản phát hành của k2-fsa.
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    f"speaker-recongition-models/{MODEL_FILE}"
)
MODEL_SHA256 = "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b"

MIN_S = 0.7  # câu ngắn hơn ("ừ", "hả?"): véc tơ giọng không đủ tin, không đoán người nói
MAX_S = 6.0  # câu dài chỉ cần chừng này giây ở giữa
SAME = 0.30  # giống từ mức này trở lên: cùng một người
SPLIT_BELOW = 0.20  # hai bên một chỗ lặng giống nhau dưới mức này: hai người, cắt ở đó
MAX_SPEAKERS = 8  # phim, game đông người: quá số này thì quên người lâu không nói nhất

_N_FFT, _WIN, _HOP = 512, 400, 160
_QUIET_FRAME = 512  # 32 ms, một khung của bộ tìm tiếng nói
_QUIET_MIN_S = 0.2  # chỗ lặng ngắn hơn là khe giữa hai chữ
_QUIET_LEVEL = 0.12  # lặng = nhỏ hơn chừng này lần mức to của câu...
_QUIET_FLOOR = 2.0  # ... hay chừng này lần chỗ nhỏ tiếng nhất (có nhạc nền thì không lặng hẳn)
_SIDE_MIN_S = 0.9  # mỗi bên phải đủ dài để nghe ra giọng
_SIDE_MAX_S = 3.0  # chỉ nghe chừng này giây sát chỗ lặng
_SPLIT_TRIES = 3  # mỗi đoạn chỉ thử mấy chỗ lặng dài nhất


def model_path() -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models" / MODEL_DIR / MODEL_FILE


def ensure_model(
    target: Path | None = None, fetch: Callable[[str, Path], None] = _download
) -> Path | None:
    """Đường dẫn model, tải về nếu chưa có. None nếu không tải được: nghe giọng vẫn chạy như khi
    không biết ai đang nói."""
    target = target or model_path()
    if target.is_file():
        return target
    try:
        install_model(target, url=MODEL_URL, sha256=MODEL_SHA256, fetch=fetch)
    except Exception as e:  # noqa: BLE001 - mạng, ổ đầy, sai mã
        log.warning("Không tải được model nhận người nói (%s)", e)
        return None
    log.info("Đã tải model nhận người nói vào %s", target)
    return target


class SpeakerEmbedder:
    """Véc tơ giọng (dài 1) của một câu 16 kHz; None khi câu quá ngắn."""

    def __init__(self, model: str | Path, threads: int = 1) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, threads)
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"])
        self._mel = _mel_banks()
        hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_WIN) / (_WIN - 1))
        self._window = (hann**0.85).astype(np.float32)

    def __call__(self, audio: np.ndarray) -> np.ndarray | None:
        x = np.asarray(audio, dtype=np.float32).reshape(-1)
        if x.size < MIN_S * SAMPLE_RATE:
            return None
        keep = int(MAX_S * SAMPLE_RATE)
        if x.size > keep:
            start = (x.size - keep) // 2
            x = x[start : start + keep]
        frames = np.lib.stride_tricks.sliding_window_view(x, _WIN)[::_HOP]
        frames = frames - frames.mean(axis=1, keepdims=True)
        prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        frames = (frames - 0.97 * prev) * self._window
        power = np.abs(np.fft.rfft(frames, _N_FFT, axis=1))[:, : _N_FFT // 2] ** 2
        fbank = np.log(np.maximum(power @ self._mel.T, np.finfo(np.float32).eps))
        fbank = (fbank - fbank.mean(axis=0)).astype(np.float32)
        out = np.asarray(self._sess.run(None, {"x": fbank[None]})[0][0], dtype=np.float32)
        norm = float(np.linalg.norm(out))
        return out / norm if np.isfinite(norm) and norm > 0 else None


def _quiet_spots(audio: np.ndarray) -> list[int]:
    """Giữa các chỗ lặng trong câu (vị trí mẫu), chỗ lặng dài nhất trước."""
    n = audio.size // _QUIET_FRAME
    frames = audio[: n * _QUIET_FRAME].reshape(n, _QUIET_FRAME)
    level = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    level = np.convolve(level, np.ones(3) / 3, "same")  # tiếng trống lẻ không cắt đôi chỗ lặng
    loud, floor = np.percentile(level, 80), np.percentile(level, 8)
    quiet = level < max(_QUIET_LEVEL * loud, _QUIET_FLOOR * floor)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], quiet, [False]]).astype(np.int8)))
    side = _SIDE_MIN_S * SAMPLE_RATE
    spots = []
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        middle = int(start + end) * _QUIET_FRAME // 2
        long_enough = (end - start) * _QUIET_FRAME >= _QUIET_MIN_S * SAMPLE_RATE
        if long_enough and side <= middle <= audio.size - side:
            spots.append((int(end - start), middle))
    return [middle for _, middle in sorted(spots, reverse=True)]


def split_voices(
    audio: np.ndarray, embed: Callable[[np.ndarray], np.ndarray | None]
) -> list[np.ndarray]:
    """Hai người nói nối nhau, nghỉ chưa tới 0,7 giây thì bộ cắt câu gộp làm một. Cắt lại ở chỗ
    lặng mà hai bên khác giọng; cùng một giọng thì để nguyên câu."""
    if audio.size < 2 * _SIDE_MIN_S * SAMPLE_RATE:
        return [audio]
    near = int(_SIDE_MAX_S * SAMPLE_RATE)
    for at in _quiet_spots(audio)[:_SPLIT_TRIES]:
        left, right = embed(audio[:at][-near:]), embed(audio[at:][:near])
        if left is not None and right is not None and float(left @ right) < SPLIT_BELOW:
            return split_voices(audio[:at], embed) + split_voices(audio[at:], embed)
    return [audio]


@dataclass
class _Voice:
    number: int
    center: np.ndarray
    seconds: float
    last: int


class SpeakerTracker:
    """Đánh số người nói 1, 2, 3... theo thứ tự nghe thấy."""

    def __init__(self, same: float = SAME, max_speakers: int = MAX_SPEAKERS) -> None:
        self._same = same
        self._max = max(1, max_speakers)
        self._voices: list[_Voice] = []
        self._turn = 0
        self._next = 1

    def assign(self, vector: np.ndarray | None, seconds: float) -> int | None:
        """Số của người nói câu này; None khi không đoán được."""
        if vector is None:
            return None
        self._turn += 1
        best = max(self._voices, key=lambda v: float(v.center @ vector), default=None)
        if best is not None and float(best.center @ vector) >= self._same:
            center = best.center * best.seconds + vector * seconds
            best.center = center / max(float(np.linalg.norm(center)), 1e-9)
            best.seconds += seconds
            best.last = self._turn
            return best.number
        if len(self._voices) >= self._max:
            self._voices.remove(min(self._voices, key=lambda v: v.last))
        voice = _Voice(self._next, vector, seconds, self._turn)
        self._next += 1
        self._voices.append(voice)
        return voice.number


class SpeakerId:
    """Nối hai phần trên cho luồng nhận giọng: tải và nạp model ở luồng riêng (luồng nghe không đứng
    chờ), lỗi thì thôi, nghe giọng vẫn chạy như không có."""

    def __init__(
        self,
        ensure: Callable[[], Path | None] = ensure_model,
        factory: Callable[[Path], Callable[[np.ndarray], np.ndarray | None]] = SpeakerEmbedder,
    ) -> None:
        self._ensure = ensure
        self._factory = factory
        self._embed: Callable[[np.ndarray], np.ndarray | None] | None = None
        self._tracker = SpeakerTracker()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Bắt đầu một buổi nghe mới: quên giọng cũ, nạp model nếu chưa nạp."""
        self._tracker = SpeakerTracker()
        if self._embed is None and (self._thread is None or not self._thread.is_alive()):
            self._thread = threading.Thread(target=self._load, name="voice-speaker", daemon=True)
            self._thread.start()

    def _load(self) -> None:
        try:
            path = self._ensure()
            if path is not None:
                self._embed = self._factory(path)
        except Exception:  # noqa: BLE001 - tệp hỏng, onnxruntime lỗi
            log.exception("Không nạp được model nhận người nói")

    def split(self, audio: np.ndarray) -> list[np.ndarray]:
        """Câu dính lời hai người thành từng phần; chưa nạp model hay lỗi thì trả nguyên câu."""
        if self._embed is None:
            return [audio]
        try:
            return split_voices(audio, self._embed)
        except Exception:  # noqa: BLE001 - không cắt được thì nhận giọng cả câu như trước
            log.exception("Tách lời hai người lỗi")
            return [audio]

    def __call__(self, audio: np.ndarray) -> int | None:
        if self._embed is None:
            return None
        try:
            return self._tracker.assign(self._embed(audio), audio.size / SAMPLE_RATE)
        except Exception:  # noqa: BLE001 - một câu lỗi thì câu đó không có người nói
            log.exception("Nhận người nói lỗi")
            return None
