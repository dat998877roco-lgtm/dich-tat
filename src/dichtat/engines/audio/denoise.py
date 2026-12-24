"""Lọc nhạc nền trước khi tìm chỗ có tiếng nói (nhạc game, video to hơn giọng).

Silero VAD bỏ sót gần hết lời thoại khi nhạc to hơn giọng vài dB, dù SenseVoice vẫn nghe ra
chữ trong đoạn đó. `DenoisedVad` lọc nhạc bằng GTCRN rồi mới cho VAD chấm điểm từng khung. Âm
đem đi nhận chữ vẫn là âm gốc: âm đã lọc làm bộ nhận giọng sai nhiều hơn.

Đo trong container (thread nghiên cứu, 24/12, 20 câu tiếng Anh trộn 67 bài nhạc): từ sai hoặc
mất khi nhạc to hơn giọng 3 dB 24-25% còn 11-14%, hơn 6 dB 41-98% còn 19-30%, không nhạc 2% như
cũ. Tốn thêm 6-9% một luồng CPU.

Model: GTCRN của Rong Xiaobin (https://github.com/Xiaobin-Rong/gtcrn, giấy phép MIT, Copyright
(c) 2024 Rong Xiaobin), bản ONNX chạy từng khung do k2-fsa/sherpa-onnx phát hành, 535 KB, tải về
thư mục dữ liệu app lần đầu bật nghe giọng.
"""

from __future__ import annotations

import hashlib
import logging
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dichtat.engines.audio.vad import WINDOW, FrameVad

log = logging.getLogger(__name__)

MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speech-enhancement-models/gtcrn_simple.onnx"
)
MODEL_SHA256 = "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"
MODEL_DIR = "gtcrn"
MODEL_FILE = "gtcrn_simple.onnx"

_HOP = WINDOW // 2
_CACHES = {
    "conv_cache": (2, 1, 16, 16, 33),
    "tra_cache": (2, 3, 1, 1, 16),
    "inter_cache": (2, 1, 33, 16),
}
_CHUNK = 1 << 16


def model_path() -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models" / MODEL_DIR / MODEL_FILE


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "DichTat"})
    with urllib.request.urlopen(req, timeout=20) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, _CHUNK)


def install_model(
    target: Path,
    url: str = MODEL_URL,
    sha256: str = MODEL_SHA256,
    fetch: Callable[[str, Path], None] = _download,
) -> None:
    """Tải model, kiểm mã rồi mới đặt vào `target`. Tệp tạm nằm cạnh `target` (cùng ổ với dữ liệu
    app, không dùng thư mục Temp trên ổ C). Lỗi thì không để lại tệp dở."""
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.with_name(target.name + ".tai-ve")
    work.unlink(missing_ok=True)
    try:
        fetch(url, work)
        if _sha256(work) != sha256:
            raise OSError("Tệp model lọc nhạc bị hỏng (sai mã kiểm tra)")
        work.replace(target)
    finally:
        work.unlink(missing_ok=True)


def ensure_model(
    target: Path | None = None, fetch: Callable[[str, Path], None] = _download
) -> Path | None:
    """Đường dẫn model lọc nhạc, tải về nếu chưa có. None nếu không tải được (mất mạng...):
    khi đó nghe giọng vẫn chạy với VAD thường."""
    target = target or model_path()
    if target.is_file():
        return target
    try:
        install_model(target, fetch=fetch)
    except Exception as e:  # noqa: BLE001 - mạng, ổ đầy, sai mã: dùng VAD thường
        log.warning("Không tải được model lọc nhạc nền (%s), nghe không lọc nhạc", e)
        return None
    log.info("Đã tải model lọc nhạc nền GTCRN vào %s", target)
    return target


class GtcrnStream:
    """Lọc nhạc và tiếng ồn từng khung WINDOW mẫu. Âm ra trễ _HOP mẫu (16 ms) so với âm vào."""

    def __init__(self, model: str | Path) -> None:
        import onnxruntime

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self._session = onnxruntime.InferenceSession(
            str(model), providers=["CPUExecutionProvider"], sess_options=opts
        )
        self._window = np.sqrt(np.hanning(WINDOW + 1)[:-1]).astype(np.float32)
        self.reset()

    def reset(self) -> None:
        self._caches = {k: np.zeros(shape, dtype=np.float32) for k, shape in _CACHES.items()}
        self._previous = np.zeros(_HOP, dtype=np.float32)
        self._overlap = np.zeros(_HOP, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape != (WINDOW,):
            raise ValueError(f"khung phải có {WINDOW} mẫu")
        frame = np.nan_to_num(frame.astype(np.float32), posinf=0.0, neginf=0.0)
        return np.concatenate([self._hop(frame[:_HOP]), self._hop(frame[_HOP:])])

    def _hop(self, samples: np.ndarray) -> np.ndarray:
        spectrum = np.fft.rfft(np.concatenate([self._previous, samples]) * self._window)
        self._previous = samples
        mix = np.stack([spectrum.real, spectrum.imag], axis=-1).astype(np.float32)
        enhanced, *caches = self._session.run(None, {"mix": mix[None, :, None, :], **self._caches})
        self._caches = dict(zip(_CACHES, caches, strict=True))
        out = np.fft.irfft(enhanced[0, :, 0, 0] + 1j * enhanced[0, :, 0, 1], WINDOW) * self._window
        ready = self._overlap + out[:_HOP]
        self._overlap = out[_HOP:]
        return ready.astype(np.float32)


class DenoisedVad:
    """Bọc một FrameVad: lọc nhạc bằng GTCRN rồi mới chấm điểm. Âm gốc không bị đổi."""

    def __init__(self, vad: FrameVad, model: str | Path) -> None:
        self._vad = vad
        self._denoise = GtcrnStream(model)

    @property
    def inner(self) -> FrameVad:
        return self._vad

    def reset(self) -> None:
        self._vad.reset()
        self._denoise.reset()

    def __call__(self, frame: np.ndarray) -> float:
        return self._vad(self._denoise(frame))
