"""Đọc lại câu tiếng Anh bằng Peel Listen 1 (BananaPeelLabs, bản 71 MB, Apache-2.0).

Đo trong máy ảo 31/12/2026, từ sai SenseVoice -> Peel: YouTube và podcast 12,1% -> 7,0%, họp nhóm
19,3% -> 16,0%, đọc sách 8,0% -> 4,1%, lẫn nhạc to hơn lời 3 dB 21,8% -> 16,3%. Chưa loại trừ
được việc dữ liệu học của model trùng một phần với các bộ đo này. Thêm khoảng 80 MB RAM.

Model là zipformer transducer. App đã có onnxruntime nên phần tính đặc trưng và giải mã viết lại
bằng numpy theo cách làm của sherpa-onnx, không cài thêm gói. Tải lần đầu nghe tiếng Anh; thiếu
model thì giữ câu của SenseVoice.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import threading
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from dichtat.engines.stt.spoken_numbers import to_digits
from dichtat.engines.stt.tinyasr import _download

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MIN_S = 1.5  # đoạn ngắn hơn chưa đo: để SenseVoice
MAX_S = 25.0  # dài quá 30 giây thì model bỏ sót lời
COMMIT = "e0b0d515b74bdc63f7ca8dd63a95493038d35392"
URL = f"https://huggingface.co/BananaPeelLabs/peel-listen-1/resolve/{COMMIT}/71mb/"
# Mã SHA256 đo từ bản tải về ngày 31/12/2026. Khác là hỏng hoặc bị thay: không dùng.
FILES = {
    "encoder.int8.onnx": "1d4aebf88769c32a29b0c57a27b66cb6e857b2816a42543f44715a92bb903299",
    "decoder.int8.onnx": "f563130651337cc46c051b1610feca10c546efe0831d4a9e4add25b896543baa",
    "joiner.int8.onnx": "7aa80a0f34fc9892ced0786ca352e479462386dba265788535a198fa718b2cb7",
    "tokens.txt": "a238b7a0fa67aa6be998ca13dd129d69c50639970583e32232dd149e5448210a",
}
_WIN, _HOP, _N_FFT, _MELS = 400, 160, 512, 80
_BEAM = 4
_CONTEXT = 3  # bộ đoán chữ kế nhìn ba mẩu chữ trước
_CACHE = 5000


def model_dir() -> Path:
    from dichtat.engines.stt.sensevoice import models_dir

    return models_dir() / "peel-listen-1-71mb"


def is_downloaded(folder: Path) -> bool:
    return all((folder / name).is_file() for name in FILES)


def install_model(
    folder: Path,
    fetch: Callable[[str, Path], None] = _download,
    files: Mapping[str, str] | None = None,
    url: str | None = None,
) -> None:
    """Tải từng tệp, kiểm mã rồi mới đặt vào `folder`. OSError nếu tải hỏng."""
    files, url = files or FILES, url or URL
    work = folder.with_name(folder.name + ".tai-ve")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        for name, digest in files.items():
            fetch(url + name, work / name)
            with (work / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                    raise OSError(f"tệp {name} sai mã kiểm tra")
        shutil.rmtree(folder, ignore_errors=True)
        work.rename(folder)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def tidy(text: str) -> str:
    """Model viết dấu bằng ký hiệu: "hey <cap> peel <cap> <,>" thành "Hey Peel,"."""
    out: list[str] = []
    for word in re.sub(r"(<[^<> ]+>)", r" \1 ", text).split():
        if word == "<cap>":
            if out:
                out[-1] = re.sub(r"[a-z]", lambda m: m[0].upper(), out[-1], count=1)
        elif word == "<upp>":
            if out:
                out[-1] = out[-1].upper()
        elif word in ("<.>", "<,>", "<?>"):
            if out:
                out[-1] += word[1]
        elif word != "<unk>":
            out.append(word)
    return " ".join(out)


def _mel_banks() -> np.ndarray:
    def mel(f: np.ndarray | float) -> np.ndarray:
        return 1127.0 * np.log1p(np.asarray(f, np.float64) / 700.0)

    edges = np.linspace(mel(20.0), mel(7600.0), _MELS + 2)
    bins = mel(np.arange(_N_FFT // 2) * SAMPLE_RATE / _N_FFT)
    up = (bins - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - bins) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


class PeelListen:
    """Model đã nạp. Chỉ gọi từ một luồng một lúc."""

    def __init__(self, folder: Path, threads: int) -> None:
        import onnxruntime as ort

        def session(name: str, count: int) -> ort.InferenceSession:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads, opts.inter_op_num_threads = count, 1
            path = str(folder / f"{name}.int8.onnx")
            return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

        self._encoder = session("encoder", threads)
        self._decoder = session("decoder", 1)  # hai phần này rất nhỏ: thêm luồng chỉ chậm đi
        self._joiner = session("joiner", 1)
        self._tokens: dict[int, str] = {}
        for line in (folder / "tokens.txt").read_text(encoding="utf-8").splitlines():
            token, _, index = line.rpartition(" ")
            self._tokens[int(index)] = token
        # 0 là "không có chữ"; <unk> cũng không thêm chữ nào.
        self._silent = {0} | {i for i, t in self._tokens.items() if t == "<unk>"}
        self._mel = _mel_banks()
        self._window = (
            (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(_WIN) / (_WIN - 1))) ** 0.85
        ).astype(np.float32)
        self._seen: dict[tuple[int, ...], np.ndarray] = {}

    def _features(self, audio: np.ndarray) -> np.ndarray:
        """Đặc trưng fbank như kaldi: khung canh giữa, hai đầu soi gương."""
        size = audio.size
        index = np.arange((size + _HOP // 2) // _HOP)[:, None] * _HOP
        index = index + (_HOP - _WIN) // 2 + np.arange(_WIN)
        index = np.where(index < 0, -index - 1, index)
        index = np.where(index >= size, 2 * size - 1 - index, index)
        frames = audio[index]
        frames = frames - frames.mean(axis=1, keepdims=True)
        prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        frames = (frames - 0.97 * prev) * self._window
        power = np.abs(np.fft.rfft(frames, _N_FFT, axis=1))[:, : _N_FFT // 2] ** 2
        fbank = np.log(np.maximum(power @ self._mel.T, np.finfo(np.float32).eps))
        return fbank.astype(np.float32)

    def _context(self, contexts: list[tuple[int, ...]]) -> np.ndarray:
        """Đầu ra bộ đoán chữ, nhớ lại vì các mẩu chữ hay gặp lặp rất nhiều."""
        if len(self._seen) > _CACHE:
            self._seen.clear()
        new = [c for c in dict.fromkeys(contexts) if c not in self._seen]
        if new:
            rows = self._decoder.run(None, {"y": np.array(new, np.int64)})[0]
            self._seen.update(zip(new, rows, strict=True))
        return np.stack([self._seen[c] for c in contexts])

    def _search(self, encoded: np.ndarray) -> tuple[int, ...]:
        """Dò chùm: mỗi khung thêm nhiều nhất một mẩu chữ, giữ bốn đường điểm cao nhất."""
        paths: dict[tuple[int, ...], float] = {(-1,) * (_CONTEXT - 1) + (0,): 0.0}
        for frame in encoded:
            keys = list(paths)
            feed = {
                "encoder_out": np.repeat(frame[None], len(keys), axis=0),
                "decoder_out": self._context([k[-_CONTEXT:] for k in keys]),
            }
            score = self._joiner.run(None, feed)[0].astype(np.float64)
            score -= score.max(axis=1, keepdims=True)
            score -= np.log(np.exp(score).sum(axis=1, keepdims=True))
            score += np.array([paths[k] for k in keys])[:, None]
            size, flat = score.shape[1], score.ravel()
            paths = {}
            for i in np.argpartition(-flat, _BEAM)[:_BEAM]:
                row, token = divmod(int(i), size)
                key = keys[row] if token in self._silent else (*keys[row], token)
                old = paths.get(key)
                paths[key] = float(flat[i] if old is None else np.logaddexp(old, flat[i]))
        return max(paths, key=lambda k: paths[k] / len(k))[_CONTEXT:]

    def read(self, audio: np.ndarray) -> str:
        """Chữ nghe được của một câu tiếng Anh 16 kHz mono."""
        audio = np.asarray(audio, np.float32).reshape(-1)
        audio = np.pad(audio, (0, max(0, SAMPLE_RATE - audio.size)))
        feats = self._features(audio)[None]
        feed = {"x": feats, "x_lens": np.array([feats.shape[1]], np.int64)}
        encoded, size = self._encoder.run(None, feed)
        ids = self._search(encoded[0][: int(size[0])])
        text = "".join(self._tokens[i] for i in ids).replace("\u2581", " ")
        return to_digits(tidy(text))


class EnglishReader:
    """Tải và nạp model ở luồng nền khi gặp câu Anh đầu tiên; chưa xong hay hỏng thì trả None."""

    def __init__(
        self,
        threads: int,
        folder: Path | None = None,
        fetch: Callable[[str, Path], None] | None = None,
    ) -> None:
        self._threads, self._folder = threads, folder
        self._fetch = fetch or _download
        self._model: PeelListen | None = None
        self.state = "idle"

    def read(self, audio: np.ndarray) -> str | None:
        if not MIN_S * SAMPLE_RATE <= audio.size <= MAX_S * SAMPLE_RATE:
            return None
        if self.state == "idle":
            self.state = "loading"
            threading.Thread(target=self._load, name="peel-load", daemon=True).start()
        if self.state != "ready" or self._model is None:
            return None
        try:
            return self._model.read(audio)
        except Exception:  # noqa: BLE001 - lỗi onnxruntime (hết bộ nhớ...)
            log.exception("Peel Listen lỗi: từ giờ chỉ dùng SenseVoice")
            self.state, self._model = "failed", None
            return None

    def _load(self) -> None:
        folder = self._folder or model_dir()
        try:
            if not is_downloaded(folder):
                log.info("Tải model nghe tiếng Anh Peel Listen 1 (71 MB) từ %s", URL)
                install_model(folder, self._fetch)
            model = PeelListen(folder, self._threads)
            model.read(np.zeros(SAMPLE_RATE, np.float32))  # lượt đầu chậm: chạy sẵn
            self._model = model
            self.state = "ready"
            log.info("Đã nạp Peel Listen 1 cho tiếng Anh")
        except Exception as e:  # noqa: BLE001 - mất mạng, tệp hỏng, thiếu onnxruntime
            log.warning("Không dùng được Peel Listen, tiếng Anh vẫn nghe bằng SenseVoice: %s", e)
            self.state = "failed"
