"""Nhận giọng bằng SenseVoice-Small (chạy trên máy bằng onnxruntime, miễn phí).

Vì sao có thêm bộ này: Whisper small trên CPU laptop tốn 3,3-4,6 s mỗi câu dù câu ngắn hay dài,
nên nghe hội thoại nhanh là tụt lại phía sau. SenseVoice không giải mã từng chữ một như Whisper:
đoạn 8 s chừng 0,3 s, đoạn 2 s chừng 0,1 s (đo trên máy chủ 4 nhân), và tự nhận tiếng.

- Chỉ biết 5 tiếng: Trung (zh), Anh (en), Nhật (ja), Hàn (ko), Quảng Đông (yue). Tiếng khác bị
  gán "en" và ra chữ vô nghĩa, nên tiếng khác vẫn dùng Whisper.
- Model: SenseVoiceSmall của FunAudioLLM/FunASR (Alibaba), bản ONNX int8 do k2-fsa/sherpa-onnx
  chuyển đổi. Trọng số theo FunASR Model License 1.1: được dùng, sửa, chia sẻ, phải ghi nguồn
  và giữ tên model. Tải lần đầu dùng (~163 MB), lưu ở thư mục dữ liệu của app.
- Phần tính đặc trưng âm thanh (fbank 80 mel, ghép khung 7/6) viết lại bằng numpy theo cách
  làm của sherpa-onnx, không cài thêm gói nào: onnxruntime đã có sẵn cho OCR.
"""

from __future__ import annotations

import bz2  # noqa: F401 - tarfile cần để mở gói .tar.bz2; nhập ở đây để PyInstaller đóng gói
import hashlib
import logging
import shutil
import tarfile
import threading
import urllib.request
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np

from dichtat.engines.stt.base import FilterLimits, SttError, Transcript, normalize
from dichtat.engines.stt.peel import EnglishReader
from dichtat.engines.stt.short_reply import is_sure_reply
from dichtat.engines.stt.tinyasr import KoreanReader

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
LANGUAGES = ("zh", "en", "ja", "ko", "yue")
MODEL_NAME = "sensevoice"
PACKAGE = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/" + PACKAGE + ".tar.bz2"
)
# Mã SHA256 của hai tệp cần dùng, đo từ bản tải về ngày 24/12/2026. Khác là tệp hỏng hoặc bị
# thay: xoá và báo lỗi, không chạy.
FILES = {
    "model.int8.onnx": "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51",
    "tokens.txt": "f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc",
}
# Đo trên mẫu (24/12): câu thật logprob -0,01 đến -0,23; im lặng/tiếng ồn ra "그.", "I.", "."
# với -0,75 đến -1,52.
SENSEVOICE_LIMITS = FilterLimits(
    max_no_speech=0.5,
    min_avg_logprob=-0.4,
    drop_below=-0.6,
    suspect_no_speech=0.3,
    suspect_logprob=-0.35,
    min_letters=2,
    sure_replies=True,
)

# Tiếng động (ESC-50) lọt lưới lọc thành "Yeah.", "Oh.", "I am.": 23/27 lần Peel Listen để
# trống, còn 272 câu nói thật thì không trống câu nào (31/12).
NOISE_WORDS = 2

_N_FFT, _WIN, _HOP, _MELS = 512, 400, 160, 80
_CHUNK = 1 << 20
_END, _WIDE_END = (".", "!", "?"), ("。", "！", "？")


def models_dir() -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models"


def default_threads() -> int:
    from dichtat.engines.stt.whisper import default_threads as whisper_threads

    return whisper_threads()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _mel_banks() -> np.ndarray:
    def mel(f: np.ndarray | float) -> np.ndarray:
        return 1127.0 * np.log1p(np.asarray(f, dtype=np.float64) / 700.0)

    edges = np.linspace(mel(20.0), mel(SAMPLE_RATE / 2), _MELS + 2)
    bins = mel(np.arange(_N_FFT // 2) * SAMPLE_RATE / _N_FFT)
    left, center, right = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    up = (bins - left) / (center - left)
    down = (right - bins) / (right - center)
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


def _sentence_ends(pieces: list[str], at: np.ndarray) -> tuple[float, ...]:
    """Thời điểm các dấu hết câu còn chữ theo sau. "3.5", "U.S.A" không phải hết câu."""
    ends = []
    for piece, after, second in zip(pieces, pieces[1:], at, strict=False):
        if piece[-1:] in _WIDE_END or (piece[-1:] in _END and after[:1] == "\u2581"):
            ends.append(float(second))
    return tuple(ends)


def _download(url: str, dest: Path, progress: Callable[[int, int], None] | None) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "DichTat"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while block := resp.read(_CHUNK):
            out.write(block)
            done += len(block)
            if progress is not None:
                progress(done, total)


def install_model(
    target: Path,
    url: str = MODEL_URL,
    fetch: Callable[[str, Path, Callable[[int, int], None] | None], None] = _download,
) -> None:
    """Tải gói model, lấy đúng hai tệp cần dùng, kiểm mã rồi mới đặt vào `target`.

    Tệp tạm nằm cạnh `target` (cùng ổ với dữ liệu app, không dùng thư mục Temp trên ổ C).
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.parent / (target.name + ".tai-ve")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    archive = work / "goi.tar.bz2"
    last = [-1]

    def progress(done: int, total: int) -> None:
        pct = done * 100 // total if total else -1
        if pct >= last[0] + 10:
            last[0] = pct
            log.info("Tải model SenseVoice: %d%% (%d MB)", pct, done >> 20)

    try:
        fetch(url, archive, progress)
        found: set[str] = set()
        with tarfile.open(archive, "r:bz2") as tar:
            for member in tar:
                name = Path(member.name).name
                if name not in FILES or not member.isfile() or name in found:
                    continue
                src = tar.extractfile(member)
                if src is None:
                    continue
                with src, (work / name).open("wb") as out:
                    shutil.copyfileobj(src, out, _CHUNK)
                found.add(name)
        missing = sorted(set(FILES) - found)
        if missing:
            raise SttError(f"Gói model SenseVoice thiếu tệp: {', '.join(missing)}")
        for name, digest in FILES.items():
            if _sha256(work / name) != digest:
                raise SttError(f"Tệp {name} của model SenseVoice bị hỏng (sai mã kiểm tra)")
        archive.unlink()
        shutil.rmtree(target, ignore_errors=True)
        work.rename(target)
    except SttError:
        raise
    except (OSError, tarfile.TarError, EOFError) as e:
        raise SttError(f"Không tải được model SenseVoice: {e}") from e
    finally:
        shutil.rmtree(work, ignore_errors=True)


class SenseVoiceEngine:
    """Bộ nhận giọng SenseVoice. Mỗi câu một lượt (đã nhanh, không cần gộp câu như Whisper)."""

    filter_limits = SENSEVOICE_LIMITS
    languages = LANGUAGES
    auto_min_s = 1.5  # câu từ chừng này giây tự nhận tiếng đúng 397/397 (FLEURS, 25/12)

    def __init__(
        self,
        threads: int | None = None,
        download_root: Path | None = None,
        fetch: Callable[[str, Path, Callable[[int, int], None] | None], None] | None = None,
    ) -> None:
        self.name = MODEL_NAME
        self.model_name = MODEL_NAME
        self._threads = threads or default_threads()
        self._dir = (download_root or models_dir()) / PACKAGE
        self._fetch = fetch or _download
        self._lock = threading.Lock()
        self._sess = None
        self._tokens: dict[int, str] = {}
        self._lang_ids: dict[str, int] = {}
        self._mel = _mel_banks()
        self._window = np.hamming(_WIN).astype(np.float32)
        self._korean = KoreanReader(self._threads)
        self._english = EnglishReader(self._threads)

    def is_downloaded(self) -> bool:
        return all((self._dir / name).is_file() for name in FILES)

    def load(self) -> None:
        """Nạp model (tải về nếu chưa có). Chậm lần đầu, nên gọi ở luồng nền."""
        with self._lock:
            if self._sess is not None:
                return
            if not self.is_downloaded():
                log.info("Chưa có model SenseVoice: tải từ %s", MODEL_URL)
                install_model(self._dir, fetch=self._fetch)
            try:
                import onnxruntime as ort
            except ImportError as e:
                raise SttError("Thiếu onnxruntime: cài lại bản đầy đủ của app.") from e
            try:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self._threads
                opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(
                    str(self._dir / "model.int8.onnx"), opts, providers=["CPUExecutionProvider"]
                )
                meta = sess.get_modelmeta().custom_metadata_map
                self._shift = np.array(meta["neg_mean"].split(","), dtype=np.float32)
                self._scale = np.array(meta["inv_stddev"].split(","), dtype=np.float32)
                self._lfr_m = int(meta["lfr_window_size"])
                self._lfr_n = int(meta["lfr_window_shift"])
                self._itn = int(meta.get("with_itn", "1"))
                self._lang_ids = {k[5:]: int(v) for k, v in meta.items() if k.startswith("lang_")}
                tokens: dict[int, str] = {}
                text = (self._dir / "tokens.txt").read_text(encoding="utf-8")
                for line in text.splitlines():
                    token, _, index = line.rpartition(" ")
                    if index.isdigit():
                        tokens[int(index)] = token
            except Exception as e:  # noqa: BLE001 - tệp hỏng, thiếu khoá trong metadata
                raise SttError(f"Không nạp được model SenseVoice: {e}") from e
            if "auto" not in self._lang_ids:
                raise SttError("Model SenseVoice không đúng bản (thiếu nhãn ngôn ngữ)")
            self._tokens = tokens
            self._sess = sess
            log.info("Đã nạp SenseVoice (%d luồng)", self._threads)

    def _features(self, audio: np.ndarray) -> np.ndarray:
        x = audio.astype(np.float32) * 32768.0
        if x.size < _WIN:
            x = np.pad(x, (0, _WIN - x.size))
        frames = np.lib.stride_tricks.sliding_window_view(x, _WIN)[::_HOP]
        frames = frames - frames.mean(axis=1, keepdims=True)
        prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        frames = (frames - 0.97 * prev) * self._window
        power = np.abs(np.fft.rfft(frames, _N_FFT, axis=1))[:, : _N_FFT // 2] ** 2
        fbank = np.log(np.maximum(power @ self._mel.T, np.finfo(np.float32).eps))
        # Ghép m khung liền nhau, bước n (đầu và cuối lặp lại khung biên).
        m, n = self._lfr_m, self._lfr_n
        total = -(-len(fbank) // n)
        index = np.arange(total)[:, None] * n + np.arange(m) - (m - 1) // 2
        stacked = fbank[np.clip(index, 0, len(fbank) - 1)].reshape(total, -1)
        return ((stacked + self._shift) * self._scale).astype(np.float32)

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration = audio.size / SAMPLE_RATE
        if audio.size == 0:
            return Transcript("", None, 1.0, 0.0, 0.0)
        self.load()
        assert self._sess is not None
        if language is not None and language not in self._lang_ids:
            log.debug("SenseVoice không biết tiếng '%s': để tự nhận", language)
            language = None
        feats = self._features(audio)[None]

        def one(v: int) -> np.ndarray:
            return np.array([v], dtype=np.int32)

        try:
            logits = self._sess.run(
                None,
                {
                    "x": feats,
                    "x_length": one(feats.shape[1]),
                    "language": one(self._lang_ids[language or "auto"]),
                    "text_norm": one(self._itn),
                },
            )[0][0]
        except Exception as e:  # noqa: BLE001 - lỗi onnxruntime (hết bộ nhớ...)
            raise SttError(f"SenseVoice lỗi: {e}") from e
        ids = logits.argmax(axis=1)
        # 4 vị trí đầu là nhãn: ngôn ngữ, cảm xúc, sự kiện, kiểu chữ.
        tags = [self._tokens.get(int(i), "").strip("<|>") for i in ids[:4]]
        body, rows = ids[4:], logits[4:]
        keep = np.flatnonzero((body != 0) & (body != np.concatenate([[-1], body[:-1]])))
        pieces = [self._tokens.get(int(i), "") for i in body[keep]]
        text = "".join(pieces)
        text = text.replace("\u2581", " ").strip()
        logprob = 0.0
        if keep.size:
            r = rows[keep]
            top = r.max(axis=1, keepdims=True)
            logprob = float(np.mean(-np.log(np.exp(r - top).sum(axis=1))))
        lang_tag = tags[0] if tags else ""
        detected = lang_tag if lang_tag in LANGUAGES else None
        if language is not None:
            lang_prob = 1.0
        elif detected is not None:
            row = logits[0] - logits[0].max()
            lang_prob = float(np.exp(row[ids[0]]) / np.exp(row).sum())
        else:
            lang_prob = 0.0
        no_speech = 1.0 if lang_tag == "nospeech" or not text else 0.0
        return Transcript(
            text=text,
            language=language or detected,
            no_speech_prob=no_speech,
            avg_logprob=logprob,
            duration_s=duration,
            language_prob=lang_prob,
            sentence_ends=_sentence_ends(pieces, keep * self._lfr_n * _HOP / SAMPLE_RATE),
        )

    def refine(self, heard: Transcript, audio: np.ndarray) -> Transcript:
        """Câu đã nói xong: đọc lại bằng model riêng của tiếng Hàn, tiếng Anh (sai ít hơn, nhất là
        lẫn nhạc). Độ dài lệch hẳn nhau là một bên nghe hụt hay bịa thêm: giữ câu SenseVoice."""
        readers = {"ko": self._korean, "en": self._english}
        if heard.language not in readers or heard.avg_logprob < SENSEVOICE_LIMITS.drop_below:
            return heard
        if heard.language == "ko" and (
            is_sure_reply(heard.text, heard.avg_logprob) and len(normalize(heard.text)) == 1
        ):
            return heard  # "네.", "왜?" đã nghe chắc
        text = readers[heard.language].read(np.asarray(audio, np.float32).reshape(-1))
        if text == "" and heard.language == "en" and len(heard.text.split()) <= NOISE_WORDS:
            return replace(heard, text="")  # tiếng động mà SenseVoice bịa thành "Yeah."
        old, new = (sum(ch.isalnum() for ch in t) for t in (heard.text, text or ""))
        if not text or not old / 2 <= new <= max(2 * old, old + 8):
            return heard
        return replace(heard, text=text)
