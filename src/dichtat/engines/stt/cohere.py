"""Nhận giọng bằng Cohere Transcribe 2 Nano (chạy trên máy bằng onnxruntime, miễn phí).

Vì sao có thêm bộ này: trên 85 câu giọng người thật (FLEURS), tiếng Nhật, Hàn, Anh sai chỉ bằng
khoảng một nửa SenseVoice, kể cả khi có nhạc nền to hơn giọng. Đổi lại nặng hơn: 482 MB trên đĩa
và chậm hơn chừng hai lần (vẫn nhanh hơn nhiều lần thời gian thực).

- Biết 14 tiếng: Ả Rập, Đức, Hy Lạp, Anh, Tây Ban Nha, Pháp, Ý, Nhật, Hàn, Hà Lan, Ba Lan,
  Bồ Đào Nha, Việt, Trung. Tự nhận tiếng được, nhưng model không trả về tên tiếng: hàm
  `guess_language` đoán theo bộ chữ. Câu dưới 4 giây nên chỉ rõ tiếng (tác giả khuyên vậy).
- Model: CohereLabs/cohere-transcribe-2.0-nano (Cohere, Apache-2.0, 12/2026). Bản ONNX 4-bit do
  whisperian chuyển, melser đăng lại dạng tệp rời. Giữ LICENSE và NOTICE.md cạnh model.
- Phần tính đặc trưng (log-mel 128 dải) viết bằng numpy theo FORMAT.md của bản ONNX. Không cần
  thêm gói nào: onnxruntime đã có sẵn trong app, bảng chữ đọc thẳng từ tokenizer.json.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

from dichtat.engines.stt.base import FilterLimits, SttError, Transcript

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MODEL_NAME = "cohere-nano"
PACKAGE = "cohere-transcribe-2.0-nano-onnx"
# Khoá đúng một bản (mã commit), không theo nhánh main: tệp không đổi sau lưng app.
REVISION = "8b08c53298bcb9277bd25bdc16f86126a27a9449"
MODEL_URL = f"https://huggingface.co/melser/{PACKAGE}/resolve/{REVISION}/"
# SHA256 đo từ bản tải về ngày 25/12/2026, trùng SHA256SUMS của kho.
FILES = {
    "encoder/model.onnx": "843be8dcae072d316b6f6bbe3fe2f11ecf5c61db4d467d23479d3a155478d364",
    "encoder/model.onnx.data": "8447360f0ff3d0996b83f4864ff0e4a01649c5e06225a7fa4a8b222d72f22870",
    "cache_init/model.onnx": "32736cb129c7929aa5b2e37ae864981eff86832c7e66c1f39ed1c873d48e0f15",
    "cache_init/model.onnx.data": "d9b3bc0ec71c2166733d0c6bf0bd11cdbf305ea2d50c0f1c997e2ae6b8d1a438",  # noqa: E501
    "decoder/model.onnx": "217598cecc5bd27cfea934d73c6985d8e603d95500629db2e4116bbcd30f8ca4",
    "decoder/model.onnx.data": "d920308c540eda9bbd5b704ceb0abfc4bc89c8621c86903418baf24c3a786369",
    "frontend.f32": "9146ac7cbdcc9daa9d28e4ef7ee9959b44a6990a30e8af2698ead4ab49176f9f",
    "manifest.json": "fe3f063d2258a27134566fab12b2c003671ca0dec66fd292781956a0c2a1b14e",
    "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
    "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "NOTICE.md": "f759d935a336aaeb73ca8740ea49fb9dc3b06b91d5a3a3c09d21371f2f05a4fe",
}
LANGUAGES = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
COHERE_LIMITS = FilterLimits(
    max_no_speech=0.5,
    min_avg_logprob=-0.6,
    drop_below=-1.0,
    suspect_no_speech=0.3,
    suspect_logprob=-0.5,
    min_letters=2,
)

_N_FFT, _WIN, _HOP, _MELS = 512, 400, 160, 128
_LAYERS, _HEADS, _HEAD_DIM = 4, 4, 128
_MAX_S = 34.0  # model chỉ nghe được tối đa 35 giây một lượt
_TOKENS_PER_S = 14  # người nói nhanh nhất chừng 10 mẩu/giây; quá mức này là model lặp vô tận
_CHUNK = 1 << 20
_BYTE = re.compile(r"<0x([0-9A-Fa-f]{2})>")
_VIET = re.compile(r"[ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)
# Chỉ lấy từ hay gặp mà tiếng Tây Ban Nha, Pháp, Đức, Ý... không có (bỏ "a", "no", "me", "as").
_ENGLISH = frozenset(
    "the and is are were be been to of on it that this these you i we he she they my your his her "
    "their our its not do does did have has had with for from but what who when where which how "
    "yes can could will would should just all there here most some many more other however than "
    "about into out up down by at or if then now know think want get go let".split()
)


def guess_language(text: str) -> str | None:
    """Đoán tiếng theo bộ chữ. Chữ Latin không phải Việt hay Anh: None (không đoán bừa)."""
    if re.search(r"[\uac00-\ud7a3]", text):
        return "ko"
    if re.search(r"[\u3041-\u30fa]", text):
        return "ja"
    if re.search(r"[\u4e00-\u9fff]", text):
        return "zh"
    if re.search(r"[\u0600-\u06ff]", text):
        return "ar"
    if re.search(r"[\u0370-\u03ff]", text):
        return "el"
    if _VIET.search(text):
        return "vi"
    words = re.findall(r"[a-z]+", text.lower())
    hits = sum(w in _ENGLISH for w in words)
    if text.isascii() and words and hits * 6 >= len(words):
        return "en"
    return None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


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
    fetch: Callable[[str, Path, Callable[[int, int], None] | None], None] = _download,
) -> None:
    """Tải từng tệp vào `target`, kiểm mã rồi mới đổi sang tên thật. Đứt mạng giữa chừng thì
    lần sau chỉ tải tiếp các tệp còn thiếu."""
    try:
        for name, digest in FILES.items():
            dest = target / name
            if dest.is_file() and _sha256(dest) == digest:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = dest.with_name(dest.name + ".tai-ve")
            last = [-1]

            def progress(done: int, total: int, name: str = name, last: list[int] = last) -> None:
                pct = done * 100 // total if total else -1
                if pct >= last[0] + 10:
                    last[0] = pct
                    log.info("Tải model Cohere, %s: %d%% (%d MB)", name, pct, done >> 20)

            try:
                fetch(MODEL_URL + name, part, progress)
                if _sha256(part) != digest:
                    raise SttError(f"Tệp {name} của model Cohere bị hỏng (sai mã kiểm tra)")
                part.replace(dest)
            finally:
                part.unlink(missing_ok=True)
    except OSError as e:
        raise SttError(f"Không tải được model Cohere: {e}") from e


class CohereEngine:
    """Bộ nhận giọng Cohere Transcribe 2 Nano. Mỗi câu một lượt."""

    filter_limits = COHERE_LIMITS
    languages = LANGUAGES

    def __init__(
        self,
        threads: int | None = None,
        download_root: Path | None = None,
        fetch: Callable[[str, Path, Callable[[int, int], None] | None], None] | None = None,
    ) -> None:
        if threads is None:
            from dichtat.engines.stt.whisper import default_threads

            threads = default_threads()
        if download_root is None:
            from dichtat.config import data_dir

            download_root = data_dir() / "models"
        self.name = MODEL_NAME
        self.model_name = MODEL_NAME
        self._threads = threads
        self._dir = download_root / PACKAGE
        self._fetch = fetch or _download
        self._lock = threading.Lock()
        self._enc = self._cache = self._dec = None

    def is_downloaded(self) -> bool:
        return all((self._dir / name).is_file() for name in FILES)

    def load(self) -> None:
        """Nạp model (tải về nếu chưa có). Chậm lần đầu, nên gọi ở luồng nền."""
        with self._lock:
            if self._dec is not None:
                return
            if not self.is_downloaded():
                log.info("Chưa có model Cohere: tải từ %s", MODEL_URL)
                install_model(self._dir, fetch=self._fetch)
            try:
                import onnxruntime as ort
            except ImportError as e:
                raise SttError("Thiếu onnxruntime: cài lại bản đầy đủ của app.") from e
            try:
                manifest = json.loads((self._dir / "manifest.json").read_text(encoding="utf-8"))
                self._prompts = {k: v["verbatim"] for k, v in manifest["prompts"].items()}
                self._eos = int(manifest["eos_token_id"])
                tok = json.loads((self._dir / "tokenizer.json").read_text(encoding="utf-8"))
                self._tokens = {i: t for t, i in tok["model"]["vocab"].items()}
                self._special = {t["id"] for t in tok["added_tokens"] if t["special"]}
                table = np.fromfile(self._dir / "frontend.f32", dtype="<f4")
                self._window = table[:_WIN]
                self._mel = table[_WIN:].reshape(_MELS, _N_FFT // 2 + 1)
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self._threads
                opts.inter_op_num_threads = 1

                def open_graph(name: str):
                    path = str(self._dir / name / "model.onnx")
                    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

                enc, cache, dec = map(open_graph, ("encoder", "cache_init", "decoder"))
            except Exception as e:  # noqa: BLE001 - tệp hỏng, thiếu khoá trong manifest
                raise SttError(f"Không nạp được model Cohere: {e}") from e
            self._enc, self._cache, self._dec = enc, cache, dec
            log.info("Đã nạp Cohere Transcribe Nano (%d luồng)", self._threads)

    def _features(self, audio: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Log-mel 128 dải, chuẩn hoá theo từng dải trên chính câu đó."""
        x = np.concatenate([audio[:1], audio[1:] - 0.97 * audio[:-1]]).astype(np.float32)
        valid = len(x) // _HOP
        padded = np.pad(x, (_WIN // 2, _WIN // 2 + _HOP))
        frames = np.lib.stride_tricks.sliding_window_view(padded, _WIN)[::_HOP][:valid]
        # Đệm hai bên cho đủ 512 mẫu chỉ đổi pha, không đổi phổ công suất: để rfft tự đệm cuối.
        power = np.abs(np.fft.rfft(frames * self._window, _N_FFT, axis=1)) ** 2
        fbank = np.log(power.astype(np.float32) @ self._mel.T + 2.0**-24)
        fbank = (fbank - fbank.mean(axis=0)) / (fbank.std(axis=0, ddof=1) + 1e-5)
        feats = np.zeros((1, valid + 1, _MELS), dtype=np.float32)  # khung cuối là khung đệm
        feats[0, :valid] = fbank
        mask = np.ones((1, valid + 1), dtype=bool)
        mask[0, valid] = False
        return feats, mask

    def _text(self, ids: list[int]) -> str:
        """Ghép mẩu chữ; chữ hiếm model viết bằng từng byte UTF-8 (<0xE4>...)."""
        raw = bytearray()
        for i in ids:
            if i in self._special:
                continue
            piece = self._tokens.get(i, "")
            m = _BYTE.fullmatch(piece)
            raw += bytes([int(m[1], 16)]) if m else piece.encode("utf-8")
        return raw.decode("utf-8", errors="ignore").replace("\u2581", " ").strip()

    def _decode(self, feats: np.ndarray, mask: np.ndarray, language: str | None, limit: int):
        hidden, out_mask = self._enc.run(
            ["last_hidden_state", "output.attention_mask"],
            {"input_features": feats, "input.attention_mask": mask},
        )
        out_mask = out_mask.astype(np.int32)
        names = [o.name for o in self._cache.get_outputs()]
        cross = self._cache.run(
            names,
            {
                "encoder_outputs.last_hidden_state": hidden,
                "encoder_outputs.attention_mask": out_mask,
            },
        )
        feed = {"encoder_outputs.attention_mask": out_mask}
        feed.update(("input." + n, v) for n, v in zip(names, cross, strict=True))
        kept = [
            f"cache.self_attention_cache.layers.{layer}.{kind}"
            for layer in range(_LAYERS)
            for kind in ("keys", "values")
        ]
        empty = np.zeros((1, _HEADS, 0, _HEAD_DIM), dtype=np.float32)
        feed.update(("input." + n, empty) for n in kept)
        outputs = ["logits", *("output." + n for n in kept)]

        def step(token: int) -> np.ndarray:
            feed["decoder_input_ids"] = np.array([[token]], dtype=np.int64)
            logits, *cache = self._dec.run(outputs, feed)
            feed.update(("input." + n, v) for n, v in zip(kept, cache, strict=True))
            return logits[0, -1]

        for token in self._prompts[language or "auto"]:
            logits = step(token)
        ids: list[int] = []
        scores: list[float] = []
        while len(ids) < limit:
            best = int(logits.argmax())
            top = float(logits[best])
            scores.append(-float(np.log(np.exp(logits - top).sum())))
            if best == self._eos:
                break
            ids.append(best)
            logits = step(best)
        return ids, float(np.mean(scores)) if scores else 0.0

    def transcribe(self, audio: np.ndarray, language: str | None) -> Transcript:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        duration = audio.size / SAMPLE_RATE
        if audio.size < _HOP * 10:  # dưới 0,1 giây: không có gì để nghe
            return Transcript("", None, 1.0, 0.0, duration)
        self.load()
        if language is not None and language not in LANGUAGES:
            log.debug("Cohere không biết tiếng '%s': để tự nhận", language)
            language = None
        texts: list[str] = []
        scores: list[float] = []
        size = int(_MAX_S * SAMPLE_RATE)
        try:
            for start in range(0, audio.size, size):
                part = audio[start : start + size]
                if part.size < _HOP * 10:
                    break
                limit = 16 + int(part.size / SAMPLE_RATE * _TOKENS_PER_S)
                ids, score = self._decode(*self._features(part), language, limit)
                texts.append(self._text(ids))
                scores.append(score)
        except Exception as e:  # noqa: BLE001 - lỗi onnxruntime (hết bộ nhớ...)
            raise SttError(f"Cohere lỗi: {e}") from e
        text = " ".join(t for t in texts if t)
        guessed = guess_language(text) if text else None
        return Transcript(
            text=text,
            language=language or guessed,
            no_speech_prob=0.0 if text else 1.0,
            avg_logprob=min(scores),
            duration_s=duration,
            language_prob=1.0 if language else (0.8 if guessed else 0.0),
        )
