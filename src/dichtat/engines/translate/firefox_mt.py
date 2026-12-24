"""Bản dịch nháp tức thì bằng model dịch của Firefox, chạy trên CPU bằng numpy.

Vì sao có bộ này: đọc truyện trên web với Ollama (gemma4:e2b) trên laptop mất 10-17 giây mỗi khối
chữ, cuộn trang đều thì gần như không thấy bản dịch (đo 24/12). Model này dịch một câu thoại trong
30-60 ms, câu văn dài 100-230 ms, không cần mạng hay card đồ họa. Bản nháp hiện ngay, rồi bản dịch
có ngữ cảnh (Gemini/Ollama) thay vào đúng khung đó khi trang đứng yên. Bản nháp dịch sát chữ, không
biết xưng hô hay tên trong hồ sơ, nên không ghi vào bộ nhớ dịch.

- Model: Mozilla Firefox Translations (mozilla/translations), Anh sang Việt "base-memory",
  giấy phép MPL-2.0. Tải lần đầu dùng (~32 MB nén ~25 MB) từ kho công khai của Mozilla, lưu ở
  thư mục dữ liệu của app. Danh sách model:
  https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/db/models.json
- Phần chạy model (Marian, bộ giải mã SSRU) viết bằng numpy trong dự án này. Cách đọc tệp model và
  thứ tự các phép tính theo xxnuo/MTranServer (Apache-2.0), src/converter/release.ts và graph.ts.
- Cần thêm gói sentencepiece (Apache-2.0) để tách từ.
- Trung (giản thể), Nhật, Hàn: dịch qua tiếng Anh bằng model "base-memory" xx-en của Mozilla
  (~44 MB mỗi hướng, cùng giấy phép), rồi Anh sang Việt. Container 24/12: 300-450 ms một câu cả
  hai bước; giữ đúng ý câu thoại, nhưng tên riêng và từ như 마왕 (ma vương) rơi nghĩa ("Nhà vua").
  Chữ Trung phồn thể đọc sai nghĩa nên không dùng.
"""

from __future__ import annotations

import gzip
import hashlib
import logging
import re
import shutil
import struct
import threading
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from dichtat.core.chunks import split_sentences
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError

log = logging.getLogger(__name__)

MODEL_NAME = "firefox-en-vi"
# Tiếng nguồn có bản nháp: tiếng Anh dịch thẳng, các tiếng khác qua tiếng Anh (PIVOTS).
SOURCE_LANGS = ("en", "zh", "ja", "ko")
_STORE = "https://storage.googleapis.com/moz-fx-translations-data--303e-prod-translations-data/"
BASE_URL = _STORE + "models/en-vi/test_prompsit_Ep8JhBQ3QRizDT91JVy8KQ/exported/"
# Tệp cần dùng và mã SHA256 sau khi giải nén. Mã của model lấy từ models.json của Mozilla, mã của
# từ vựng đo từ bản tải về ngày 24/12/2026. Khác là tệp hỏng hoặc bị thay: xoá, báo lỗi, không chạy.
FILES = {
    "model.envi.intgemm.alphas.bin": (
        "04fa6044593a404c2aa02b3096f203880852df6f8f41e5eb966ed9f2b4366737"
    ),
    "vocab.envi.spm": "76daa9a49e393e50c865c889290e4dc36e9453e5e1ec9df7b9f3bc39ea782537",
}
# Model xx-en: (địa chỉ thư mục, tệp và mã SHA256). Mã model lấy từ models.json của Mozilla, mã
# từ vựng đo từ bản tải về ngày 24/12/2026.
PIVOTS: dict[str, tuple[str, dict[str, str]]] = {
    "zh": (
        _STORE + "models/zh-en/cjk_retrain_base-memory_cNY_yaJCStGwnTeXgW8A5w/exported/",
        {
            "model.zhen.intgemm.alphas.bin": (
                "5cd149601802fc8a18124a1c1306144dbbedc058630c4ddb2d53aa76fa9c7c06"
            ),
            "vocab.zhen.spm": "dff594318ab7d8b7b60b844ab98ebe6b932ae8045fab15235404c787715965b3",
        },
    ),
    "ja": (
        _STORE + "models/ja-en/cjk_retrain_base-memory_NLRJLD_pQFyrvgKtbie2nA/exported/",
        {
            "model.jaen.intgemm.alphas.bin": (
                "3a603e20bfe1be86071913f9e23ab5129075bc0a8490151020ac4821e4f17302"
            ),
            "vocab.jaen.spm": "5cb217758bae05877bb3f0c2f612e4e7c1e4cb03c10db11f4a47098d7ae62919",
        },
    ),
    "ko": (
        _STORE + "models/ko-en/cjk_retrain_base-memory_QgYNtG3BTzKBFSV1wl06Pg/exported/",
        {
            "model.koen.intgemm.alphas.bin": (
                "7cb30cbc0a86e242084756445268a2346136771c92b884d9b4ebb077f67d5507"
            ),
            "vocab.koen.spm": "1c72b740ab793cdc3a8f16913dd6b4e806c77421077dd2d85edeb7be38418598",
        },
    ),
}
_CHUNK = 1 << 20
MAX_TOKENS = 255  # câu dài hơn bị cắt (model học trên câu tới chừng đó)


def model_dir(name: str = MODEL_NAME) -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models" / name


def pivot_name(source: str) -> str:
    return f"firefox-{source}-en"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _download_gz(url: str, dest: Path) -> None:
    """Tải tệp .gz và giải nén thẳng vào dest."""
    req = urllib.request.Request(url, headers={"User-Agent": "DichTat"})
    with (
        urllib.request.urlopen(req, timeout=60) as resp,
        gzip.GzipFile(fileobj=resp) as src,
        dest.open("wb") as out,
    ):
        shutil.copyfileobj(src, out, _CHUNK)


def install_model(
    target: Path,
    base_url: str = BASE_URL,
    fetch: Callable[[str, Path], None] = _download_gz,
    files: dict[str, str] | None = None,
) -> None:
    """Tải hai tệp model, kiểm mã rồi mới đặt vào `target`. Tệp tạm nằm cạnh `target` (cùng ổ với
    dữ liệu app, không dùng thư mục Temp trên ổ C). `files` mặc định là model Anh sang Việt."""
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.parent / (target.name + ".tai-ve")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        for name, digest in (files or FILES).items():
            fetch(base_url + name + ".gz", work / name)
            if _sha256(work / name) != digest:
                raise TranslationError(f"Tệp {name} của model dịch nhanh bị hỏng (sai mã kiểm tra)")
        shutil.rmtree(target, ignore_errors=True)
        work.rename(target)
    except TranslationError:
        raise
    except (OSError, EOFError, gzip.BadGzipFile) as e:
        raise TranslationError(f"Không tải được model dịch nhanh: {e}") from e
    finally:
        shutil.rmtree(work, ignore_errors=True)


_FLOAT32, _INTGEMM8, _CHAR = 0x404, 0x4101, 0x101


def _read_model(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    data = path.read_bytes()
    version, count = struct.unpack_from("<QQ", data, 0)
    if version != 1 or count > (len(data) - 16) // 32:
        raise ValueError("Tệp model Marian không hợp lệ")
    pos = 16
    heads = [struct.unpack_from("<QQQQ", data, pos + 32 * i) for i in range(count)]
    pos += 32 * count
    names, shapes = [], []
    for name_len, *_ in heads:
        names.append(data[pos : pos + name_len - 1].decode())
        pos += name_len
    for _, _, rank, _ in heads:
        shapes.append(struct.unpack_from(f"<{rank}i", data, pos))
        pos += 4 * rank
    pos += 8 + struct.unpack_from("<Q", data, pos)[0]
    weights: dict[str, np.ndarray] = {}
    config: dict[str, str] = {}
    for (_, kind, _, size), name, shape in zip(heads, names, shapes, strict=True):
        n = int(np.prod(shape))
        if pos + size > len(data):
            raise ValueError("Tệp model Marian bị cụt")
        if name == "special:model.yml" and kind == _CHAR:
            text = data[pos : pos + n].decode("utf-8", "replace").rstrip("\0")
            config = dict(re.findall(r"^([\w-]+): *(\S+) *$", text, re.M))
        elif kind == _FLOAT32:
            weights[name] = np.frombuffer(data, "<f4", n, pos).reshape(shape).copy()
        elif kind == _INTGEMM8:
            scale = struct.unpack_from("<f", data, pos + n)[0]
            value = np.frombuffer(data, np.int8, n, pos).astype(np.float32) / scale
            # Ma trận nhân được lưu đã chuyển vị, riêng bảng nhúng thì không.
            weights[name] = (
                value.reshape(shape) if "Wemb" in name else value.reshape(shape[::-1]).T.copy()
            )
        else:
            raise ValueError(f"Kiểu dữ liệu chưa hỗ trợ: {kind:#x} ({name})")
        pos += size
    if config.get("dec-cell") != "ssru" or not weights:
        raise ValueError("Chỉ hỗ trợ model Marian có bộ giải mã SSRU")
    return weights, config


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


class MarianModel:
    def __init__(self, model_dir: str | Path) -> None:
        import sentencepiece as spm

        root = Path(model_dir)
        self._w, cfg = _read_model(next(root.glob("model.*.bin")))
        self._sp = spm.SentencePieceProcessor(model_file=str(next(root.glob("*.spm"))))
        self._eos = self._sp.eos_id()
        self._dim, self._heads = int(cfg["dim-emb"]), int(cfg["transformer-heads"])
        self._enc, self._dec = int(cfg["enc-depth"]), int(cfg["dec-depth"])
        self._ffn_depth = int(cfg["transformer-ffn-depth"])
        w = self._w
        self._tgt = w["Wemb"] if "Wemb" in w else w["decoder_Wemb"]
        self._src = w.get("encoder_Wemb", self._tgt)
        self._out_t = self._tgt.T.copy()
        self._out_b = w["decoder_ff_logit_out_b"].reshape(-1).copy()
        self._out_b[1] = -np.inf  # không cho ra <unk>
        half = self._dim // 2
        self._freq = 1e-4 ** (np.arange(half, dtype=np.float32) / (half - 1))

    # ----- các lớp -----
    def _linear(self, x: np.ndarray, w: str, b: str) -> np.ndarray:
        return x @ self._w[w] + self._w[b]

    def _norm(self, x: np.ndarray, name: str) -> np.ndarray:
        x = x - x.mean(axis=-1, keepdims=True)
        x /= np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-6)
        return x * self._w[name + "_scale"] + self._w[name + "_bias"]

    def _split(self, x: np.ndarray) -> np.ndarray:
        b, t, _ = x.shape
        return x.reshape(b, t, self._heads, -1).transpose(0, 2, 1, 3)

    def _keys(self, x: np.ndarray, p: str) -> tuple[np.ndarray, np.ndarray]:
        k = self._split(self._linear(x, p + "_Wk", p + "_bk"))
        v = self._split(self._linear(x, p + "_Wv", p + "_bv"))
        return k.transpose(0, 1, 3, 2), v

    def _attend(self, x, p, k, v, mask):  # noqa: ANN001
        q = self._split(self._linear(x, p + "_Wq", p + "_bq"))
        scores = q @ k / np.sqrt(np.float32(self._dim / self._heads)) + mask
        y = (_softmax(scores) @ v).transpose(0, 2, 1, 3).reshape(x.shape)
        return self._norm(self._linear(y, p + "_Wo", p + "_bo") + x, p + "_Wo_ln")

    def _ffn(self, x: np.ndarray, p: str) -> np.ndarray:
        y = x
        for i in range(1, self._ffn_depth + 1):
            y = self._linear(y, f"{p}_W{i}", f"{p}_b{i}")
            if i < self._ffn_depth:
                y = np.maximum(y, 0.0)
        return self._norm(y + x, p + "_ffn_ln")

    def _position(self, x: np.ndarray, first: int) -> np.ndarray:
        angle = np.arange(first, first + x.shape[1], dtype=np.float32)[:, None] * self._freq
        return x * np.sqrt(np.float32(self._dim)) + np.hstack([np.sin(angle), np.cos(angle)])

    # ----- dịch -----
    def _greedy(self, batch: list[list[int]]) -> list[list[int]]:
        longest = max(map(len, batch))
        ids = np.full((len(batch), longest), self._eos)
        mask = np.full((len(batch), 1, 1, longest), -1e9, dtype=np.float32)
        for i, row in enumerate(batch):
            ids[i, : len(row)] = row
            mask[i, ..., : len(row)] = 0.0
        x = self._position(self._src[ids], 0)
        for i in range(1, self._enc + 1):
            p = f"encoder_l{i}"
            x = self._attend(x, p + "_self", *self._keys(x, p + "_self"), mask)
            x = self._ffn(x, p + "_ffn")
        layers = range(1, self._dec + 1)
        memory = [self._keys(x, f"decoder_l{i}_context") for i in layers]
        cells = [np.zeros((len(batch), 1, self._dim), np.float32) for _ in layers]
        y = np.zeros((len(batch), 1, self._dim), np.float32)
        out: list[list[int]] = [[] for _ in batch]
        rows = np.arange(len(batch))  # câu chưa xong; câu xong thì rút khỏi lô
        for step in range(3 * longest):
            x = self._position(y, step)
            for i in layers:
                p = f"decoder_l{i}"
                gate = 1.0 / (1.0 + np.exp(-self._linear(x, p + "_rnn_Wf", p + "_rnn_bf")))
                cell = gate * cells[i - 1] + (1.0 - gate) * (x @ self._w[p + "_rnn_W"])
                cells[i - 1] = cell
                x = self._norm(np.maximum(cell, 0.0) + x, p + "_rnn_ffn_ln")
                x = self._attend(x, p + "_context", *memory[i - 1], mask)
                x = self._ffn(x, p + "_ffn")
            tokens = (x[:, 0] @ self._out_t + self._out_b).argmax(axis=1)
            alive = tokens != self._eos
            for row, token in zip(rows[alive], tokens[alive], strict=True):
                out[row].append(int(token))
            if not alive.any():
                break
            if not alive.all():
                rows, mask, tokens = rows[alive], mask[alive], tokens[alive]
                cells = [c[alive] for c in cells]
                memory = [(k[alive], v[alive]) for k, v in memory]
            y = self._tgt[tokens][:, None]
        return out

    def translate(self, texts: Sequence[str], batch_size: int = 16) -> list[str]:
        """Dịch từng đoạn. Đoạn nhiều câu được tách câu rồi ghép lại."""
        jobs: list[tuple[int, list[int]]] = []
        for i, text in enumerate(texts):
            for sentence in split_sentences(" ".join(text.split())):
                jobs.append((i, self._sp.encode(sentence)[:255] + [self._eos]))
        done: list[str] = [""] * len(jobs)
        order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][1]))
        for a in range(0, len(order), batch_size):
            part = order[a : a + batch_size]
            for j, ids in zip(part, self._greedy([jobs[j][1] for j in part]), strict=True):
                done[j] = self._sp.decode(ids).strip()
        parts: list[list[str]] = [[] for _ in texts]
        for (i, _), sentence in zip(jobs, done, strict=True):
            parts[i].append(sentence)
        return [" ".join(p) for p in parts]


class FirefoxDraftTranslator:
    """Bộ dịch nháp (giao diện base.Translator). Nạp model lần đầu dùng, tự tải nếu chưa có.

    last_cacheable = False: TranslationService không ghi bản nháp vào bộ nhớ dịch hay lịch sử.
    Dùng từ một luồng (luồng dịch nháp của bộ quét); khoá chỉ để nạp model một lần.
    """

    last_cacheable = False

    def __init__(
        self,
        root: Path | None = None,
        download: bool = True,
        installer: Callable[[Path], None] = install_model,
        source: str = "en",
        pivot_root: Path | None = None,
        pivot_installer: Callable[[Path], None] | None = None,
    ) -> None:
        if source != "en" and source not in PIVOTS:
            raise ValueError(f"Chưa có model dịch nhanh cho tiếng '{source}'")
        self._root = root or model_dir()
        self._download = download
        self._installer = installer
        self._source = source
        self._model: MarianModel | None = None
        self._pivot_model: MarianModel | None = None
        self._pivot_root: Path | None = None
        self._pivot_installer = pivot_installer
        if source != "en":
            self._pivot_root = pivot_root or model_dir(pivot_name(source))
            url, files = PIVOTS[source]
            self._pivot_installer = pivot_installer or (
                lambda target: install_model(target, base_url=url, files=files)
            )
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return MODEL_NAME if self._source == "en" else f"firefox-{self._source}-en-vi"

    def is_downloaded(self) -> bool:
        if not all((self._root / name).is_file() for name in FILES):
            return False
        if self._pivot_root is None:
            return True
        return all((self._pivot_root / n).is_file() for n in PIVOTS[self._source][1])

    def _ensure(self, root: Path, files: dict[str, str], installer, label: str) -> MarianModel:  # noqa: ANN001
        if not all((root / name).is_file() for name in files):
            if not self._download:
                raise TranslationError("Chưa tải model dịch nhanh", fatal=True)
            log.info("Tải model dịch nhanh (Firefox, %s) lần đầu", label)
            installer(root)
        try:
            return MarianModel(root)
        except (OSError, ValueError, KeyError, StopIteration) as e:
            raise TranslationError(f"Không nạp được model dịch nhanh: {e}", fatal=True) from e

    def load(self) -> MarianModel:
        with self._lock:
            if self._model is None:
                self._model = self._ensure(
                    self._root, FILES, self._installer, "Anh sang Việt, ~32 MB"
                )
                log.info("Đã nạp model dịch nhanh %s", MODEL_NAME)
            return self._model

    def load_pivot(self) -> MarianModel | None:
        """Model dịch sang tiếng Anh cho tiếng nguồn không phải Anh (None với tiếng Anh)."""
        if self._pivot_root is None or self._pivot_installer is None:
            return None
        with self._lock:
            if self._pivot_model is None:
                self._pivot_model = self._ensure(
                    self._pivot_root,
                    PIVOTS[self._source][1],
                    self._pivot_installer,
                    f"{self._source} sang Anh, ~44 MB",
                )
                log.info("Đã nạp model dịch nhanh %s", pivot_name(self._source))
            return self._pivot_model

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:  # noqa: ARG002
        if not segments:
            return {}
        texts = [s.text for s in segments]
        pivot = self.load_pivot()
        if pivot is not None:  # Trung/Nhật/Hàn: sang tiếng Anh trước
            texts = pivot.translate(texts)
        model = self.load()
        keep = [i for i, t in enumerate(texts) if t.strip()]
        out = [""] * len(texts)
        for i, text in zip(
            keep, model.translate([texts[i] for i in keep]) if keep else [], strict=True
        ):
            out[i] = text
        return {s.region_id: t for s, t in zip(segments, out, strict=True) if t.strip()}
