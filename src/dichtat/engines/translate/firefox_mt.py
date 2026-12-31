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

from dichtat.context.calling import as_child, from_child
from dichtat.core.chunks import split_sentences
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate import game_sense, keep_numbers
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.dates import plain_years, western_years
from dichtat.engines.translate.idioms_cjk import plain_source
from dichtat.engines.translate.idioms_en import plain_english
from dichtat.engines.translate.keep_names import STAND_INS, terms, translate_keeping
from dichtat.engines.translate.letter_case import calm, shout_back
from dichtat.engines.translate.marian_onnx import OnnxMarian, Packed, Weight
from dichtat.engines.translate.phrases import translate_with_phrases
from dichtat.engines.translate.pivot_calls import clear_calls, plain_calls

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
# Danh sách từ đích theo từ nguồn (lexical shortlist của Marian, Firefox cũng dùng): mỗi bước giải
# mã chỉ tính điểm cho vài nghìn từ thay vì cả 32.000 từ. Phép chiếu ra từ vựng chiếm ~60% thời
# gian dịch nháp (container 24/12), mà luồng nháp là nút thắt khi đọc web trên laptop (bận 86/92 s).
# Tiếng nguồn -> (thư mục tải, tên tệp, SHA256 đo khi tải 24/12). Thiếu tệp thì dịch không dùng nó.
SHORTLISTS: dict[str, tuple[str, str, str]] = {
    "en": (
        BASE_URL,
        "lex.50.50.envi.s2t.bin",
        "18116817fcd3d24dcdfd97cb57e9e60472800dae3b8a007f6f36d61d645f699c",
    ),
    "zh": (
        PIVOTS["zh"][0],
        "lex.50.50.zhen.s2t.bin",
        "8524dd4c93ffd7f0ae7be32f77a7c14fea7cdbbebe34ea6ad0ec368d5ddd8b13",
    ),
    "ja": (
        PIVOTS["ja"][0],
        "lex.50.50.jaen.s2t.bin",
        "525f412f0d210536c2933c78ae395fa0bf2b5ee6cc5dda61ebc2e79410ebaee4",
    ),
    "ko": (
        PIVOTS["ko"][0],
        "lex.50.50.koen.s2t.bin",
        "b26291f063ce216a74239275f0485534a38111203e59d42a2a56ba62d6eeb196",
    ),
}
_SHORTLIST_MAGIC = 0xF11A48D5013417F5
# Luôn xét chừng này mẩu đầu bảng từ vựng (mẩu hay gặp), thay vì 50 của tệp shortlist. Laptop
# 24/12, 60 đoạn: với 50 chỉ 45/60 bản nháp giống hệt khi không dùng shortlist ("Dine out" ra "Đi ốt
# ra ngoài"); container, 60 đoạn: 50 -> 58/60 giống, 66 ms/đoạn; 2000 -> 60/60, 82 ms (không
# shortlist 146 ms).
SHORTLIST_TOP = 2000
# Số lượt sửa tối đa khi bản shortlist chọn khác bản đầy đủ; quá thì giải mã nốt bằng cả bảng từ.
SHORTLIST_FIXES = 4
LOOP_MIN = 5  # một cụm lặp liền nhau từng này lần là model mắc vòng lặp
LOOP_LONGEST = 12  # cụm dài nhất còn dò, tính bằng mảnh từ
LOOP_KEEP = 2
LOOP_FIXES = 3
_LOOSE_MARKS = ("", ",", ".", "-", "...", "!", "?")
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


def _read_model(path: Path) -> tuple[dict[str, Weight], dict[str, str]]:
    """Trọng số và cấu hình. Ma trận 8 bit giữ nguyên 8 bit (đổi ra số thực tốn gấp 4 bộ nhớ)."""
    data = path.read_bytes()
    if len(data) < 16:
        raise ValueError("Tệp model Marian bị cụt")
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
    weights: dict[str, Weight] = {}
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
            value = np.frombuffer(data, np.int8, n, pos)
            # Ma trận nhân được lưu đã chuyển vị, riêng bảng nhúng thì không.
            value = value.reshape(shape) if "Wemb" in name else value.reshape(shape[::-1]).T
            weights[name] = Packed(value, np.float32(1 / scale))
        else:
            raise ValueError(f"Kiểu dữ liệu chưa hỗ trợ: {kind:#x} ({name})")
        pos += size
    if config.get("dec-cell") != "ssru" or not weights:
        raise ValueError("Chỉ hỗ trợ model Marian có bộ giải mã SSRU")
    return weights, config


def _read_shortlist(path: Path, vocab: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Đọc lexical shortlist dạng nhị phân của Marian: đầu tệp 6 số uint64 (magic, checksum,
    firstNum, bestNum, cỡ bảng vị trí, cỡ danh sách), rồi bảng vị trí uint64 (mỗi từ nguồn một ô,
    thêm một ô cuối) và danh sách từ đích uint32."""
    data = path.read_bytes()
    if len(data) < 48:
        raise ValueError("Tệp shortlist bị cụt")
    magic, _, first, _, n_off, n_list = struct.unpack_from("<6Q", data, 0)
    if magic != _SHORTLIST_MAGIC:
        raise ValueError("Tệp shortlist không đúng định dạng")
    if n_off < 2 or len(data) != 48 + 8 * n_off + 4 * n_list:
        raise ValueError("Tệp shortlist sai kích thước")
    offsets = np.frombuffer(data, "<u8", n_off, 48).astype(np.int64)
    lists = np.frombuffer(data, "<u4", n_list, 48 + 8 * n_off).astype(np.int64)
    if (
        offsets[-1] != n_list
        or np.any(np.diff(offsets) < 0)
        or (lists.size and lists.max() >= vocab)
    ):
        raise ValueError("Tệp shortlist không khớp model")
    return int(first), offsets, lists


_ADDED_HEAD = re.compile(r"^(?:Category|Thể loại|Danh mục): (?=\S)")
_ADDED_TAIL = re.compile(r"(?<=\S) \(bằng tiếng \w+\)")


def find_loop(ids: Sequence[int]) -> tuple[int, int] | None:
    """Chỗ một cụm từ lặp liền nhau từ LOOP_MIN lần: (vị trí đầu, độ dài cụm)."""
    n = len(ids)
    for size in range(1, min(LOOP_LONGEST, n // LOOP_MIN) + 1):
        run = 0  # số từ liên tiếp giống từ đứng trước nó `size` chỗ
        for i in range(size, n):
            run = run + 1 if ids[i] == ids[i - size] else 0
            if run >= (LOOP_MIN - 1) * size:
                return i - run - size + 1, size
    return None


def drop_notes(source: str, out: str) -> str:
    """Bỏ chữ model tự thêm vào nhãn ngắn, nhặt từ dữ liệu web: "Category: ...", "... (bằng tiếng
    Anh)". Câu gốc cũng có dấu hai chấm, dấu ngoặc thì để nguyên."""
    if ":" not in source and "：" not in source:
        out = _ADDED_HEAD.sub("", out)
    if "(" not in source:
        out = _ADDED_TAIL.sub("", out)
    return out


def match_case(source: str, out: str) -> str:
    """Câu gốc mở đầu bằng chữ hoa thì bản dịch cũng vậy. Với shortlist, đôi khi model chọn bản
    viết thường của từ đầu câu ("tiếng gầm của con rồng...") vì bản viết hoa không nằm trong
    danh sách từ của câu đó."""
    src = next((c for c in source if c.isalpha()), "")
    k = next((i for i, c in enumerate(out) if c.isalpha()), -1)
    if src.isupper() and k >= 0 and out[k].islower():
        return out[:k] + out[k].upper() + out[k + 1 :]
    return out


def _softmax(x: np.ndarray) -> np.ndarray:
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


class MarianModel:
    def __init__(self, model_dir: str | Path) -> None:
        import sentencepiece as spm

        root = Path(model_dir)
        weights, cfg = _read_model(next(root.glob("model.*.bin")))
        self._sp = spm.SentencePieceProcessor(model_file=str(next(root.glob("*.spm"))))
        self._eos = self._sp.eos_id()
        self._full_stop = self._sp.piece_to_id(".")
        self._dim, self._heads = int(cfg["dim-emb"]), int(cfg["transformer-heads"])
        self._enc, self._dec = int(cfg["enc-depth"]), int(cfg["dec-depth"])
        self._ffn_depth = int(cfg["transformer-ffn-depth"])
        self._vocab = weights["Wemb" if "Wemb" in weights else "decoder_Wemb"].shape[0]
        self._fast = self._load_fast(weights, cfg)
        if self._fast is None:
            self._use_numpy(weights)
        del weights
        self._shortlist: tuple[int, np.ndarray, np.ndarray] | None = None
        lex = next(root.glob("lex.*.s2t.bin"), None)
        if lex is not None:
            try:
                self._shortlist = _read_shortlist(lex, self._vocab)
            except (OSError, ValueError) as e:
                log.warning("Bỏ qua shortlist %s: %s", lex.name, e)
        if self._shortlist is not None:
            self._always, self._case_pair = self._shortlist_extras()
        half = self._dim // 2
        self._freq = 1e-4 ** (np.arange(half, dtype=np.float32) / (half - 1))

    def _use_numpy(self, weights: dict[str, Weight]) -> None:
        self._w = w = {k: v.unpack() if isinstance(v, Packed) else v for k, v in weights.items()}
        self._tgt = w["Wemb"] if "Wemb" in w else w["decoder_Wemb"]
        self._src = w.get("encoder_Wemb", self._tgt)
        self._out_t = self._tgt.T.copy()
        self._out_b = w["decoder_ff_logit_out_b"].reshape(-1).copy()
        self._out_b[1] = -np.inf  # không cho ra <unk>

    def _load_fast(self, weights: dict[str, Weight], cfg: dict[str, str]) -> OnnxMarian | None:
        """Bản chạy bằng onnxruntime (nhanh gấp 2-4 lần). None thì dịch bằng numpy như trước."""
        try:
            return OnnxMarian(weights, cfg, self._eos)
        except Exception as e:  # noqa: BLE001 - onnxruntime cũ, thiếu op, thiếu RAM
            log.warning("Không dựng được bản dịch nháp nhanh (%s), dùng numpy", e)
            return None

    # ----- các lớp -----
    def _linear(self, x: np.ndarray, w: str, b: str) -> np.ndarray:
        weight = self._w[w]
        if x.ndim == 3 and x.shape[0] * x.shape[1] > 8:
            # Nhiều hàng (bộ mã hoá: cả câu một lúc): nhân hai chiều một lần nhanh gấp đôi phép
            # nhân theo lô của numpy. Container 25/12: 48 câu, 4 câu mỗi lượt, nhanh hơn 6-8%,
            # bản dịch y hệt. Bước giải mã chỉ 1 hàng mỗi câu: giữ như cũ.
            flat = x.reshape(-1, x.shape[-1]) @ weight + self._w[b]
            return flat.reshape(*x.shape[:-1], weight.shape[1])
        return x @ weight + self._w[b]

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
        """Giải mã tham lam. Có shortlist thì giải mã trong tập từ nhỏ rồi kiểm lại.

        Trạng thái bộ giải mã ở mỗi bước chỉ phụ thuộc các từ đã ra trước đó, nên một phép nhân
        ma trận các trạng thái với toàn bộ bảng từ cho biết bản không shortlist có chọn đúng từ ấy
        không. Bước đầu tiên chọn khác: giữ phần trước, ép từ đúng ở bước đó, giải mã lại câu ấy.
        Kết quả giống hệt bản không shortlist (laptop 24/12: không kiểm thì 10/60 đoạn khác, có
        từ hỏng như "ngớn", "xiếm")."""
        if self._shortlist is None:
            return self._decode(batch, None, [[] for _ in batch])[0]
        words = self._candidates(np.concatenate([np.asarray(row) for row in batch]))
        final: list[list[int]] = [[] for _ in batch]
        prefixes: list[list[int]] = [[] for _ in batch]
        todo = list(range(len(batch)))
        for _ in range(SHORTLIST_FIXES):
            out, states, ended = self._decode(
                [batch[r] for r in todo], words, [prefixes[r] for r in todo]
            )
            again: list[int] = []
            for r, seq, h, end in zip(todo, out, states, ended, strict=True):
                chosen = seq + [self._eos] if end else seq
                known = len(prefixes[r])  # phần ép đã được kiểm ở lượt trước
                best = self._best(h[known:])
                diff = np.flatnonzero(best != np.asarray(chosen[known:], dtype=np.int64))
                if diff.size == 0:
                    final[r] = seq
                    continue
                i = known + int(diff[0])
                prefixes[r] = chosen[:i] + [int(best[i - known])]
                again.append(r)
            if not again:
                return final
            words = np.union1d(words, [prefixes[r][-1] for r in again])
            todo = again
        out = self._decode([batch[r] for r in todo], None, [prefixes[r] for r in todo])[0]
        for r, seq in zip(todo, out, strict=True):
            final[r] = seq
        return final

    def _best(self, states: np.ndarray) -> np.ndarray:
        """Từ có điểm cao nhất trong cả bảng từ, cho từng trạng thái."""
        if self._fast is not None:
            return self._fast.best(states)
        return (states @ self._out_t + self._out_b).argmax(axis=1)

    def _decode(
        self, batch: list[list[int]], words: np.ndarray | None, prefixes: list[list[int]]
    ) -> tuple[list[list[int]], list[np.ndarray], list[bool]]:
        """Giải mã tham lam trong tập từ `words` (None = cả bảng), bắt đầu bằng các từ ép sẵn.

        Trả về (các từ ra, không kể dấu hết câu; trạng thái trước phép chiếu ra từ ở mỗi bước;
        câu có kết thúc bằng dấu hết câu không)."""
        if self._fast is not None:
            return self._fast.decode(batch, words, prefixes)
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
        out_t, out_b = self._out_t, self._out_b
        if words is not None:
            out_t, out_b = self._out_t[:, words], self._out_b[words]
        cells = [np.zeros((len(batch), 1, self._dim), np.float32) for _ in layers]
        y = np.zeros((len(batch), 1, self._dim), np.float32)
        out: list[list[int]] = [[] for _ in batch]
        states: list[list[np.ndarray]] = [[] for _ in batch]
        ended = [False] * len(batch)
        rows = np.arange(len(batch))  # câu chưa xong; câu xong thì rút khỏi lô
        for step in range(max(3 * longest, *map(len, prefixes))):
            x = self._position(y, step)
            for i in layers:
                p = f"decoder_l{i}"
                gate = 1.0 / (1.0 + np.exp(-self._linear(x, p + "_rnn_Wf", p + "_rnn_bf")))
                cell = gate * cells[i - 1] + (1.0 - gate) * (x @ self._w[p + "_rnn_W"])
                cells[i - 1] = cell
                x = self._norm(np.maximum(cell, 0.0) + x, p + "_rnn_ffn_ln")
                x = self._attend(x, p + "_context", *memory[i - 1], mask)
                x = self._ffn(x, p + "_ffn")
            tokens = (x[:, 0] @ out_t + out_b).argmax(axis=1)
            if words is not None:
                tokens = words[tokens]
            for k, row in enumerate(rows):
                states[row].append(x[k, 0])
                if step < len(prefixes[row]):
                    tokens[k] = prefixes[row][step]
            alive = tokens != self._eos
            for row in rows[~alive]:
                ended[row] = True
            for row, token in zip(rows[alive], tokens[alive], strict=True):
                out[row].append(int(token))
            if not alive.any():
                break
            if not alive.all():
                rows, mask, tokens = rows[alive], mask[alive], tokens[alive]
                cells = [c[alive] for c in cells]
                memory = [(k[alive], v[alive]) for k, v in memory]
            y = self._tgt[tokens][:, None]
        return out, [np.stack(s) for s in states], ended

    def _shortlist_extras(self) -> tuple[np.ndarray, np.ndarray]:
        """Bổ sung cho shortlist: (các từ luôn xét, bản đối hoa/thường của mỗi từ).

        Thử 24/12: chỉ có "▁tiếng" trong danh sách mà không có "▁Tiếng", câu đầu đoạn ra
        "tiếng gầm..."; trong lô có từ "▁Tiến" thì ra "Tiếno". Nên luôn xét cả bản viết hoa/viết
        thường của mỗi từ được chọn, và mọi mẩu một ký tự (để còn ghép được chữ)."""
        assert self._shortlist is not None
        n = self._vocab
        first = max(self._shortlist[0], SHORTLIST_TOP)
        pieces = [self._sp.id_to_piece(i) for i in range(min(n, self._sp.get_piece_size()))]
        index = {piece: i for i, piece in enumerate(pieces)}
        pair = np.full(n, -1, dtype=np.int64)
        single = []
        for i, piece in enumerate(pieces):
            body = piece[1:] if piece.startswith("▁") else piece
            if len(body) == 1:
                single.append(i)
            if body and body[0].isalpha():
                head = body[0].lower() if body[0].isupper() else body[0].upper()
                other = index.get(piece[: len(piece) - len(body)] + head + body[1:])
                if other is not None:
                    pair[i] = other
        always = np.unique(
            np.concatenate([np.arange(min(first, n)), np.array([self._eos]), np.array(single)])
        ).astype(np.int64)
        return always, pair

    def _candidates(self, ids: np.ndarray) -> np.ndarray:
        """Các từ đích được xét cho cả lô: SHORTLIST_TOP từ đầu bảng, mọi mẩu một ký tự, dấu hết
        câu, các từ shortlist của từng từ nguồn, và bản đối hoa/thường của chúng."""
        assert self._shortlist is not None
        _, offsets, lists = self._shortlist
        src = np.unique(ids)
        src = src[src < offsets.size - 1]
        words = np.unique(
            np.concatenate([self._always, *(lists[offsets[s] : offsets[s + 1]] for s in src)])
        )
        partners = self._case_pair[words]
        return np.unique(np.concatenate([words, partners[partners >= 0]]))

    def _leave_loop(self, source: list[int], out: list[int]) -> list[int]:
        """Câu mắc vòng lặp ("No, no, no, no..." tới hết trần, mất phần còn lại của câu): giữ vài
        lần đầu, ép dấu chấm rồi cho model viết tiếp."""
        kept = out
        for _ in range(LOOP_FIXES):
            loop = find_loop(kept)
            if loop is None:
                return kept
            start, size = loop
            stem = kept[: start + LOOP_KEEP * size]
            while stem and self._sp.id_to_piece(stem[-1]).strip("▁") in _LOOSE_MARKS:
                stem = stem[:-1]
            if not stem:
                return out
            kept = self._decode([source], None, [[*stem, self._full_stop]])[0][0]
        loop = find_loop(kept)
        return kept if loop is None else kept[: loop[0] + loop[1]]

    def pieces(self, word: str) -> int:
        """Số mảnh mà bộ tách từ cắt `word` thành: ít mảnh là từ model quen."""
        return len(self._sp.encode(word))

    def links(self, source: Sequence[str], target: Sequence[str]) -> np.ndarray | None:
        """Từ nào của bản dịch `target` ứng với từ nào của câu gốc `source`: bảng (đích, nguồn).
        None khi không chạy được bằng onnxruntime hoặc câu quá dài."""
        if self._fast is None:
            return None
        src, dst = ([self._sp.encode(w) for w in side] for side in (source, target))
        if not all(src) or not all(dst) or max(sum(map(len, src)), sum(map(len, dst))) > 255:
            return None
        table = self._fast.links([i for w in src for i in w], [i for w in dst for i in w])
        table = np.add.reduceat(table, np.cumsum([0, *map(len, src[:-1])]), axis=1)
        table = np.add.reduceat(table, np.cumsum([0, *map(len, dst[:-1])]), axis=0)
        return table / np.maximum(table.sum(axis=1, keepdims=True), 1e-6)

    def translate(self, texts: Sequence[str], batch_size: int = 16) -> list[str]:
        """Dịch từng đoạn. Đoạn nhiều câu được tách câu rồi ghép lại."""
        jobs: list[tuple[int, list[int]]] = []
        sentences: list[str] = []
        for i, text in enumerate(texts):
            for sentence in split_sentences(" ".join(text.split())):
                jobs.append((i, self._sp.encode(sentence)[:255] + [self._eos]))
                sentences.append(sentence)
        done: list[str] = [""] * len(jobs)
        order = sorted(range(len(jobs)), key=lambda j: len(jobs[j][1]))
        for a in range(0, len(order), batch_size):
            part = order[a : a + batch_size]
            for j, ids in zip(part, self._greedy([jobs[j][1] for j in part]), strict=True):
                ids = self._leave_loop(jobs[j][1], ids)
                done[j] = match_case(sentences[j], self._sp.decode(ids).strip())
        parts: list[list[str]] = [[] for _ in texts]
        for (i, _), sentence in zip(jobs, done, strict=True):
            parts[i].append(sentence)
        return [" ".join(p) for p in parts]


class FirefoxDraftTranslator:
    """Bộ dịch nháp (giao diện base.Translator). Nạp model lần đầu dùng, tự tải nếu chưa có.

    last_cacheable = False: TranslationService không ghi bản nháp vào bộ nhớ dịch hay lịch sử.
    Luồng quét màn hình và luồng nghe giọng dùng chung một bộ: mỗi lúc chỉ dịch một lượt.
    """

    last_cacheable = False
    name_reading_langs = ("ja", "ko")  # dịch tên theo nghĩa: service gửi kèm cách viết

    def __init__(
        self,
        root: Path | None = None,
        download: bool = True,
        installer: Callable[[Path], None] = install_model,
        source: str = "en",
        pivot_root: Path | None = None,
        pivot_installer: Callable[[Path], None] | None = None,
        shortlist_fetch: Callable[[str, Path], None] | None = _download_gz,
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
        self._shortlist_fetch = shortlist_fetch
        if source != "en":
            self._pivot_root = pivot_root or model_dir(pivot_name(source))
            url, files = PIVOTS[source]
            self._pivot_installer = pivot_installer or (
                lambda target: install_model(target, base_url=url, files=files)
            )
        self._lock = threading.Lock()
        self._busy = threading.Lock()

    @property
    def model_id(self) -> str:
        return MODEL_NAME if self._source == "en" else f"firefox-{self._source}-en-vi"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def is_downloaded(self) -> bool:
        if not all((self._root / name).is_file() for name in FILES):
            return False
        if self._pivot_root is None:
            return True
        return all((self._pivot_root / n).is_file() for n in PIVOTS[self._source][1])

    def _ensure(
        self, root: Path, files: dict[str, str], installer, label: str, lang: str
    ) -> MarianModel:  # noqa: ANN001, E501
        if not all((root / name).is_file() for name in files):
            if not self._download:
                raise TranslationError("Chưa tải model dịch nhanh", fatal=True)
            log.info("Tải model dịch nhanh (Firefox, %s) lần đầu", label)
            installer(root)
        ready = all((root / name).is_file() for name in files)
        if ready and self._download and lang in SHORTLISTS:
            self._ensure_shortlist(root, *SHORTLISTS[lang])
        try:
            return MarianModel(root)
        except (OSError, ValueError, KeyError, StopIteration, struct.error) as e:
            raise TranslationError(f"Không nạp được model dịch nhanh: {e}", fatal=True) from e

    def _ensure_shortlist(self, root: Path, url: str, name: str, digest: str) -> None:
        """Tải shortlist (vài MB) nếu thư mục model chưa có, kể cả model đã tải từ trước khi có
        shortlist. Lỗi thì chỉ ghi log: dịch vẫn chạy, chậm hơn."""
        target = root / name
        if target.is_file() or self._shortlist_fetch is None:
            return
        work = root / (name + ".tai-ve")
        try:
            self._shortlist_fetch(url + name + ".gz", work)
            if _sha256(work) != digest:
                raise OSError("sai mã kiểm tra")
            work.replace(target)
        except (OSError, EOFError, gzip.BadGzipFile) as e:
            log.warning("Không tải được shortlist %s (%s): dịch nháp chậm hơn", name, e)
        finally:
            work.unlink(missing_ok=True)

    def load(self) -> MarianModel:
        with self._lock:
            if self._model is None:
                self._model = self._ensure(
                    self._root, FILES, self._installer, "Anh sang Việt, ~32 MB", "en"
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
                    self._source,
                )
                log.info("Đã nạp model dịch nhanh %s", pivot_name(self._source))
            return self._pivot_model

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        if not segments:
            return {}
        names = terms(ctx.glossary, ctx.known_names)
        with self._busy:
            texts = [s.text for s in segments]
            if self._source == "en":  # chữ hoa kiểu tiêu đề, trước khi tìm tên trong bảng
                texts = [calm(t, self._pieces, names) for t in texts]
            out = translate_keeping(
                texts,
                names,
                self._translate,
                mask_numbers=None if self._source == "en" else keep_numbers.mask,
            )
        if self._source == "en":
            out = [shout_back(s.text, t) for s, t in zip(segments, out, strict=True)]
        return {s.region_id: t for s, t in zip(segments, out, strict=True) if t.strip()}

    def links(self, source: Sequence[str], target: Sequence[str]) -> np.ndarray | None:
        """Như MarianModel.links, chỉ khi model Anh-Việt đã nạp sẵn: luồng vẽ gọi, không chờ tải."""
        if self._source != "en" or self._model is None:
            return None
        return self._model.links(source, target)

    def _pieces(self, word: str) -> int:
        return self.load().pieces(word)

    def _translate(self, texts: Sequence[str]) -> list[str]:
        return translate_with_phrases(texts, self._source, self._translate_rest)

    def _translate_rest(self, texts: Sequence[str]) -> list[str]:
        """Dịch bằng model, sau khi câu nói quen đã lấy từ bảng (phrases.py). Câu Nhật, Hàn gọi
        anh, chị, chú... dịch thêm một lần như lời con nói với bố rồi đổi vai (calling.py)."""
        child = {}
        if self._source in ("ja", "ko"):
            child = {i: said for i, t in enumerate(texts) if (said := as_child(t)) is not None}
        out = self._translate_model([*texts, *child.values()])
        for i, said in zip(child, out[len(texts) :], strict=True):
            out[i] = from_child(texts[i], said) or out[i]
        return out[: len(texts)]

    def _translate_model(self, texts: Sequence[str]) -> list[str]:
        pivot = self.load_pivot()
        sources: Sequence[str] | None = None
        if pivot is not None:  # Trung/Nhật/Hàn: sang tiếng Anh trước
            sources = texts
            clear = [plain_source(western_years(t, self._source), self._source) for t in texts]
            english = pivot.translate([game_sense.clear_source(t, self._source) for t in clear])
            texts = [
                clear_calls(source, drop_notes(source, plain_years(text, source)), self._source)
                for text, source in zip(english, clear, strict=True)
            ]
        texts = [
            plain_english(game_sense.clear_english(t, src))
            for t, src in zip(texts, sources or [""] * len(texts), strict=True)
        ]
        model = self.load()
        if pivot is not None:  # model xx-en hay viết nhãn game thành Tiêu Đề
            texts = [calm(t, self._pieces, STAND_INS) for t in texts]
        keep = [i for i, t in enumerate(texts) if t.strip()]
        out = [""] * len(texts)
        for i, text in zip(
            keep, model.translate([texts[i] for i in keep]) if keep else [], strict=True
        ):
            out[i] = drop_notes(texts[i], text)
        out = game_sense.fix_all(texts, out, sources)
        if sources is not None:
            out = [plain_calls(s, t, self._source) for s, t in zip(sources, out, strict=True)]
        return out
