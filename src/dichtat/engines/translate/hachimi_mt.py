"""Bản dịch nháp tức thì tiếng Trung sang tiếng Việt bằng Hachimi2-30-QT, chạy trên CPU.

Đo trong container 25/12/2026: bản trước của cùng tác giả (HachimiMT-60-QT) sai nghĩa 5 trên 60
lời thoại truyện, đường Firefox qua tiếng Anh sai 21. Bản này nhẹ bằng nửa, nhanh gấp đôi (27 so
với 57 ms mỗi lời thoại, 1 luồng), đạt đủ 13/13 điều kiện tiếng Trung của tools/eval_translation.py
như bản trước. Mã viết trong dự án (thread nghiên cứu, mo-phong/dich-trung).

Cùng giao diện với FirefoxDraftTranslator. Dịch thẳng Trung sang Việt, không qua tiếng Anh, nên
lời thoại truyện, game ít sai nghĩa hơn hẳn; xưng hô luôn là ta/ngươi (chủ đích của tác giả).
Tin tức, văn bản thời sự thì model Firefox qua tiếng Anh vẫn tốt hơn.

- Model: ngocdang83/Hachimi2-30-QT, giấy phép CC BY-SA 4.0 (phải ghi tên tác giả trong app; app
  tải nguyên bản, không sửa trọng số). Bản int8 cho CTranslate2, 33 MB:
  https://huggingface.co/ngocdang83/Hachimi2-30-QT
- Cần ctranslate2 (đi kèm faster-whisper) và sentencepiece, cả hai app đã có.
- phon_gian.txt để cạnh tệp này: hai dòng, chữ phồn thể và chữ giản thể cùng vị trí, lấy từ
  OpenCC (BYVoid/OpenCC, Apache-2.0), data/dictionary/TSCharacters.txt.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import re
import shutil
import threading
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

from dichtat.core.chunks import split_sentences
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate import keep_numbers
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.engines.translate.dates import western_years
from dichtat.engines.translate.keep_names import terms, translate_keeping
from dichtat.engines.translate.zh_sense import fix_chinese

log = logging.getLogger(__name__)

MODEL_NAME = "hachimi2-30-qt-zh-vi"
SOURCE_LANGS = ("zh",)
BASE_URL = (
    "https://huggingface.co/ngocdang83/Hachimi2-30-QT/resolve/"
    "2a04744680ba3c37a7a166aa404376fcca13dd7b/"
)
CT2_DIR = "ct2-int8_float32/"  # trong kho, bảng từ (.spm) nằm ngoài thư mục này
# Mã SHA256 đo từ bản tải về ngày 25/12/2026. Khác là tệp hỏng hoặc bị thay: xoá, không chạy.
FILES = {
    "config.json": "93022870e65ce5864615f9bc688c8004a745d9cde30d2e991d2dd4513d6ade42",
    "model.bin": "4d552b4343bfe9a75a8b3935cf688fba69e1f115481e6559946c6d81623ad3bd",
    "shared_vocabulary.json": "d8e6bd544cbb0be86371bfa4aa89ee43290c3bbe0546756abec10e418e927c5f",
    "source.spm": "8968d469b328b66cec0318f8f4d5cd2e0d70de7744d1f5868cc5b7aa08bdad8e",
    "target.spm": "40841ad979a7cd8fcef57e968f2641da1e57436bf1e3c71b609c8afdf6a311bf",
}
MAX_TOKENS = 200  # model chỉ có 512 vị trí: đoạn dài hơn thì báo lỗi, nên chia nhỏ trước
_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_PUNCT = r"\u3000-\u303f\uff00-\uffef\u2026\u2014"
_HAS_HAN = re.compile(f"[{_HAN}]")
_HAS_KANA = re.compile(r"[\u3041-\u30ff]")  # tiếng Nhật bị nhận nhầm là tiếng Trung
# OCR xuống dòng giữa câu Trung để lại khoảng trắng thừa giữa hai chữ.
_HAN_GAP = re.compile(f"(?<=[{_HAN}{_PUNCT}])\\s+(?=[{_HAN}{_PUNCT}])")
_CHUNK = 1 << 20
# Model để dấu cách trước dấu câu ('什么？！！' -> 'Cái gì? ! !', laptop 25/12): bỏ đi.
_SPACE_BEFORE_PUNCT = re.compile(r"(?<=\S)\s+(?=[?!.,;:…)\]»”](?:[\s?!.,;:…)\]»”]|$))")
# "……" (một dấu chấm lửng tiếng Trung, hai ký tự) ra "......": gộp còn "...".
_LONG_DOTS = re.compile(r"\.{4,}")


def model_dir() -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models" / MODEL_NAME


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "DichTat"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, _CHUNK)


def install_model(
    target: Path,
    base_url: str = BASE_URL,
    fetch: Callable[[str, Path], None] = _download,
) -> None:
    """Tải các tệp model, kiểm mã rồi mới đặt vào `target`. Tệp tạm nằm cạnh `target`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.parent / (target.name + ".tai-ve")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        for name, digest in FILES.items():
            fetch(base_url + ("" if name.endswith(".spm") else CT2_DIR) + name, work / name)
            if _sha256(work / name) != digest:
                raise TranslationError(f"Tệp {name} của model dịch Trung bị hỏng (sai mã kiểm tra)")
        shutil.rmtree(target, ignore_errors=True)
        work.rename(target)
    except OSError as e:
        raise TranslationError(f"Không tải được model dịch Trung: {e}") from e
    finally:
        shutil.rmtree(work, ignore_errors=True)


@functools.lru_cache(maxsize=1)
def _simplified() -> dict[int, str]:
    """Bảng chữ phồn thể sang giản thể (OpenCC, Apache-2.0). Model chỉ học chữ giản thể: gặp chữ
    phồn thể nó dịch sai hẳn, có câu còn ngược nghĩa."""
    text = Path(__file__).with_name("phon_gian.txt").read_text(encoding="utf-8")
    source, target = text.splitlines()
    return str.maketrans(source, target)


class HachimiModel:
    def __init__(self, root: str | Path, threads: int = 1) -> None:
        import ctranslate2
        import sentencepiece as spm

        root = Path(root)
        self._source = spm.SentencePieceProcessor(model_file=str(root / "source.spm"))
        self._target = spm.SentencePieceProcessor(model_file=str(root / "target.spm"))
        self._model = ctranslate2.Translator(
            str(root),
            device="cpu",
            compute_type="int8_float32",
            inter_threads=1,
            intra_threads=threads,
        )

    def translate(self, texts: Sequence[str]) -> list[str]:
        """Dịch từng đoạn. Đoạn không có chữ Hán (model hay làm hỏng tên Latin)
        hoặc có chữ Kana trả về rỗng."""
        jobs: list[tuple[int, list[str]]] = []
        for i, text in enumerate(texts):
            flat = _flat(text)
            if not _HAS_HAN.search(flat) or _HAS_KANA.search(flat):
                continue
            flat = flat.translate(_simplified())
            for sentence in split_sentences(flat):
                tokens = self._source.encode(sentence, out_type=str)
                for start in range(0, len(tokens), MAX_TOKENS):
                    jobs.append((i, tokens[start : start + MAX_TOKENS]))
        parts: list[list[str]] = [[] for _ in texts]
        for i, tokens in jobs:
            result = self._model.translate_batch(
                [[*tokens, "</s>"]],
                beam_size=2,
                max_decoding_length=min(400, 3 * len(tokens) + 16),
            )[0]
            words = [t for t in result.hypotheses[0] if t not in ("<pad>", "<s>", "</s>")]
            parts[i].append(self._target.decode(words).strip())
        return [_tidy(" ".join(p for p in part if p)) for part in parts]


def _flat(text: str) -> str:
    return _HAN_GAP.sub("", " ".join(text.split()))


def _tidy(text: str) -> str:
    """'Cái gì? ! !' -> 'Cái gì?!!'; 'mũ......' -> 'mũ...'.

    Dấu chấm lửng đầu câu ('... Gió lớn quá!') giữ nguyên."""
    text = _LONG_DOTS.sub("...", text)
    prev = None
    while prev != text:  # mỗi lượt gộp một dấu vào dấu đứng trước
        prev, text = text, _SPACE_BEFORE_PUNCT.sub("", text)
    return text


class HachimiDraftTranslator:
    """Bộ dịch nháp (giao diện base.Translator). Nạp model lần đầu dùng, tự tải nếu chưa có."""

    last_cacheable = False

    def __init__(
        self,
        root: Path | None = None,
        download: bool = True,
        installer: Callable[[Path], None] = install_model,
    ) -> None:
        self._root = root or model_dir()
        self._download = download
        self._installer = installer
        self._model: HachimiModel | None = None
        self._lock = threading.Lock()

    @property
    def model_id(self) -> str:
        return MODEL_NAME

    def is_downloaded(self) -> bool:
        return all((self._root / name).is_file() for name in FILES)

    def load(self) -> HachimiModel:
        with self._lock:
            if self._model is None:
                if not self.is_downloaded():
                    if not self._download:
                        raise TranslationError("Chưa tải model dịch Trung", fatal=True)
                    log.info("Tải model dịch nháp HachimiMT (Trung sang Việt, ~33 MB) lần đầu")
                    self._installer(self._root)
                try:
                    self._model = HachimiModel(self._root)
                except (ImportError, OSError, ValueError, RuntimeError) as e:
                    raise TranslationError(
                        f"Không nạp được model dịch Trung: {e}", fatal=True
                    ) from e
                log.info("Đã nạp model dịch nháp %s", MODEL_NAME)
            return self._model

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        if not segments:
            return {}
        names = terms(ctx.glossary, ctx.known_names)
        model = self.load()

        def translate(texts: Sequence[str]) -> list[str]:
            # sửa trước khi trả tên riêng về chỗ cũ: tên người dùng đặt không bị đổi
            texts = [western_years(t, "zh") for t in texts]
            simple = [_flat(t).translate(_simplified()) for t in texts]
            return [fix_chinese(*row) for row in zip(simple, model.translate(texts), strict=True)]

        out = translate_keeping(
            [s.text for s in segments],
            names,
            translate,
            mask_numbers=keep_numbers.mask_digits,
        )
        return {s.region_id: t for s, t in zip(segments, out, strict=True) if t.strip()}


class FallbackDraftTranslator:
    """Bộ dịch nháp chính; nạp hay tải model lỗi (TranslationError) thì chuyển hẳn sang bộ dự phòng
    (tạo khi cần), để tiếng Trung vẫn có bản nháp khi không tải được HachimiMT."""

    last_cacheable = False

    def __init__(self, primary: Translator, fallback: Callable[[], Translator] | None) -> None:
        self._active = primary
        self._fallback = fallback

    @property
    def model_id(self) -> str:
        return self._active.model_id

    def is_downloaded(self) -> bool:
        ready = getattr(self._active, "is_downloaded", None)
        return ready is not None and ready()

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        try:
            return self._active.translate(segments, ctx)
        except TranslationError as e:
            if self._fallback is None:
                raise
            log.warning("Bộ dịch nháp %s lỗi (%s), dùng bộ dự phòng", self._active.model_id, e)
            self._active, self._fallback = self._fallback(), None
            return self._active.translate(segments, ctx)
