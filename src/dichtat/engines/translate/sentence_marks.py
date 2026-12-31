"""Thêm dấu câu cho lời tiếng Anh không có dấu (phụ đề YouTube tự tạo) trước khi cắt câu và dịch.

Phụ đề tự tạo là một dòng chữ liền: cắt theo số từ thì câu dịch thường gồm nửa cuối câu trước và nửa
đầu câu sau. Edge-Punct-Casing (Jian You, Cisco, Apache-2.0, 7,5 MB) đoán dấu phẩy, chấm, hỏi sau
từng từ. Đo trong máy ảo 31/12/2026, 158 đoạn diễn thuyết đã bỏ dấu, bản nháp Firefox: BLEU 30,9
-> 34,0 (chữ gốc đủ dấu: 35,0). Biết tới model này nhờ kho Sokuji (kizuna-ai-lab); không dùng mã của
kho đó. Phần gọi model và tách mẩu từ viết lại bằng numpy, onnxruntime.
"""

from __future__ import annotations

import functools
import logging
import re
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

from dichtat.engines.stt.peel import install_model
from dichtat.engines.stt.tinyasr import _download

log = logging.getLogger(__name__)

COMMIT = "a0897f6d38cc6f60ac9b9f807a31f7033d1fbc89"
URL = f"https://huggingface.co/jiangzhuo9357/edge-punct-casing-en-onnx/resolve/{COMMIT}/"
# Hai tệp giống từng byte với bản trong gói của tác giả (frankyoujian/Edge-Punct-Casing trên
# Hugging Face, so mã 31/12/2026). Gói đó là .7z, app không có sẵn bộ giải nén.
FILES = {
    "model.int8.onnx": "9d611f445fe4a46186080fe161be6059d87d72eb88d3a8cb00c1a06e83a6067e",
    "bpe.vocab": "e118b7ad88c54db562517df49e1cffd4836d166c34fb190fd311d7f34eb238f5",
}
MARKS = ("", ",", ".", "?")
# Hết câu chỉ khi model tin quá mức này. Lấy dấu điểm cao nhất như bản gốc thì 36% chỗ hết câu
# là sai, mức 0,5 còn 30%, số chỗ tìm được gần như cũ (bài nói tst2013, chỉ thấy trước hai từ).
END_SURE = 0.5
# Từ không đứng cuối câu; trợ động từ trước đại từ cũng vậy ("how many students have | we got").
_OPEN = frozenset(
    "the a an my your his their our its and or but because if than very of from into every each "
    "these those which whose when while although uh um i'm you're we're they're it's that's "
    "there's i've we've".split()
)
_AUX = frozenset(
    "am is are was were do does did have has had can could will would shall should may might "
    "must".split()
)
_PRONOUN = frozenset("i you he she it we they".split())
_BOS, _EOS = 1, 2
_MAX_WORDS = 100  # model học với đoạn dài nhất 200 mẩu từ
_LONGEST = 24  # mẩu từ dài nhất đáng thử
_ENGLISH = re.compile(r"[\x20-\x7e\u2018\u2019\u201c\u201d]+")


def model_dir() -> Path:
    from dichtat.engines.stt.sensevoice import models_dir

    return models_dir() / "edge-punct-casing-en"


def _goes_on(word: str, after: Sequence[str]) -> bool:
    word = word.replace("\u2019", "'")
    return word in _OPEN or (word in _AUX and bool(after) and after[0] in _PRONOUN)


class SentenceMarks:
    """Model đã nạp. Chỉ gọi từ một luồng một lúc."""

    def __init__(self, folder: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self._net = ort.InferenceSession(
            str(folder / "model.int8.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self._vocab: dict[str, tuple[int, float]] = {}
        lines = (folder / "bpe.vocab").read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            piece, score = line.split("\t")
            self._vocab[piece] = i, float(score)
        self._pieces = functools.lru_cache(4000)(self._split)

    def _split(self, word: str) -> tuple[int, ...]:
        """Cách tách từ thành mẩu có tổng điểm cao nhất (unigram của sentencepiece)."""
        text = "\u2581" + word
        best: list[tuple[float, int, int]] = [(0.0, 0, 0)]
        for end in range(1, len(text) + 1):
            top = (best[end - 1][0] - 20.0, end - 1, 0)  # ký tự lạ: <unk>
            for start in range(max(0, end - _LONGEST), end):
                known = self._vocab.get(text[start:end])
                if known is not None and best[start][0] + known[1] > top[0]:
                    top = best[start][0] + known[1], start, known[0]
            best.append(top)
        out, end = [], len(text)
        while end:
            _, start, piece = best[end]
            out.append(piece)
            end = start
        return tuple(reversed(out))

    def marks(self, words: Sequence[str]) -> list[str]:
        """Dấu nên có sau mỗi từ: "", ",", "." hay "?"."""
        words = [w.lower() for w in words]
        if not words:
            return []
        if len(words) > _MAX_WORDS:
            head = words[:-_MAX_WORDS]
            return [""] * len(head) + self.marks(words[-_MAX_WORDS:])
        ids, first = [_BOS], [1]
        for word in words:
            pieces = self._pieces(word)
            ids += pieces
            first += [1] + [0] * (len(pieces) - 1)
        ids.append(_EOS)
        first.append(1)
        _, logits, _ = self._net.run(
            None,
            {
                "token_ids": np.array([ids], np.int32),
                "valid_ids": np.array([first], np.int32),
                "label_lens": np.array([len(words) + 2], np.int32),
            },
        )
        odds = np.exp(logits[: len(words)] - logits[: len(words)].max(axis=1, keepdims=True))
        odds /= odds.sum(axis=1, keepdims=True)
        out = []
        for i, row in enumerate(odds):
            after = words[i + 1 : i + 2]
            if row[2] + row[3] > END_SURE and not _goes_on(words[i], after):
                out.append(MARKS[2 + int(row[3] > row[2])])
            else:
                pause = row[1] > row[0] and not (words[i] in _AUX and _goes_on(words[i], after))
                out.append(MARKS[int(pause)])
        return out


class EnglishMarks:
    """Tải và nạp model ở luồng nền ở lần gọi đầu; chưa xong, hỏng hay chữ không phải tiếng Anh thì
    trả None: phụ đề chạy như khi không có model."""

    def __init__(
        self, folder: Path | None = None, fetch: Callable[[str, Path], None] | None = None
    ) -> None:
        self._folder, self._fetch = folder, fetch or _download
        self._model: SentenceMarks | None = None
        self.state = "idle"

    def __call__(self, words: Sequence[str]) -> list[str] | None:
        if not all(_ENGLISH.fullmatch(w) for w in words):
            return None
        if self.state == "idle":
            self.state = "loading"
            threading.Thread(target=self._load, name="marks-load", daemon=True).start()
        if self.state != "ready" or self._model is None:
            return None
        try:
            return self._model.marks(words)
        except Exception:  # noqa: BLE001 - lỗi onnxruntime
            log.exception("Model dấu câu lỗi: phụ đề trở lại cách cắt theo số từ")
            self.state, self._model = "failed", None
            return None

    def _load(self) -> None:
        folder = self._folder or model_dir()
        try:
            if not all((folder / name).is_file() for name in FILES):
                log.info("Tải model dấu câu tiếng Anh (7,5 MB) từ %s", URL)
                install_model(folder, self._fetch, FILES, URL)
            model = SentenceMarks(folder)
            model.marks(["hello", "there"])
            self._model = model
            self.state = "ready"
            log.info("Đã nạp model dấu câu tiếng Anh cho phụ đề")
        except Exception as e:  # noqa: BLE001 - mất mạng, tệp hỏng, thiếu onnxruntime
            log.warning("Không dùng được model dấu câu, phụ đề cắt theo số từ: %s", e)
            self.state = "failed"
