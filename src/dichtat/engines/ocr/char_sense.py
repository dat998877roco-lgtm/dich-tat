"""Chọn lại chữ mà model đọc màn hình đang phân vân, theo chữ đứng trước và sau nó.

Chữ game có viền, có bóng, nằm trên tranh thì model hay lẫn hai chữ gần giống nhau (뭉 và 물, ベ và
ペ, 末 và 未). Nó đọc từng ô ảnh, không biết cả câu nói gì; chữ đúng thường đứng thứ hai trong danh
sách của nó. Ở đây lấy danh sách đó, chấm thêm mỗi chữ theo bảng đếm cụm hai và ba chữ của
Wikipedia, rồi chọn dãy có tổng điểm cao nhất (beam search trên đầu ra CTC).

Để không "sửa" nhầm tên riêng và từ lạ: chỉ đụng tới chữ model chắc dưới SURE, chỉ đổi chữ của tiếng
đó lấy chữ của tiếng đó (số, chữ Latin, dấu câu, dấu cách giữ nguyên), không thêm bớt chữ nào.
"""

from __future__ import annotations

import logging
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

SURE = 0.9  # model chắc từ chừng này thì giữ chữ của nó
WEIGHT = 0.2  # bảng đếm nặng bằng chừng này lần điểm của model
_KEEP = 8  # số chữ khả dĩ xét ở mỗi vị trí
MIN_PROB = 1e-4
_BEAM = 10
_SMOOTH = 20.0
_TABLES = {"ko": "ko", "ja": "ja", "zh": "zh", "zh-tw": "zh"}


def _is_script(char: str, table: str) -> bool:
    if len(char) != 1:
        return False
    if table == "ko":
        return "가" <= char <= "힣"
    if "一" <= char <= "鿿":
        return True
    return table == "ja" and ("ぁ" <= char <= "ゖ" or "ァ" <= char <= "ヺ" or char in "ー々")


class CharTable:
    """Bảng đếm chữ, cụm hai chữ và ba chữ của một tiếng (tools/make_char_table.py lập ra).

    Mọi thứ ngoài chữ của tiếng đó đếm chung là một dấu cách. Cụm hai chữ (a, b) là số a*V+b trong
    mảng tăng dần, cụm ba chữ là (thứ tự của cụm hai chữ đầu)*V + c: gọn, tra nhị phân."""

    def __init__(self, path: Path, name: str) -> None:
        self._name = name
        with np.load(path, allow_pickle=False) as data:
            chars = str(data["chars"])
            self._one = np.exp(data["one"] / 8.0)
            self._pairs = np.cumsum(data["pairs"], dtype=np.int64)
            self._pair_n = data["pair_n"]
            self._triples = np.cumsum(data["triples"], dtype=np.int64)
            self._triple_n = data["triple_n"]
        self._index = {c: i for i, c in enumerate(chars)}
        self._size = len(chars)
        self._total = float(self._one.sum())
        self.score = lru_cache(maxsize=20_000)(self._score)
        self.fit = lru_cache(maxsize=20_000)(self._fit)

    def code(self, char: str) -> int:
        """Số của chữ trong bảng. Chữ của tiếng đó mà bảng không có là -1, mọi thứ khác (số, chữ
        Latin, dấu câu) là số của dấu cách."""
        return self._index.get(char, -1) if _is_script(char, self._name) else self._index[" "]

    @staticmethod
    def _find(keys: np.ndarray, counts: np.ndarray, key: int) -> tuple[int, float]:
        at = int(np.searchsorted(keys, key))
        if at < len(keys) and keys[at] == key:
            return at, math.exp(counts[at] / 8.0)
        return -1, 0.0

    def _score(self, a: int, b: int, c: int) -> float:
        """log P(c | a, b), pha dần xuống cụm hai chữ rồi một chữ khi gặp ít."""
        p = ((self._one[c] if c >= 0 else 0.0) + 0.5) / self._total
        if b >= 0:
            count = self._find(self._pairs, self._pair_n, b * self._size + c)[1] if c >= 0 else 0.0
            p = (count + _SMOOTH * p) / (self._one[b] + _SMOOTH)
            if a >= 0:
                at, seen = self._find(self._pairs, self._pair_n, a * self._size + b)
                if at >= 0:
                    count = (
                        self._find(self._triples, self._triple_n, at * self._size + c)[1]
                        if c >= 0
                        else 0.0
                    )
                    p = (count + _SMOOTH * p) / (seen + _SMOOTH)
        return math.log(p)

    def _fit(self, a: int, b: int, c: int) -> float:
        """Như _score nhưng nghiêng hẳn về cụm ba chữ, dù cụm đó hiếm: để hỏi "có ai viết thế này
        không" khi chỉ so vài chữ nhìn giống nhau (look_alike.py), không cần điểm của model."""
        p = ((self._one[c] if c >= 0 else 0.0) + 0.5) / self._total * 0.02
        if b >= 0:
            count = self._find(self._pairs, self._pair_n, b * self._size + c)[1] if c >= 0 else 0.0
            p += 0.28 * count / (self._one[b] + 1)
            if a >= 0:
                at, seen = self._find(self._pairs, self._pair_n, a * self._size + b)
                if at >= 0 and c >= 0:
                    count = self._find(self._triples, self._triple_n, at * self._size + c)[1]
                    p += 0.7 * count / (seen + 3)
        return math.log(p)


@lru_cache(maxsize=4)
def table_for(lang: str) -> CharTable:
    name = _TABLES[lang]
    return CharTable(Path(__file__).with_name(f"cum_chu_{name}.npz"), name)


def best_path(table: CharTable, steps: list[list[tuple[int, float]]]) -> tuple[int, ...]:
    """Mỗi vị trí có vài lựa chọn (số của chữ trong bảng, điểm của model). Trả về lựa chọn thứ mấy
    ở từng vị trí để tổng điểm của model và của bảng đếm cao nhất."""
    space = table.code(" ")
    beam: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {(space, space): (0.0, ())}
    for options in steps:
        grown: dict[tuple[int, int], tuple[float, tuple[int, ...]]] = {}
        for (a, b), (value, path) in beam.items():
            for at, (code, seen) in enumerate(options):
                total = value + seen + WEIGHT * table.score(a, b, code)
                old = grown.get((b, code))
                if old is None or old[0] < total:
                    grown[b, code] = (total, (*path, at))
        beam = dict(sorted(grown.items(), key=lambda kv: -kv[1][0])[:_BEAM])
    return max(beam.values(), key=lambda v: v[0])[1]


def char_runs(index: np.ndarray) -> list[tuple[int, int]]:
    """Các dãy ô liền nhau cùng một chữ (đầu, cuối), không kể ô trống: mỗi dãy là một chữ."""
    edges = np.flatnonzero(np.diff(index)) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [len(index)]))
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True) if index[s] != 0]


def likely(probs: np.ndarray) -> list[tuple[int, float]]:
    """Các chữ khả dĩ nhất trong những ô của một chữ, kèm độ chắc."""
    best = probs.max(axis=0)
    found = np.argpartition(best, -_KEEP)[-_KEEP:] if len(best) > _KEEP else range(len(best))
    return [(int(c), float(best[c])) for c in found if c != 0 and best[c] >= MIN_PROB]


class CharSense:
    """Sửa đầu ra của bước nhận chữ cho một tiếng. `chars` là bảng chữ của model (0 là ô trống)."""

    def __init__(self, lang: str, chars: list[str]) -> None:
        name = _TABLES[lang]
        self._table = table_for(lang)
        plain: dict[int, str] = {}
        if name == "zh":  # bảng đếm viết chữ giản thể: chữ phồn thể tra theo chữ giản thể của nó
            from dichtat.engines.translate.hachimi_mt import _simplified

            plain = _simplified()
        self._script = np.array([_is_script(c, name) for c in chars], dtype=bool)
        self._codes = [self._table.code(c.translate(plain)) for c in chars]

    def fix(self, index: np.ndarray, top: np.ndarray, probs: np.ndarray) -> None:
        """Đổi tại chỗ `index` (chữ chắc nhất ở mỗi ô của một dòng). `top` là độ chắc của các chữ
        đó, `probs` là độ chắc của mọi chữ (ô x chữ)."""
        runs = char_runs(index)
        doubt = [self._script[index[s]] and top[s:e].max() < SURE for s, e in runs]
        if not any(doubt):
            return
        options = [
            self._options(probs[s:e], int(index[s])) if unsure else [(int(index[s]), 0.0)]
            for (s, e), unsure in zip(runs, doubt, strict=True)
        ]
        path = best_path(self._table, [[(self._codes[c], p) for c, p in opts] for opts in options])
        best = [opts[at][0] for opts, at in zip(options, path, strict=True)]
        for (s, e), char in zip(runs, best, strict=True):
            # Trùng chữ sát bên cạnh thì CTC gộp hai chữ làm một: giữ chữ cũ.
            if char == index[s] or (s and index[s - 1] == char):
                continue
            if e < len(index) and index[e] == char:
                continue
            index[s:e] = char

    def _options(self, probs: np.ndarray, now: int) -> list[tuple[int, float]]:
        out = [(c, math.log(p)) for c, p in likely(probs) if self._script[c]]
        return out if any(c == now for c, _ in out) else [(now, 0.0)]


_state = threading.local()


@contextmanager
def recording() -> Iterator[list[tuple[np.ndarray, np.ndarray]]]:
    """Ghi lại đầu ra của model cho từng dòng (chữ chắc nhất ở mỗi ô, độ chắc của mọi chữ) theo
    thứ tự RapidOCR đọc. Trong khối này không chọn lại chữ (two_readers.py tự làm việc đó)."""
    before = getattr(_state, "rows", None)
    _state.rows = rows = []
    try:
        yield rows
    finally:
        _state.rows = before


@contextmanager
def plain_reading() -> Iterator[None]:
    """Trong khối này model đọc như chưa có bảng đếm (chỉ luồng đang gọi)."""
    before = getattr(_state, "off", False)
    _state.off = True
    try:
        yield
    finally:
        _state.off = before


def plain_reading_on() -> bool:
    return getattr(_state, "off", False)


def use_char_sense(engine: Any, lang: str) -> bool:
    """Gắn vào bước nhận chữ của RapidOCR 3.10, ngay khi nó nạp model nhận chữ. Bản RapidOCR khác
    không có bước này, hoặc thiếu bảng đếm: đọc như cũ."""
    load = getattr(engine, "_load_rec_model", None)
    if lang not in _TABLES or not callable(load):
        return False
    lock = threading.Lock()
    done: list[Any] = []

    def load_and_attach() -> Any:
        rec = load()
        with lock:
            if not any(rec is r for r in done):
                done.append(rec)
                _attach(rec, lang)
        return rec

    engine._load_rec_model = load_and_attach
    return True


def _attach(rec: Any, lang: str) -> None:
    session = getattr(rec, "session", None)
    chars = getattr(getattr(rec, "postprocess_op", None), "character", None)
    plain = getattr(session, "infer_argmax", None)
    if not chars or not callable(plain):
        log.info("Bản RapidOCR này không cho xem các chữ khả dĩ: đọc như thường")
        return
    try:
        sense = CharSense(lang, list(chars))
    except (OSError, KeyError, ValueError) as e:
        log.warning("Không nạp được bảng cụm chữ %s: %s", lang, e)
        return

    def infer(batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if plain_reading_on():
            return plain(batch)
        probs = np.asarray(session(batch))
        if probs.ndim != 3 or probs.shape[2] != len(chars):
            return probs.argmax(axis=-1), probs.max(axis=-1)
        index, top = probs.argmax(axis=2), probs.max(axis=2)
        rows = getattr(_state, "rows", None)
        if rows is not None:
            rows.extend(zip(index, probs, strict=True))
            return index, top
        for row in range(len(probs)):
            sense.fix(index[row], top[row], probs[row])
        return index, top

    session.infer_argmax = infer
