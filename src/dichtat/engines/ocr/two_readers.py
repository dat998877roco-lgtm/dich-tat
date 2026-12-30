"""Đọc mỗi dòng chữ Hàn bằng hai model rồi ghép lại.

Hai model chữ Hàn sai ở chỗ khác nhau: PP-OCRv6 (Beeam9) giữ dấu cách và đọc tên riêng tốt hơn,
PP-OCRv5 của PaddleOCR đọc chữ đậm, chữ có bóng trên tranh tốt hơn. Ở mỗi chữ, lấy những chữ mà cả
hai thấy giống, nhân độ chắc của hai bên, chấm thêm theo bảng cụm chữ (char_sense.py) rồi chọn dãy
có điểm cao nhất. Dấu cách theo model chính.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
from dataclasses import replace
from difflib import SequenceMatcher
from typing import Any

import numpy as np

from dichtat.engines.ocr.char_sense import (
    best_path,
    char_runs,
    likely,
    plain_reading_on,
    recording,
    table_for,
)

log = logging.getLogger(__name__)

Guess = dict[str, float]  # chữ khả dĩ ở một vị trí -> độ chắc

_CERTAIN = 0.98  # mọi chữ trong dòng chắc từ chừng này: không cần đọc lại
_LEAST = 2e-3  # chữ khả dĩ dưới chừng này sau khi ghép: bỏ cho nhanh
_UNSEEN = 1e-3  # model không nghĩ tới chữ này
_LONE = 0.6  # chữ chỉ một model đọc ra: giữ khi model đó chắc trung bình từ chừng này


def guesses(index: np.ndarray, probs: np.ndarray, chars: list[str]) -> list[Guess]:
    return [{chars[c]: p for c, p in likely(probs[s:e])} for s, e in char_runs(index)]


def _top(guess: Guess) -> str:
    return max(guess, key=lambda c: guess[c])


def _sure(part: list[Guess]) -> float:
    return math.exp(sum(math.log(max(g.values())) for g in part) / len(part))


def _both(a: Guess, b: Guess) -> Guess:
    mixed = {
        c: math.sqrt(max(a.get(c, 0.0), _UNSEEN) * max(b.get(c, 0.0), _UNSEEN)) for c in {**a, **b}
    }
    total = sum(mixed.values())
    return {c: p / total for c, p in mixed.items()}


def merge(main: list[Guess], other: list[Guess], lang: str) -> str:
    """Chữ của một dòng từ hai lần đọc. `main` quyết định chỗ có dấu cách."""
    a = [g for g in main if _top(g) != " "]
    b = [g for g in other if _top(g) != " "]
    spaces: set[int] = set()  # có dấu cách ngay trước chữ thứ mấy của `a`
    seen = 0
    for guess in main:
        if _top(guess) == " ":
            spaces.add(seen)
        else:
            seen += 1
    line: list[tuple[int, Guess]] = []
    matcher = SequenceMatcher(None, [_top(g) for g in a], [_top(g) for g in b], autojunk=False)
    for _tag, a0, a1, b0, b1 in matcher.get_opcodes():
        mine, theirs = a[a0:a1], b[b0:b1]
        if len(mine) == len(theirs):
            part = [_both(x, y) for x, y in zip(mine, theirs, strict=True)]
        elif not theirs:
            part = mine if not b or _sure(mine) > _LONE else []
        elif not mine:
            part = theirs if _sure(theirs) > _LONE else []
        else:
            part = mine if _sure(mine) >= _sure(theirs) else theirs
        last = max(a0, a1 - 1)
        line += [(min(a0 + i, last), guess) for i, guess in enumerate(part)]
    steps: list[Guess] = []
    for at, guess in line:
        if at in spaces and steps:
            spaces.discard(at)
            steps.append({" ": 1.0})
        steps.append(guess)
    if not steps:
        return ""
    table = table_for(lang)
    options = [[(c, p) for c, p in g.items() if p >= _LEAST] for g in steps]
    path = best_path(table, [[(table.code(c), math.log(p)) for c, p in opts] for opts in options])
    return "".join(opts[at][0] for opts, at in zip(options, path, strict=True)).strip()


def _reading_order(images: list[np.ndarray]) -> list[int]:
    """RapidOCR đọc dòng hẹp trước, dòng rộng sau (cùng phép xếp như trong TextRecognizer)."""
    return np.argsort(np.array([im.shape[1] / float(im.shape[0]) for im in images])).tolist()


class TwoReaders:
    """Đứng thay bước nhận chữ của RapidOCR. `other()` trả về bước nhận chữ của model thứ hai, hoặc
    None khi chưa tải xong; lúc đó, hay khi có gì khác thường, dùng riêng model chính."""

    def __init__(self, main: Any, other: Callable[[], Any], lang: str) -> None:
        self._main = main
        self._other = other
        self._lang = lang

    def __getattr__(self, name: str) -> Any:
        return getattr(self._main, name)

    def __call__(self, args: Any) -> Any:
        if plain_reading_on() or getattr(args, "return_word_box", False):
            return self._main(args)
        other = self._other()
        if other is None:
            return self._main(args)
        with recording() as rows:
            result = self._main(args)
        images = [args.img] if isinstance(args.img, np.ndarray) else list(args.img)
        if not len(rows) == len(images) == len(result.txts):
            log.debug("RapidOCR đọc theo cách khác: chỉ dùng model chính")
            return self._main(args)
        chars = self._main.postprocess_op.character
        first = {
            at: guesses(index, probs, chars)
            for at, (index, probs) in zip(_reading_order(images), rows, strict=True)
        }
        again = [
            at
            for at, line in first.items()
            if line and min(max(g.values()) for g in line) < _CERTAIN
        ]
        if not again:
            return result
        crops = [images[at] for at in again]
        with recording() as rows:
            other(replace(args, img=crops))
        if len(rows) != len(crops):
            return self._main(args)
        chars = other.postprocess_op.character
        texts = list(result.txts)
        for at, (index, probs) in zip(_reading_order(crops), rows, strict=True):
            texts[again[at]] = merge(first[again[at]], guesses(index, probs, chars), self._lang)
        result.txts = tuple(texts)
        return result


def add_second_reader(engine: Any, other: Callable[[], Any], lang: str) -> None:
    """Cho `engine` (RapidOCR 3.10) đọc cùng model thứ hai. Gọi sau use_char_sense."""
    load = getattr(engine, "_load_rec_model", None)
    if not callable(load):
        return
    engine._load_rec_model = lambda: TwoReaders(load(), other, lang)
