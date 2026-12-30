"""Lập bảng đếm cụm chữ cho engines/ocr/char_sense.py từ văn bản Wikipedia.

    python tools/make_char_table.py ko wiki_ko.txt src/dichtat/engines/ocr/cum_chu_ko.npz

Tệp vào là văn bản thường, mỗi dòng một đoạn. Chữ phồn thể đổi sang giản thể trước khi đếm.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dichtat.engines.ocr.char_sense import _is_script  # noqa: E402

LEAST = {"ko": (5, 20), "ja": (5, 20), "zh": (10, 50)}  # cụm hai, ba chữ gặp ít hơn thì bỏ


def count(lang: str, path: Path) -> tuple[Counter[str], Counter[str], Counter[str]]:
    plain: dict[int, str] = {}
    if lang == "zh":
        from dichtat.engines.translate.hachimi_mt import _simplified

        plain = _simplified()
    ones: Counter[str] = Counter()
    pairs: Counter[str] = Counter()
    triples: Counter[str] = Counter()
    with path.open(encoding="utf-8") as f:
        for line in f:
            text = "".join(c if _is_script(c, lang) else " " for c in line.translate(plain))
            text = f" {' '.join(text.split())} "
            ones.update(text)
            pairs.update(map("".join, zip(text, text[1:], strict=False)))
            triples.update(map("".join, zip(text, text[1:], text[2:], strict=False)))
    return ones, pairs, triples


def save(
    lang: str, ones: dict[str, int], pairs: dict[str, int], triples: dict[str, int], out: Path
) -> None:
    least2, least3 = LEAST[lang]
    pairs = {k: n for k, n in pairs.items() if n >= least2}
    triples = {k: n for k, n in triples.items() if n >= least3 and k[:2] in pairs}
    chars = sorted({" ", *(c for k in pairs for c in k), *(c for k in triples for c in k)})
    index = {c: i for i, c in enumerate(chars)}
    size = len(chars)

    def level(n: int) -> int:
        return min(255, round(float(np.log(n)) * 8))

    two = sorted((index[k[0]] * size + index[k[1]], level(n)) for k, n in pairs.items())
    at = {key: i for i, (key, _) in enumerate(two)}
    three = sorted(
        (at[index[k[0]] * size + index[k[1]]] * size + index[k[2]], level(n))
        for k, n in triples.items()
    )
    np.savez_compressed(
        out,
        chars=np.array("".join(chars)),
        one=np.array([level(max(1, ones.get(c, 1))) for c in chars], dtype=np.uint8),
        pairs=np.diff(np.array([k for k, _ in two], dtype=np.int64), prepend=0).astype(np.uint32),
        pair_n=np.array([n for _, n in two], dtype=np.uint8),
        triples=np.diff(np.array([k for k, _ in three], dtype=np.int64), prepend=0).astype(
            np.uint32
        ),
        triple_n=np.array([n for _, n in three], dtype=np.uint8),
    )
    print(f"{out}: {size} chữ, {len(two)} cụm hai, {len(three)} cụm ba, {out.stat().st_size} byte")


if __name__ == "__main__":
    save(sys.argv[1], *count(sys.argv[1], Path(sys.argv[2])), Path(sys.argv[3]))
