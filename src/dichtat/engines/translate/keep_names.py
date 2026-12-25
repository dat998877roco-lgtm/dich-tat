"""Bản dịch nháp theo đúng bảng thuật ngữ và tên riêng đã nhớ.

Model dịch nháp (Marian) không nhận bảng thuật ngữ. Nó đọc tên riêng theo nghĩa từng chữ: 如月
(Kisaragi) thành "mặt trăng", 강태혁 (Kang Tae-hyuk) thành "cuộc cách mạng". Nhưng gặp một cái tên
lạ viết bằng chữ Latin thì nó chép nguyên sang bản dịch. Vì vậy: thay tên bằng một cái tên bịa trước
khi dịch, dịch xong thay lại bằng cách viết trong bảng.

Ý che thuật ngữ rồi trả lại có trong nhiều app dịch; mã ở đây viết riêng cho app.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence

# Tên bịa: không phải từ có nghĩa, không giống tên thật hay gặp.
STAND_INS = ("Zorin", "Kavex", "Tarkin", "Melvor", "Bradic", "Dovane")
# Ranh giới từ chỉ tính chữ Latin: "Elenaは" vẫn là tên Elena.
_LEFT, _RIGHT = r"(?<![0-9A-Za-zÀ-ỹ])", r"(?![0-9A-Za-zÀ-ỹ])"
_WIDE = re.compile(r"[\u2e80-\u9fff\uac00-\ud7a3\uf900-\ufaff]")

Used = list[tuple[str, str]]  # (tên bịa, cách viết trong bảng)


def terms(glossary: Mapping[str, str], known_names: Iterable[str] = ()) -> dict[str, str]:
    """Bảng thuật ngữ của người dùng, thêm các tên app tự nhớ (dạng "gốc => dịch")."""
    out = {}
    for line in known_names:
        src, sep, vi = line.partition(" => ")
        if sep:
            out[src.strip()] = vi.strip()
    out.update({k.strip(): v.strip() for k, v in glossary.items()})
    return {k: v for k, v in out.items() if v and len(k) >= 2}


def _pattern(term: str) -> str:
    body = re.escape(term)
    if _WIDE.search(term):
        return body
    if term[:1].islower():
        body = f"(?i:{body})"
    return rf"{_LEFT}{body}(?:e?s)?{_RIGHT}"  # "Healing Herbs" cũng là Healing Herb


def mask(text: str, names: Mapping[str, str]) -> tuple[str, Used]:
    """Thay các tên có trong `text`. Tên dài thay trước ("Dragon Temple" trước "Dragon")."""
    low = text.lower()
    here = [t for t in names if t.lower() in low]
    free = [s for s in STAND_INS if s.lower() not in low]
    if not here or not free:
        return text, []
    here.sort(key=len, reverse=True)
    groups = {f"t{i}": t for i, t in enumerate(here)}
    finder = re.compile("|".join(f"(?P<{g}>{_pattern(t)})" for g, t in groups.items()))
    given: dict[str, str] = {}

    def swap(m: re.Match[str]) -> str:
        term = groups[m.lastgroup]
        if term not in given:
            if len(given) == len(free):
                return m.group()  # quá nhiều tên trong một câu: phần còn lại để model tự dịch
            given[term] = free[len(given)]
        return given[term]

    masked = finder.sub(swap, text)
    return masked, [(stand_in, names[term]) for term, stand_in in given.items()]


def unmask(text: str, used: Used) -> str | None:
    """Trả tên về bản dịch. None khi model làm mất một cái tên."""
    for stand_in, vi in used:
        finder = re.compile(rf"{_LEFT}{stand_in}(?:'?s)?{_RIGHT}", re.IGNORECASE)
        if not finder.search(text):
            return None
        text = finder.sub(lambda m, vi=vi: vi[:1].upper() + vi[1:] if m.start() == 0 else vi, text)
    return text


def translate_keeping(
    texts: Sequence[str],
    names: Mapping[str, str],
    translate: Callable[[Sequence[str]], Sequence[str]],
) -> list[str]:
    """`translate(texts)`, nhưng các tên trong `names` giữ đúng cách viết của bảng."""
    if not names:
        return list(translate(texts))
    masked = [mask(t, names) for t in texts]
    out = list(translate([m for m, _ in masked]))
    lost = []
    for i, (_, used) in enumerate(masked):
        if not used:
            continue
        done = unmask(out[i], used)
        if done is None:
            lost.append(i)
        else:
            out[i] = done
    if lost:  # hiếm: dịch lại như không có bảng
        for i, text in zip(lost, translate([texts[i] for i in lost]), strict=True):
            out[i] = text
    return out
