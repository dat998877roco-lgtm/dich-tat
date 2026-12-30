"""Hình phím bấm cạnh tên nút trong game: "[E] Open", "(A) 確認", "뒤로 [Esc]".

OCR đọc luôn cái phím vào dòng chữ, có lúc đọc sai ("回ポーズ", "② Skip"), nên bảng chữ giao diện
(context/ui_words.py) không nhận ra, model phải dịch cả chữ thừa, và khung bản dịch che mất hình
phím. Ở đây cắt phần phím ra khỏi dòng: chữ còn lại đúng bằng tên nút, khung thu về phần chữ, hình
phím vẫn nằm nguyên trên màn hình. Cắt nhầm thì phần bị cắt cũng chỉ là không được dịch.

Ý tưởng tách phím khỏi dòng chữ: DanteTL (github.com/nhmelo/danteTL, ocr/key_prompts.py, giấy phép
Apache-2.0); cách làm ở đây viết riêng, dựa vào bảng chữ giao diện và khe trống trong ảnh.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from dichtat.core.models import OcrLine, Rect

_NAMES = (
    "esc tab shift ctrl alt space enter del lmb rmb mmb lb rb lt rt l1 r1 l2 r2 l3 r3 zl zr ls rs"
).split()
_WHOLE = set(_NAMES)
# Khung cắt để đọc lại có thể xén mất nửa cái phím: "sc", "hift" ở đầu dòng, "Esc" còn "Es" ở cuối.
_HEADS = {n[i:] for n in _NAMES for i in range(len(n))}
_TAILS = {n[:i] for n in _NAMES for i in range(1, len(n) + 1)}
_OPEN, _CLOSE = "[(<{【（〔|", "])>}】）〕|"
# Một phím vuông, phím có hình bị đọc thành chữ Hán, chữ Hàn trông giống khung.
_BOXES = frozenset("回囚囗口日曰田ㅁㄴㄷㅇㄹ")
# Dấu câu là lời nói ("Jump!", "- Next"), "I" là đại từ ("I agree"): không phải phím.
_SPEECH = frozenset(".,:;!?…·。、，！？：；-–—~\"'“”‘’「」『』i")
MAX_KEY = 7  # ký tự, kể cả dấu ngoặc
MIN_GAP = 0.12  # khe trống giữa phím và chữ, tính theo chiều cao dòng


def _is_key(piece: str, names: set[str]) -> bool:
    core = piece.strip().strip(_OPEN + _CLOSE + " ").lower()
    if core and all(c in _SPEECH for c in core):
        return False
    if len(core) <= 1:
        plain = core.isascii() or core.isdigit() or not core.isalnum()  # "①" cũng là isdigit
        return not core or plain or core in _BOXES
    if core in names:
        return True
    # "②", "⑦", "ㄴ2": số trong vòng tròn, chữ cái đọc lệch kèm số.
    return len(core) == 2 and (core[0] in _BOXES or core[0] in "lr") and core[1].isdigit()


def split_key(text: str, is_label: Callable[[str], bool]) -> tuple[str, bool] | None:
    """(tên nút, phím nằm bên trái) nếu dòng là một phím kèm một tên nút có trong bảng."""
    s = " ".join(text.split())
    if is_label(s):
        return None
    for cut in range(1, min(MAX_KEY, len(s) - 1) + 1):
        for left in (True, False):
            key, label = (s[:cut], s[cut:]) if left else (s[-cut:], s[:-cut])
            inner = (key[-1:] + label[:1]) if left else (label[-1:] + key[:1])
            if re.fullmatch(r"[A-Za-z]{2}", inner):  # giữa một từ: "Ropen", "Mapa"
                continue
            if not left and key.strip().isdecimal():  # "Level 5", "목표 2": con số của chính nhãn
                continue
            label = label.strip()
            if label and _is_key(key, _HEADS if left else _TAILS) and is_label(label):
                return label, left
    return None


def _units(text: str) -> float:
    """Bề ngang ước chừng của chữ, tính theo chiều cao chữ."""
    return sum(0.3 if c == " " else 0.6 if ord(c) < 0x250 else 1.0 for c in text)


def _gap(bgra: np.ndarray, label: str, key: str, left: bool) -> tuple[int, int] | None:
    """Khe trống (cột đầu, cột cuối) giữa phím và chữ trong ảnh của dòng."""
    h, w = bgra.shape[:2]
    if h < 8 or w < 2 * h:
        return None
    gray = bgra[..., :3].astype(np.int16).mean(axis=2)
    base = np.median(np.concatenate((gray[0], gray[-1])))
    diff = np.abs(gray - base)
    top = np.percentile(diff, 98)
    if top < 25:
        return None
    inked = (diff > 0.45 * top).sum(axis=0) >= max(1, round(0.05 * h))
    edges = np.flatnonzero(np.diff(np.concatenate(([1], inked.astype(np.int8), [1]))))
    want = w * _units(label) / (_units(label) + max(1.3, _units(key)))
    best, score = None, 0.0
    for a, b in edges.reshape(-1, 2).tolist():
        if a == 0 or b == w or b - a < MIN_GAP * h:
            continue
        size = w - b if left else a
        off = abs(size - want)
        if off > max(1.2 * h, 0.25 * w) or not 0.5 * h <= w - size - (b - a) <= 4.5 * h:
            continue
        s = (b - a) / h - 0.25 * off / h
        if best is None or s > score:
            best, score = (a, b), s
    return best


def _trim(line: OcrLine, bgra: np.ndarray, is_label: Callable[[str], bool]) -> OcrLine:
    if len(line.text) > 40 or line.rect.w < 1.5 * line.rect.h:
        return line
    found = split_key(line.text, is_label)
    if found is None:
        return line
    label, left = found
    s = " ".join(line.text.split())
    key = (s[: -len(label)] if left else s[len(label) :]).strip()
    gap, r = _gap(bgra, label, key, left), line.rect
    if gap is None:
        # Khung OCR đã xén mất phím, chỉ còn một mẩu viền đọc thành ")", "回": bỏ mẩu đó thôi.
        scrap = key in _BOXES or not any(c.isalnum() for c in key)
        return replace(line, text=label) if scrap else line
    rect = Rect(r.x + gap[1], r.y, r.w - gap[1], r.h) if left else Rect(r.x, r.y, gap[0], r.h)
    return replace(line, text=label, rect=rect)


def _beside(a: Rect, b: Rect) -> bool:
    """Hai khung cùng hàng và sát nhau."""
    h = max(a.h, b.h)
    gap = max(a.x, b.x) - min(a.right, b.right)
    return abs(a.center_y - b.center_y) <= 0.4 * h and -0.3 * h <= gap <= 1.2 * h


def without_keys(
    lines: Sequence[OcrLine],
    crop: Callable[[Rect], np.ndarray | None],
    is_label: Callable[[str], bool],
) -> list[OcrLine]:
    """Bỏ hình phím khỏi các dòng là tên nút. `crop(khung)`: ảnh của khung đó, None nếu nằm ngoài
    khung hình."""
    out = []
    for line in lines:
        # Dòng đã có hình phím giữa câu (core/inline_icons.py) là câu, không phải tên nút.
        # Dòng nghiêng: cắt khung ngang thì sai chỗ.
        part = None if line.icons or line.tilt else crop(line.rect)
        out.append(line if part is None else _trim(line, part, is_label))
    # Phím đọc thành một dòng riêng, đứng sát tên nút: để riêng thì bước gom dòng nối lại.
    labels = [ln.rect for ln in out if is_label(ln.text)]
    return [
        ln
        for ln in out
        if len(ln.text) > MAX_KEY
        or is_label(ln.text)
        or not _is_key(ln.text, _WHOLE)
        or not any(_beside(ln.rect, r) for r in labels)
    ]
