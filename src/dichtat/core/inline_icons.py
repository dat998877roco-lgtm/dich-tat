"""Hình phím bấm, biểu tượng nằm giữa câu trong game: "Nhấn [hình phím] để mở bản đồ".

OCR bỏ qua hình, đọc nó thành chữ lạ, hay cắt câu làm đôi ở đó; bản dịch thì che mất hình nên người
chơi không biết bấm phím nào. Ở đây tìm hình trong hàng chữ, đọc lại chữ hai bên, nối thành một dòng
với ký tự ICON ở đúng chỗ. Không cần biết đó là phím gì: lúc hiện bản dịch vẽ lại chính hình đó.

Hình phím khác chữ ở chỗ cao hơn chữ cùng hàng, gần vuông trở lên và là một khối đặc hay có khung.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Callable, Sequence
from dataclasses import replace

import cv2
import numpy as np

from dichtat.core.models import InlineIcon, OcrLine, Rect, TextBlock, TextRegion
from dichtat.core.page_layout import text_units

ICON = "\ue000"  # giữ chỗ trong OcrLine.text; đổi thành [K1], [K2] khi gửi dịch

# Lệch nền từ chừng này trở lên (kênh lệch nhất) là nét chữ, hình. Phím xám trên nền tối chỉ lệch
# hơn chục nấc, chữ trên tranh thì nét tranh lẫn vào ở mức thấp: xét lần lượt từ mức cao xuống.
_CONTRASTS = (60, 26, 12)
_NOISE = 9.0  # nền lệch trung vị quá mức này là cảnh game, tranh rối: vệt nền dễ lẫn với hình
_BAND = 0.4  # xem cao hơn, thấp hơn dòng chữ chừng này lần chiều cao dòng
_AROUND = 2.5  # tìm hình cách đầu, cuối dòng tối đa chừng này lần chiều cao dòng
_TALLER = 1.17  # hình cao hơn cả hàng chữ ít nhất chừng này lần
_BOTH_SIDES = 0.12  # hình nhô khỏi chữ thường cả trên lẫn dưới ít nhất chừng này lần chữ
_BLUR = 2  # viền mềm quanh chữ nới khung ra chừng một điểm ảnh
_FILLED = 0.75  # các chữ bên trong trải ra từ chừng này phần khối thì khối chính là chữ
_NARROWEST, _WIDEST = 0.6, 4.0  # bề ngang so với chiều cao của hình
_SOLID = 0.45  # phần khung chữ nhật mà hình (kể cả lòng) chiếm
_CONVEX = 0.8  # phím, nút tròn, chuột là khối lồi; vài chữ dính nhau thì lồi lõm
_ENOUGH = 4  # chữ ít hơn thế thì không đo được chiều cao hàng chữ từ ảnh
_TIGHT = 0.8
_TALL = 0.7  # hình cao ít nhất chừng này lần khung dòng OCR trả về
_NEAR = 1.0  # hình cách chữ kế bên tối đa chừng này lần chiều cao dòng thì thuộc câu đó
_LABEL_UNITS = 7.0  # "[E] Mở cửa": hình đứng đầu một nhãn ngắn thì để nguyên trên màn hình
_KEPT = 0.5  # đọc lại mà mất quá nửa chữ thì bỏ, dùng bản đọc cũ
# Chữ Hàn, Nhật, Trung: dòng không có chữ này được coi là chữ Latin (cả khi có "•", "—").
_CJK = re.compile(r"[\u1100-\u11ff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff66-\uff9f]")


def _is_latin(text: str) -> bool:
    return _CJK.search(text) is None


_PARTICLE = re.compile(r"^(?:[をでとにはがも、，,.。]|[를을로와과은는이가]|으로)")
_GOES_ON = re.compile(rf"{_PARTICLE.pattern}|[a-z]")  # chữ sau hình nối tiếp một câu
# Chữ đọc được bên trong hình phím; dài hơn, hay là chữ Hán, Hàn từ hai chữ, thì đó là một nút.
_KEY_NAME = re.compile(
    r"[ -~]{1,5}|space(?:bar)?|escape|delete|insert|return|control|option|back ?space"
    r"|caps ?lock|num ?lock|page ?(?:up|down)|print ?screen|command|select|start",
    re.IGNORECASE,
)
_WORD = re.compile(r"[A-Za-z]+")
_KEYS = frozenset(
    "tab esc escape alt ctrl control shift space spacebar enter return delete del insert ins home "
    "end option command cmd back backspace caps lock num page up down print screen select start "
    "menu lmb rmb mmb".split()
)
_SENTENCE = re.compile(r"[.!?。！？]$")

Read = Callable[[np.ndarray], Sequence[OcrLine]]


def _same_row(a: Rect, b: Rect) -> bool:
    return min(a.bottom, b.bottom) - max(a.y, b.y) >= 0.5 * min(a.h, b.h)


def find_icons(frame: np.ndarray, row: Rect, latin: bool = True) -> list[Rect]:
    """Khung các hình nằm trên hàng chữ `row` (toạ độ trong `frame`), trái sang phải."""
    fh, fw = frame.shape[:2]
    dy, dx = round(_BAND * row.h), round(_AROUND * row.h)
    y0, y1 = max(0, row.y - dy), min(fh, row.bottom + dy)
    x0, x1 = max(0, row.x - dx), min(fw, row.right + dx)
    band = frame[y0:y1, x0:x1, :3]
    if band.shape[0] < 10 or band.shape[1] < 10:
        return []
    rim = np.concatenate([band[:2], band[-2:]])
    ground = np.median(rim, axis=0).astype(np.uint8)[None]
    size = min(255, 2 * row.h + 1) | 1
    ground = cv2.blur(cv2.medianBlur(ground, min(size, 2 * (band.shape[1] // 2) - 1)), (row.h, 1))
    off = cv2.absdiff(band, np.broadcast_to(ground, band.shape).copy()).max(axis=2)
    if float(np.median(off)) > _NOISE:
        return []
    layers = [_clusters(off > contrast, row, y0) for contrast in _CONTRASTS]
    # Ở mức thấp các chữ mềm nét dính nhau thành cả từ: đo chữ ở mức tách được nhiều chữ nhất.
    letters = max((_letters(c, band.shape[0], row) for _, c in layers), key=len)
    out: list[Rect] = []
    for labels, clusters in layers:
        if not latin:  # chữ Hán, Hàn, Nhật: nét rời nhau, đo ngay ở mức đang xét
            letters = _letters(clusters, band.shape[0], row)
        for x, y, w, h in _solid_shapes(labels, clusters, letters, row, latin):
            box = Rect(x0 + x, y0 + y, w, h)
            if not any(box.intersection(seen) for seen in out):
                out.append(box)
    return sorted(out, key=lambda b: b.x)


_Cluster = tuple[int, int, int, int, list[int]]  # trái, trên, phải, dưới, số hiệu các mảnh


def _clusters(mask: np.ndarray, row: Rect, y0: int) -> tuple[np.ndarray, list[_Cluster]]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    core0, core1 = row.y - y0 + 0.25 * row.h, row.bottom - y0 - 0.25 * row.h
    boxes = [
        [int(v) for v in stats[i][:4]] + [i]
        for i in range(1, count)
        if stats[i][4] >= 4 and stats[i][1] < core1 and stats[i][1] + stats[i][3] > core0
    ]
    return labels, _stack(boxes)


def _letters(clusters: Sequence[_Cluster], height: int, row: Rect) -> list[_Cluster]:
    """Các mảng cỡ một chữ. Mảng chạm mép dải là nét tranh nền, chữ dòng trên, dòng dưới."""
    return [c for c in clusters if c[1] > 0 and c[3] < height and c[3] - c[1] >= 0.3 * row.h]


def _solid_shapes(
    labels: np.ndarray,
    clusters: Sequence[_Cluster],
    letters: Sequence[_Cluster],
    row: Rect,
    latin: bool,
) -> list[tuple[int, int, int, int]]:
    """(x, y, w, h) của các khối cao hơn chữ cùng hàng."""
    out = []
    height, width = labels.shape
    for left, top, right, bottom, ids in clusters:
        w, h = right - left, bottom - top
        # Chạm mép dải đang xem: khung thoại, tranh nền, không phải hình trong câu.
        if top <= 0 or bottom >= height or left <= 0 or right >= width:
            continue
        inside = [c for c in letters if left <= (c[0] + c[2]) / 2 < right]
        others = [c for c in letters if c not in inside]
        if latin and _made_of(inside, left, top, right, bottom):
            if len(inside) > 1:
                continue  # vài chữ dính nhau
            _, top, _, bottom, _ = inside[0]  # bỏ viền mềm quanh khối rồi mới so với chữ
            h = bottom - top
        if h < max(_TALLER * _text_height(others, row), _TALL * row.h):
            continue
        if not _NARROWEST * h <= w <= _WIDEST * h or (
            latin and not _sticks_out(top, bottom, others)
        ):
            continue
        shape = np.isin(labels[top:bottom, left:right], ids).astype(np.uint8)
        outer, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        filled = cv2.drawContours(np.zeros_like(shape), outer, -1, 1, cv2.FILLED)
        points = np.concatenate([c.reshape(-1, 2) for c in outer])
        hull = cv2.fillConvexPoly(np.zeros_like(shape), cv2.convexHull(points), 1)
        if filled.mean() >= _SOLID and filled.sum() >= _CONVEX * hull.sum():
            out.append((left, top, w, h))
    return out


def _made_of(inside: Sequence[_Cluster], left: int, top: int, right: int, bottom: int) -> bool:
    """Các chữ bên trong trải gần kín khối thì khối chính là chữ đó. Chữ trên hình phím thì nhỏ hơn
    phím hẳn."""
    if not inside:
        return False
    wide = max(c[2] for c in inside) - min(c[0] for c in inside)
    tall = max(c[3] for c in inside) - min(c[1] for c in inside)
    return wide >= _FILLED * (right - left) and tall >= _FILLED * (bottom - top)


def _sticks_out(top: int, bottom: int, others: Sequence[_Cluster]) -> bool:
    """Hình phím đặt giữa hàng nên nhô ra cả trên lẫn dưới chữ thường. Chữ cái thì chỉ nhô một
    phía: "G", "d" đứng trên đường chân chữ, "g" thò xuống dưới. Khung dòng của Windows OCR ôm sát
    nét nên chỉ so chiều cao thì "R", "d" trong "Recommended" cũng thành hình."""
    if len(others) < _ENOUGH:
        return False  # không có gì để so: thà để nguyên câu còn hơn cắt mất chữ
    foot = float(np.median([c[3] for c in others]))  # đường chân chữ
    head = sorted(c[1] for c in others)[len(others) // 20]  # đỉnh chữ hoa, "d", "l"
    least = max(_BLUR, _BOTH_SIDES * (foot - head))
    return head - top >= least and bottom - foot >= least


def _text_height(others: Sequence[_Cluster], row: Rect) -> float:
    """Từ đỉnh tới đáy các chữ cùng hàng, bỏ vài chữ nhô ra. Ít chữ quá thì theo khung dòng."""
    if len(others) < _ENOUGH:
        return _TIGHT * row.h
    tops, bottoms = sorted(c[1] for c in others), sorted(c[3] for c in others)
    skip = round(0.15 * len(others))
    return bottoms[-1 - skip] - tops[skip]


def _stack(boxes: list[list[int]]) -> list[_Cluster]:
    """Gom các mảnh chồng lên nhau theo chiều dọc: bộ của một chữ, các phần của một hình."""
    out: list[_Cluster] = []
    for x, y, w, h, i in sorted(boxes):
        if out:
            left, top, right, bottom, ids = out[-1]
            if min(right, x + w) - max(left, x) >= 0.5 * min(right - left, w):
                out[-1] = (left, min(top, y), max(right, x + w), max(bottom, y + h), [*ids, i])
                continue
        out.append((x, y, x + w, y + h, [i]))
    return out


def join_icons(lines: Sequence[OcrLine], frame: np.ndarray, read: Read) -> list[OcrLine]:
    """Nối các mẩu chữ có hình xen giữa thành một dòng. `lines` và `frame` cùng gốc toạ độ;
    `read` đọc chữ trong một ảnh cắt. Hàng không có hình thì giữ nguyên."""
    left = sorted(lines, key=lambda ln: ln.rect.x)
    out: list[OcrLine] = []
    while left:
        row = [left.pop(0)]
        for line in list(left):
            last = row[-1].rect
            if _same_row(last, line.rect) and line.rect.x - last.right <= 2 * _AROUND * last.h:
                row.append(line)
                left.remove(line)
        area = row[0].rect
        for line in row[1:]:
            area = area.union(line.rect)
        latin = all(_is_latin(line.text) for line in row)
        icons = [i for i in find_icons(frame, area, latin) if not _is_button(i, row)]
        out += _join_row(row, icons, frame, read) if icons else row
    return out


def _is_button(icon: Rect, row: Sequence[OcrLine]) -> bool:
    """Khung có cả một nhãn bên trong ("下载", "Download") là nút bấm, không phải hình phím."""
    for line in row:
        inside = min(line.rect.right, icon.right) - max(line.rect.x, icon.x)
        text = line.text.strip()
        if inside >= 0.7 * line.rect.w and len(text) > 1 and not _KEY_NAME.fullmatch(text):
            return True
    return False


def _join_row(
    row: list[OcrLine], icons: list[Rect], frame: np.ndarray, read: Read
) -> list[OcrLine]:
    parts: list[OcrLine | Rect] = [*icons]
    for line in row:
        pieces = _cut(line, icons, frame, read)
        if pieces is None:
            return row
        parts += pieces
    parts.sort(key=lambda p: (p if isinstance(p, Rect) else p.rect).x)
    chains: list[list[OcrLine | Rect]] = []
    for part in parts:
        here = part if isinstance(part, Rect) else part.rect
        if chains:
            last = chains[-1][-1]
            before = last if isinstance(last, Rect) else last.rect
            touching = isinstance(part, Rect) or isinstance(last, Rect)
            if touching and here.x - before.right <= _NEAR * min(before.h, here.h):
                chains[-1].append(part)
                continue
        chains.append([part])
    # Hình không cạnh chữ nào: nhãn nằm trọn trong một ô màu ("HP"), không phải hình trong câu.
    alone = [chain for chain in chains if all(isinstance(p, Rect) for p in chain)]
    if alone:
        rest = [i for i in icons if not any(i in chain for chain in alone)]
        return _join_row(row, rest, frame, read) if rest else row
    return [line for chain in chains if (line := _one_line(chain)) is not None]


def _cut(
    line: OcrLine, icons: Sequence[Rect], frame: np.ndarray, read: Read
) -> list[OcrLine] | None:
    """Các mẩu của `line` nằm ngoài các hình, đọc lại từ ảnh. None: đọc lại hỏng."""
    r = line.rect
    hit = [i for i in icons if min(i.right, r.right) - max(i.x, r.x) > 0.15 * i.w]
    if not hit:
        return [line]
    pieces: list[OcrLine] = []
    edges = [r.x, *(x for i in hit for x in (i.x - 1, i.right + 1)), r.right]
    for x0, x1 in zip(edges[::2], edges[1::2], strict=True):
        x0, x1 = max(0, x0), min(frame.shape[1], x1)
        if x1 - x0 < 0.25 * r.h:
            continue
        crop = frame[max(0, r.y) : r.bottom, x0:x1, :3]
        pad = max(6, r.h // 2)
        framed = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        found = sorted(read(framed), key=lambda ln: ln.rect.x)
        text = " ".join(ln.text.strip() for ln in found).strip()
        if text:
            if _is_latin(line.text):
                text = _as_first_read(text, line.text, x0 > r.x, x1 < r.right)
            box = Rect(x0, r.y, x1 - x0, r.h)
            pieces.append(OcrLine(text, box, min(ln.confidence for ln in found), line.lang))
    kept = sum(text_units(p.text) for p in pieces)
    whole = r.w / max(1, r.w - sum(i.w for i in hit))
    if kept * whole < _KEPT * text_units(line.text) and len(line.text.strip()) > 2:
        return None
    if _is_latin(line.text) and _word_lost(line.text, [p.text for p in pieces]):
        return None
    return pieces


def _as_first_read(text: str, whole: str, cut_left: bool, cut_right: bool) -> str:
    """Mẩu đọc lại trên ảnh cắt sát hay lệch chữ ở rìa ("CONNECTIN", "CONNECTINB"): từ nào gần giống
    một từ của lần đọc cả câu thì lấy từ đó. Trừ từ kề chỗ cắt mà bị cụt ở đúng phía đó ("Settings"
    còn "ettings"): để _word_lost xét, vì có thể đã cắt mất chữ."""
    known = whole.split()
    words = text.split()
    for n, word in enumerate(words):
        if word in known or len(word) < 3:
            continue
        near = difflib.get_close_matches(word, known, 1, 0.8)
        if not near:
            continue
        glued = (n == 0 and cut_left and near[0].endswith(word)) or (
            n == len(words) - 1 and cut_right and near[0].startswith(word)
        )
        if not glued:
            words[n] = near[0]
    return " ".join(words)


def _word_lost(whole: str, pieces: Sequence[str]) -> bool:
    """Câu chữ Latinh đọc lại mà mất hay cụt một từ thường ("Settings" còn "ettings"): khối đã cắt
    là chữ, không phải hình phím. Tên phím, chữ đọc lạ từ hình thì mất là đúng."""
    left = [w for text in pieces for w in _WORD.findall(text)]
    for word in _WORD.findall(whole):
        if word in left:
            left.remove(word)
            continue
        # "LB", "RT", chữ đọc lạ từ hình: ngắn, viết hoa. "CONNECTING" thì là chữ thật.
        if len(word) < 2 or (word.isupper() and len(word) < 4) or word.lower() in _KEYS:
            continue
        near = difflib.get_close_matches(word, [w for w in left if w not in word], 1, 0.75)
        if not near:
            return True
        left.remove(near[0])
    return False


def _one_line(chain: list[OcrLine | Rect]) -> OcrLine | None:
    texts = [p for p in chain if isinstance(p, OcrLine)]
    if not texts:
        return None
    if len(texts) == len(chain):
        return texts[0]
    # Hình ở đầu, cuối dòng thường là biểu tượng của nút, ảnh đại diện: để nguyên trên màn hình.
    # Chỉ coi là trong câu khi chữ kế bên cho thấy câu nối qua nó.
    chain = list(chain)
    while isinstance(chain[0], Rect) and not _GOES_ON.match(texts[0].text.strip()):
        chain.pop(0)
    last = texts[-1].text.strip()
    if text_units(last) <= _LABEL_UNITS or _SENTENCE.search(last):
        while isinstance(chain[-1], Rect):
            chain.pop()
    if len(texts) == len(chain):
        return texts[0]
    rect = texts[0].rect
    for part in chain:
        rect = rect.union(part if isinstance(part, Rect) else part.rect)
    spaced = any(" " in p.text for p in texts) or all(p.text.isascii() for p in texts)
    text = ""
    for part in chain:
        piece = ICON if isinstance(part, Rect) else part.text.strip()
        glue = spaced and text and not _PARTICLE.match(piece)
        text += (" " if glue else "") + piece
    y = min(p.rect.y for p in texts)
    bottom = max(p.rect.bottom for p in texts)
    icons = tuple(p for p in chain if isinstance(p, Rect))
    return replace(
        texts[0],
        text=text,
        rect=Rect(rect.x, y, rect.w, bottom - y),
        confidence=min(p.confidence for p in texts),
        icons=icons,
    )


_MARK = re.compile(r"\s*[\[【［]\s*K\s*(\d{1,2})\s*[\]】］]\s*", re.IGNORECASE)
# Model dịch nháp có lúc bỏ dấu ngoặc: "Nhấn K1 để mở".
_BARE = re.compile(r"\s*(?<![\w\[])K(\d{1,2})(?!\w)\s*")
_SAME_PICTURE = 14.0  # ảnh hình lệch trung bình dưới mức này: vẫn hình đó (nhấp nháy, nền động)


def number_icons(block: TextBlock) -> TextBlock:
    """Đổi các ký tự ICON trong đoạn thành [K1], [K2]: model dịch giữ nguyên các dấu này. Khung
    đoạn nới ra cho trùm cả hình, để hình gốc được xoá trọn trước khi vẽ lại chỗ mới."""
    icons = [icon for line in block.lines for icon in line.icons]
    if not icons or block.text.count(ICON) != len(icons):
        return replace(block, text=block.text.replace(ICON, " ").strip()) if icons else block
    text = block.text
    for n in range(1, len(icons) + 1):
        text = text.replace(ICON, f"[K{n}]", 1)
    rect = block.rect
    for icon in icons:
        rect = rect.union(icon)
    return replace(block, text=text, rect=rect)


def cut_icon(frame: np.ndarray, rect: Rect) -> np.ndarray:
    """Ảnh RGBA của hình, phần nền quanh hình trong suốt."""
    part = frame[max(0, rect.y) : rect.bottom, max(0, rect.x) : rect.right, :3]
    corners = np.stack([part[0, 0], part[0, -1], part[-1, 0], part[-1, -1]]).astype(np.int16)
    ground = np.median(corners, axis=0)
    shape = (np.abs(part.astype(np.int16) - ground).max(axis=2) > _CONTRASTS[-1]).astype(np.uint8)
    outer, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    alpha = cv2.drawContours(np.zeros_like(shape), outer, -1, 255, cv2.FILLED)
    return np.dstack([part[..., ::-1], alpha])


def keep_icons(
    region: TextRegion, blocks: Sequence[TextBlock], frame: np.ndarray, at: Rect
) -> None:
    """Ghi vào `region` chỗ và ảnh các hình của đoạn chữ vừa đọc. `at`: chỗ `frame` trên màn hình.
    Hình đổi mà chữ không đổi (đổi phím, chuyển sang tay cầm) thì thay ảnh."""
    if "[K" not in region.source_text:
        region.icons = ()
        return
    for block in blocks:
        if block.text != region.source_text or block.rect.intersection(region.rect) is None:
            continue
        found = [icon for line in block.lines for icon in line.icons]
        fresh = []
        for n, icon in enumerate(found):
            picture = cut_icon(frame, icon.offset(-at.x, -at.y))
            place = icon.offset(-region.rect.x, -region.rect.y)
            if n < len(region.icons):
                old = region.icons[n]
                same = old.picture.shape == picture.shape and (
                    float(np.abs(old.picture.astype(np.int16) - picture).mean()) < _SAME_PICTURE
                )
                if same and old.place == place:
                    fresh.append(old)
                    continue
            fresh.append(InlineIcon(place, picture))
        if len(fresh) != len(region.icons) or any(
            a is not b for a, b in zip(fresh, region.icons, strict=True)
        ):
            region.icons = tuple(fresh)
        return


def split_marks(text: str, count: int) -> list[str | int]:
    """Bản dịch tách thành chữ và số thứ tự hình (từ 0). Hình model bỏ mất thì đặt lên đầu, dấu
    lặp lại hay thừa thì bỏ: người chơi luôn thấy đủ các phím."""
    parts: list[str | int] = []
    seen: set[int] = set()
    at = 0
    mark = _MARK if _MARK.search(text) else _BARE
    for found in mark.finditer(text):
        parts.append(text[at : found.start()])
        at = found.end()
        n = int(found[1]) - 1
        if 0 <= n < count and n not in seen:
            seen.add(n)
            parts.append(n)
    parts.append(text[at:])
    lost: list[str | int] = [n for n in range(count) if n not in seen]
    return [p for p in lost + parts if p != ""]
