"""Chữ trong game vừa dời chỗ (cuộn danh sách, bảng trượt, khung thoại trôi theo máy quay): tìm nó ở
gần đó bằng ảnh, để bản dịch đi theo ngay mà không phải xoá rồi đợi OCR đọc lại.

Trang web có cách riêng (core/scroll.py: cả trang trôi cùng một đoạn). Trong game chỉ một phần màn
hình di chuyển, mỗi thứ một hướng, nên tìm riêng từng vùng chữ. Ý tưởng từ
StevenLi-phoenix/liveTranslation (MIT): giữ ảnh của chữ lúc đọc, so khớp quanh chỗ cũ; và từ
mortrop/glossover (MIT): thử lại đoạn dời của chữ khác. Mã viết riêng.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from dichtat.core.models import Rect
from dichtat.core.tracker import overlap

REACH = 220  # tìm xa nhất chừng này điểm ảnh quanh chỗ cũ
SCALE = 0.5  # tìm trên ảnh thu nhỏ, rồi chỉnh lại trên ảnh gốc
FOUND = 0.8  # nét chữ giống từ mức này mới coi là đúng chữ đó
PART = 0.2  # khúc nào cũng không được kém cả dòng quá mức này: "Potion x3" khác "Potion x5"
ROUGH = 0.4  # trên ảnh thu nhỏ: chữ nhỏ lệch nửa điểm ảnh cũng chỉ còn giống chừng này
PEAKS = 3  # số chỗ trên ảnh thu nhỏ được xem lại bằng ảnh gốc
FAINT = 0.3  # chỗ có nét chìm hơn chữ gốc quá mức này (so độ lệch chuẩn) coi như không có chữ
GROUP_FOUND, GROUP_PART = 0.7, 0.3  # chữ khác vừa dời đúng đoạn đó: cần ít bằng chứng hơn
LEAD = 0.08  # chỗ tốt nhất phải hơn chỗ tốt thứ hai chừng này, không thì không biết là chỗ nào
MARGIN = 12
SOFT = 1.0  # làm mềm nét: chữ trôi lệch nửa điểm ảnh thì viền chữ vẽ ra đã khác
CALM = 0.98  # các khúc giống nhất đạt mức này: nền và chữ đang đứng yên
INTACT = 0.93  # lúc đứng yên, khúc nào kém mức này là đã thành chữ khác
BROKEN = 0.4  # lúc nền động, khúc phải kém tới mức này, và kém các khúc kia chừng này
TAIL_GROWN = 0.15  # nét mới sau chữ đậm từ chừng này lần nét chữ
ZOOM = 0.08  # chữ phồng to, thu nhỏ tại chỗ tới mức này vẫn là chữ đó
MAX_TRIES = 6  # tìm từng ấy vùng mà không thấy vùng nào: cả màn hình đã đổi, thôi không tìm


@dataclass(frozen=True, slots=True)
class Look:
    """Ảnh một vùng chữ lúc vừa đọc: nét chữ (đã bỏ nền sáng tối chậm), cỡ thật và cỡ thu nhỏ."""

    full: np.ndarray
    small: np.ndarray
    mask: np.ndarray  # chỗ có nét chữ: nền trôi phía sau chữ không được tính
    tail: float | None  # độ đậm của nét ngay sau chữ, để biết chữ dài thêm
    numbered: bool = False  # chữ có con số: "Potion x3" và "Potion x5" gần như một ảnh


def _detail(gray: np.ndarray | Gray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
    """Nét chữ trong khung (x0, y0, x1, y1): bỏ phần sáng tối chậm. Làm mờ cả phần quanh khung rồi
    mới cắt, không thì nét ở mép khác nhau giữa lúc nhớ và lúc tìm."""
    left, top = max(0, x0 - MARGIN), max(0, y0 - MARGIN)
    wide = gray[top : y1 + MARGIN, left : x1 + MARGIN].astype(np.float32)
    wide = cv2.GaussianBlur(wide, (0, 0), SOFT) - cv2.GaussianBlur(wide, (0, 0), 4)
    return wide[y0 - top : y1 - top, x0 - left : x1 - left]


def _shrink(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)


class Gray:
    """Ảnh xám của khung hình, chỉ đổi màu phần được lấy ra. Đổi cả khung mỗi lần quét mất vài mili
    giây để xem mươi nhãn nhỏ (laptop 31/12: bản gộp tốn CPU hơn main 26%)."""

    __slots__ = ("_frame", "shape")

    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame
        self.shape = frame.shape[:2]

    def __getitem__(self, part: tuple[slice, slice]) -> np.ndarray:
        crop = np.ascontiguousarray(self._frame[part[0], part[1], :3])
        return cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.size else crop[:, :, 0]


def to_gray(frame: np.ndarray) -> np.ndarray | Gray:
    return frame if frame.ndim == 2 else Gray(frame)


def take_look(gray: np.ndarray | Gray, rect: Rect, text: str = "") -> Look | None:
    h, w = gray.shape
    if rect.x < 0 or rect.y < 0 or rect.right > w or rect.bottom > h or rect.w < 24 or rect.h < 10:
        return None
    detail = _detail(gray, rect.x, rect.y, rect.right, rect.bottom)
    if float(detail.std()) < 4:
        return None
    strength = np.abs(detail)
    core = (strength > np.percentile(strength, 70)).astype(np.uint8)
    mask = cv2.dilate(core, np.ones((3, 3), np.uint8)).astype(np.float32)
    return Look(detail, _shrink(detail), mask, _tail(gray, rect), any(c.isdigit() for c in text))


def _peaks(scores: np.ndarray, block: tuple[int, int]) -> list[tuple[int, int]]:
    """Các chỗ (x, y) điểm cao nhất, cách nhau ít nhất `block`."""
    rest = scores.copy()
    bx, by = block
    out: list[tuple[int, int]] = []
    while len(out) < PEAKS:
        _, best, _, (x, y) = cv2.minMaxLoc(rest)
        if best < ROUGH:
            break
        out.append((x, y))
        rest[max(0, y - by) : y + by + 1, max(0, x - bx) : x + bx + 1] = -1
    return out


def _match(area: np.ndarray, look: np.ndarray) -> np.ndarray:
    """Độ giống của `look` ở mọi chỗ trong `area`. Chỗ gần như phẳng thì 0: chia cho độ lệch chuẩn
    gần 0, chỗ trống nào cũng có thể ra điểm cao."""
    scores = cv2.matchTemplate(area, look, cv2.TM_CCOEFF_NORMED)
    h, w = look.shape
    power = cv2.boxFilter(area * area, -1, (w, h), anchor=(0, 0), borderType=cv2.BORDER_CONSTANT)
    scores[power[: scores.shape[0], : scores.shape[1]] < FAINT**2 * float((look * look).mean())] = 0
    return scores


def _alike(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    am = a * mask
    power = float((a * am).sum()) * float((b * b * mask).sum())
    return float((am * b).sum()) / (power**0.5 + 1e-6)


def _part_scores(look: Look, here: np.ndarray) -> Iterator[float]:
    """Độ giống của từng khúc chữ, bỏ khoảng trống giữa hai chữ."""
    full, mask = look.full, look.mask
    h, w = full.shape
    size = max(10, round(0.6 * h))
    strong = 0.35 * float((full * full * mask).sum()) / w
    for x in range(0, w - size // 2, size // 2):
        a, m = full[:, x : x + size], mask[:, x : x + size]
        if float((a * a * m).sum()) / a.shape[1] < strong:
            continue
        yield _alike(a, here[:, x : x + size], m)


def _parts_match(look: Look, here: np.ndarray, least: float) -> bool:
    """Khúc nào của chữ cũng giống, để không nhầm hai dòng chỉ khác một con số."""
    return all(score >= least for score in _part_scores(look, here))


def altered(look: Look, gray: np.ndarray | Gray, rect: Rect) -> bool:
    """Chữ ở `rect` đã đổi một phần: "Sound: On" thành "Sound: Off", "3/10" thành "4/10", "Ready"
    thành "Ready?". Nền đứng yên thì khúc không đổi giống y hệt nên lệch chút ít cũng thấy; nền đang
    động thì chỉ tính khi một khúc khác hẳn mà các khúc kia vẫn giống."""
    h, w = gray.shape
    if rect.x < 0 or rect.y < 0 or rect.right > w or rect.bottom > h:
        return False
    here = _detail(gray, rect.x, rect.y, rect.right, rect.bottom)
    if here.shape != look.full.shape:
        return False
    scores = sorted(_part_scores(look, here))
    if not scores:
        return False
    if scores[-(len(scores) // 4) - 1] < CALM:
        middle = scores[len(scores) // 2]
        return scores[0] < BROKEN and middle - scores[0] > BROKEN
    if scores[0] < INTACT:
        return True
    tail = _tail(gray, rect)
    if tail is None or look.tail is None:
        return False
    return tail - look.tail > TAIL_GROWN * float((look.full * look.full).mean())


def _tail(gray: np.ndarray | Gray, rect: Rect) -> float | None:
    """Độ đậm của nét ngay sau chữ, rộng bằng một chữ. None nếu ra ngoài khung hình."""
    x0, x1 = rect.right, rect.right + round(0.6 * rect.h)
    if x1 > gray.shape[1]:
        return None
    strokes = _detail(gray, x0, rect.y, x1, rect.bottom)
    return float((strokes * strokes).mean())


def _score_at(
    look: Look,
    gray: np.ndarray | Gray,
    rect: Rect,
    slack: int,
    found: float = FOUND,
    part: float = PART,
) -> tuple[float, int, int] | None:
    """Nét chữ giống tới đâu quanh `rect` (lệch tối đa `slack`), và độ lệch tốt nhất. None nếu ra
    ngoài khung hình hoặc có khúc không giống."""
    h, w = gray.shape
    x0, y0 = rect.x - slack, rect.y - slack
    x1, y1 = rect.right + slack, rect.bottom + slack
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    area = _detail(gray, x0, y0, x1, y1)
    scores = _match(area, look.full)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if best < ROUGH:
        return None
    # Chữ trôi lẻ nửa điểm ảnh: kéo ảnh về đúng chỗ rồi mới so từng khúc.
    fx = _fraction(scores[y], x)
    fy = _fraction(scores[:, x], y)
    turn = np.array([[1, 0, x + fx], [0, 1, y + fy]], np.float32)
    here = cv2.warpAffine(
        area,
        turn,
        (rect.w, rect.h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    best = _alike(look.full, here, look.mask)
    if best < found or not _parts_match(look, here, best - part):
        return None
    return best, x - slack, y - slack


def _fraction(scores: np.ndarray, i: int) -> float:
    """Phần lẻ (-0,5..0,5) của đỉnh parabol qua điểm cao nhất `i` và hai điểm cạnh nó."""
    if not 0 < i < len(scores) - 1:
        return 0.0
    lo, mid, hi = float(scores[i - 1]), float(scores[i]), float(scores[i + 1])
    bend = lo - 2 * mid + hi
    return 0.0 if bend > -1e-6 else max(-0.5, min(0.5, 0.5 * (lo - hi) / bend))


def find(look: Look, gray: np.ndarray | Gray, rect: Rect) -> tuple[float, int, int] | None:
    """(độ giống, dx, dy) của chữ `look` vốn nằm ở `rect`, None nếu không thấy hoặc không chắc."""
    h, w = gray.shape
    x0, y0 = max(0, rect.x - REACH), max(0, rect.y - REACH)
    x1, y1 = min(w, rect.right + REACH), min(h, rect.bottom + REACH)
    area = _shrink(_detail(gray, x0, y0, x1, y1))
    th, tw = look.small.shape
    if area.shape[0] <= th or area.shape[1] <= tw:
        return None
    found: list[tuple[float, int, int]] = []
    for x, y in _peaks(_match(area, look.small), (max(3, tw // 3), max(3, th // 2))):
        guess = Rect(x0 + round(x / SCALE), y0 + round(y / SCALE), rect.w, rect.h)
        exact = _score_at(look, gray, guess, 3) or _score_at(look, gray, guess, 0)
        if exact is not None:
            found.append((exact[0], guess.x + exact[1] - rect.x, guess.y + exact[2] - rect.y))
    found.sort(reverse=True)
    if not found or (len(found) > 1 and found[0][0] - found[1][0] < LEAD):
        return None
    return found[0]


def find_zoomed(look: Look, gray: np.ndarray | Gray, rect: Rect) -> tuple[float, int, int] | None:
    """Như `find`, cho chữ phồng to hoặc thu nhỏ quanh chỗ cũ (nút đang được chọn). Tìm riêng khúc
    đầu và khúc cuối dòng: hai khúc xa nhau thêm bao nhiêu thì chữ to lên bấy nhiêu."""
    gh, gw = gray.shape
    h, w = look.full.shape
    size = min(w // 3, 3 * h)  # khúc dài quá thì chính nó phồng lên cũng đã lệch
    rx, ry = round(ZOOM / 2 * w) + 3, round(ZOOM / 2 * h) + 3
    if rect.x < rx or rect.y < ry or rect.right + rx > gw or rect.bottom + ry > gh:
        return None
    area = _detail(gray, rect.x - rx, rect.y - ry, rect.right + rx, rect.bottom + ry)
    shifts = []
    for left in (0, w - size):
        scores = _match(area[:, left : left + size + 2 * rx], look.full[:, left : left + size])
        _, best, _, (x, y) = cv2.minMaxLoc(scores)
        if best < ROUGH:
            return None
        shifts.append((x - rx + _fraction(scores[y], x), y - ry + _fraction(scores[:, x], y)))
    (dx0, dy0), (dx1, dy1) = shifts
    zoom = 1 + (dx1 - dx0) / (w - size)
    if abs(zoom - 1) > ZOOM:
        return None
    # Điểm giữa dòng dời (dx, dy), các điểm khác giãn ra quanh nó.
    dx, dy = (dx0 + dx1) / 2, (dy0 + dy1) / 2
    left = rx + dx + (1 - zoom) * (w - 1) / 2
    top = ry + dy + (1 - zoom) * (h - 1) / 2
    here = cv2.warpAffine(
        area,
        np.array([[zoom, 0, left], [0, zoom, top]], np.float32),
        (w, h),
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    best = _alike(look.full, here, look.mask)
    if best < FOUND or not _parts_match(look, here, best - PART):
        return None
    return best, round(dx), round(dy)


def find_all(
    looks: dict[int, Look], gray: np.ndarray | Gray, rects: Sequence[tuple[int, Rect]]
) -> dict[int, tuple[int, int]]:
    """Độ dời của từng vùng trong `rects` (id, khung cũ trong khung hình). Chữ đi cùng nhau thì
    vùng sau thử độ dời của vùng trước đã, vừa nhanh vừa không nhầm hai dòng giống nhau. Chữ có con
    số chỉ được dời theo cách đó, không tự tìm: dễ nhận nhầm dòng chỉ khác con số."""
    found: list[tuple[float, int, Rect, tuple[int, int]]] = []
    steps: dict[tuple[int, int], None] = {}
    tries = 0
    known = [(looks[rid], rid, rect) for rid, rect in rects if rid in looks]
    for look, rid, rect in sorted(known, key=lambda k: (k[0].numbered, -k[2].area)):
        hit = None
        for dx, dy in steps:
            near = _score_at(look, gray, rect.offset(dx, dy), 2, GROUP_FOUND, GROUP_PART)
            if near is not None:
                hit = (near[0], dx + near[1], dy + near[2])
                break
        else:
            if look.numbered:
                continue
            if not steps and tries >= MAX_TRIES:
                break
            tries += 1
            # Tại chỗ trước: tìm xa có thể gặp một nút khác cùng chữ.
            hit = find_zoomed(look, gray, rect) or find(look, gray, rect)
        if hit is not None:
            step = hit[1:]
            steps.setdefault(step)
            found.append((hit[0], rid, rect.offset(*step), step))
    # Hai vùng cùng nhận một chỗ (dòng "Potion x3" đã cuộn mất, "Potion x5" còn): vùng giống hơn.
    out: dict[int, tuple[int, int]] = {}
    placed: list[Rect] = []
    for _, rid, target, step in sorted(found, key=lambda f: -f[0]):
        if all(overlap(target, other) < 0.3 for other in placed):
            placed.append(target)
            out[rid] = step
    return out
