"""Chữ gốc căn trái, căn giữa hay căn phải, để bản dịch vẽ đúng kiểu đó.

Bản dịch dài ngắn khác câu gốc nên khi tự xuống dòng phải biết căn theo đâu: phụ đề, bong bóng
thoại, hộp thông báo thường căn giữa; đoạn văn, danh sách căn trái. Ý tưởng so độ lệch mép trái,
tâm, mép phải của các dòng lấy từ JianuoZhu/Gloss (MIT); ngưỡng ở đây chặt hơn, chưa
chắc thì trả về None: lớp vẽ căn trái, vì đoạn văn bị vẽ căn giữa khó đọc hơn phụ đề bị vẽ căn
trái; riêng truyện tranh thì căn giữa.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from statistics import median

from dichtat.core.models import OcrLine, Rect

LEFT, CENTER, RIGHT = "left", "center", "right"

EDGE_TOL = 0.35  # các dòng coi là thẳng nhau: lệch tối đa bấy nhiêu lần chiều cao dòng
STRAIGHT = 0.2  # mép trái thẳng thật (đoạn văn in): lệch nhỏ hơn mức này
COLUMN_GAP = 4.0  # nhãn cùng cột cách nhau tối đa bấy nhiêu lần chiều cao nhãn
RAGGED = 0.6  # mép trái phải so le hơn mức này thì mới hết là căn trái


def _rows(lines: Sequence[OcrLine]) -> list[Rect]:
    """Khung từng hàng chữ: OCR hay cắt một hàng thành vài mẩu, gộp lại trước khi so mép."""
    rows: list[Rect] = []
    for rect in sorted((ln.rect for ln in lines if ln.text.strip()), key=lambda r: r.center_y):
        if rows and abs(rows[-1].center_y - rect.center_y) < 0.5 * min(rows[-1].h, rect.h):
            rows[-1] = rows[-1].union(rect)
        else:
            rows.append(rect)
    return rows


def row_count(lines: Sequence[OcrLine]) -> int:
    """Số hàng chữ của khối; 0 khi không có dòng nào hoặc là chữ dọc."""
    rows = _rows(lines)
    return 0 if any(r.h > 1.5 * r.w for r in rows) else len(rows)


def row_rects(lines: Sequence[OcrLine], box: Rect) -> tuple[Rect, ...]:
    """Khung từng hàng so với góc của `box`, từ trên xuống. Rỗng khi chỉ có một hàng, chữ dọc, hoặc
    các hàng không lấp hết bề ngang của `box` (khung đã nới vì còn thứ khác phải che)."""
    rows = _rows(lines)
    if len(rows) < 2 or any(r.h > 1.5 * r.w for r in rows):
        return ()
    if min(r.x for r in rows) > box.x + 2 or max(r.right for r in rows) < box.right - 2:
        return ()
    return tuple(r.offset(-box.x, -box.y) for r in rows)


def lines_align(lines: Sequence[OcrLine]) -> str | None:
    """Kiểu căn của một khối nhiều dòng. None: không đủ để biết (một dòng, chữ dọc,
    hai dòng dài bằng nhau)."""
    rows = _rows(lines)
    if len(rows) < 2 or any(r.h > 1.5 * r.w for r in rows):
        return None
    h = median(r.h for r in rows)

    def spread(values: list[float]) -> float:
        return (max(values) - min(values)) / max(1.0, h)

    left, right = spread([r.x for r in rows]), spread([r.right for r in rows])
    middle = spread([r.x + r.w / 2 for r in rows])
    # Đoạn văn thụt đầu dòng: dòng đầu lệch phải nhưng mép phải vẫn chạm lề, tâm lệch theo nên
    # không lọt vào đây. Ba dòng trở lên cùng tâm thì mép trái so le ít cũng đủ tin.
    if middle <= EDGE_TOL and (left > RAGGED or (len(rows) > 2 and left > max(0.3, 3 * middle))):
        return CENTER
    if left <= STRAIGHT:
        # Hai dòng dài bằng nhau: căn kiểu nào cũng ra hình này.
        return None if len(rows) == 2 and right <= RAGGED else LEFT
    if left <= RAGGED:
        return None  # dấu ngoặc đầu dòng, hay lời trong bong bóng xếp bằng tay: không chắc
    first, rest = rows[0], rows[1:]
    if first.x > rest[0].x and spread([r.x for r in rest]) <= STRAIGHT:
        # Dòng đầu thụt vào mà vẫn chạm lề phải: đoạn văn. Hai dòng thì không phân biệt được với
        # căn phải nếu dòng sau cũng chạm lề phải.
        if len(rest) > 1 or (right > RAGGED and first.right > rest[0].right):
            return LEFT
    return RIGHT if right <= EDGE_TOL else None


def _offsets(a: Rect, b: Rect) -> dict[str, float]:
    """Hai nhãn lệch nhau bao nhiêu điểm ảnh ở mép trái, ở tâm, ở mép phải."""
    return {
        LEFT: abs(a.x - b.x),
        CENTER: abs((a.x + a.right) - (b.x + b.right)) / 2,
        RIGHT: abs(a.right - b.right),
    }


def column_aligns(rects: Sequence[Rect], known: Sequence[str | None]) -> list[str | None]:
    """Điền kiểu căn cho các nhãn một dòng (known là None) theo những nhãn thẳng cột với nó.

    Cùng mép trái mà dài ngắn khác nhau là danh sách căn trái; cùng tâm mà mép trái so le là menu
    căn giữa. Không có bằng chứng (nhãn đứng riêng, dài bằng nhau, bằng chứng ngang nhau) thì None.
    """
    out = list(known)
    loose = [i for i, align in enumerate(known) if align is None and rects[i].h > 0]
    near: dict[int, list[tuple[int, float, dict[str, float]]]] = {i: [] for i in loose}
    for i in loose:
        a = rects[i]
        votes = Counter[str]()
        for j in loose:
            b = rects[j]
            h = min(a.h, b.h)
            apart = max(a.y, b.y) - min(a.bottom, b.bottom)
            if i == j or not 0 <= apart <= COLUMN_GAP * h or abs(a.h - b.h) > 0.6 * h:
                continue
            offsets, straight = _offsets(a, b), 0.15 * h + 1
            near[i].append((j, straight, offsets))
            best = min(offsets, key=lambda k: offsets[k])
            # Một mép thẳng, hai mép kia lệch rõ thì mới là bằng chứng.
            others = min(d for k, d in offsets.items() if k != best)
            if offsets[best] <= straight and others >= 0.3 * h + 1:
                votes[best] += 1
        if votes:
            align, count = votes.most_common(1)[0]
            # Menu căn phải hiếm: hai nhãn tình cờ thẳng mép phải chưa đủ tin.
            sure = count > 1 or align != RIGHT
            if sure and count >= 2 * (votes.total() - count):
                out[i] = align
    # Nhãn dài gần bằng nhãn bên cạnh nên tự nó không rõ: theo các nhãn đã rõ mà nó thẳng cột.
    found = list(out)
    for i in loose:
        if found[i] is None:
            joined = {
                found[j]
                for j, straight, offsets in near[i]
                if found[j] is not None and offsets[found[j]] <= straight
            }
            if len(joined) == 1:
                out[i] = joined.pop()
    return out
