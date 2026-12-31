"""Dấu đầu mục OCR bỏ sót: tìm trên hình, ghi lại vào chữ, và xoá khỏi nền."""

import cv2
import numpy as np
import pytest

from dichtat.core.bullets import has_mark, keep_mark, mark_bullets
from dichtat.core.models import OcrLine, Rect
from dichtat.render.erase import erased_patch

BG, FG = (36, 28, 24), (235, 235, 235)
FIRST, SECOND = Rect(44, 20, 300, 20), Rect(20, 48, 320, 20)


def _frame(mark: str = "round") -> np.ndarray:
    img = np.full((90, 400, 3), BG, np.uint8)
    for r in (FIRST, SECOND):
        for x in range(r.x, r.right - 8, 14):
            cv2.rectangle(img, (x, r.y + 3), (x + 2, r.bottom - 4), FG, -1)
    if mark == "round":
        cv2.circle(img, (27, 30), 6, FG, -1, cv2.LINE_AA)
    elif mark == "square":
        cv2.rectangle(img, (21, 24), (32, 35), FG, -1)
    elif mark == "ring":
        cv2.circle(img, (27, 30), 6, FG, 2, cv2.LINE_AA)
    elif mark == "two":
        cv2.circle(img, (24, 30), 3, FG, -1)
        cv2.circle(img, (34, 30), 3, FG, -1)
    return img


def _lines(first: str = "Destroy all monsters") -> list[OcrLine]:
    return [OcrLine(first, FIRST), OcrLine("your opponent controls.", SECOND)]


@pytest.mark.parametrize(("mark", "sign"), [("round", "●"), ("square", "■")])
def test_missed_bullet_is_put_back(mark, sign):
    first, second = mark_bullets(_lines(), _frame(mark))
    assert first.text == f"{sign} Destroy all monsters"
    assert first.rect.x <= 22 and first.rect.right == FIRST.right
    assert second == _lines()[1]


@pytest.mark.parametrize("mark", ["none", "ring", "two"])
def test_other_shapes_are_left_alone(mark):
    assert mark_bullets(_lines(), _frame(mark)) == _lines()


def test_bullet_already_read_is_not_doubled():
    assert mark_bullets(_lines("●Destroy all"), _frame()) == _lines("●Destroy all")


def test_line_without_a_neighbour_is_left_alone():
    assert mark_bullets(_lines()[:1], _frame()) == _lines()[:1]


def test_bullet_is_erased_under_the_translation():
    box = FIRST.union(SECOND)
    patch = erased_patch(_frame(), box, 2, 3, marked=True)
    assert np.abs(patch.astype(int) - BG[::-1]).sum(axis=2).max() < 60


@pytest.mark.parametrize(
    ("source", "raw", "shown"),
    [
        ("● Destroy all monsters.", "Tiêu diệt tất cả quái vật.", "● Tiêu diệt tất cả quái vật."),
        ("■Fixed a crash.", "■ Đã sửa lỗi treo.", "■ Đã sửa lỗi treo."),
        ("Destroy all monsters.", "Tiêu diệt tất cả quái vật.", "Tiêu diệt tất cả quái vật."),
        ("●", "", ""),
        ("", "", ""),
    ],
)
def test_bullet_dropped_by_the_model_comes_back(source, raw, shown):
    assert keep_mark(source, raw) == shown


@pytest.mark.parametrize("first", ["'Destroy all monsters", "\u2018Destroy all monsters"])
def test_bullet_read_as_a_quote_is_put_right(first):
    lines = [OcrLine(first, Rect(20, 20, 324, 20)), _lines()[1]]
    assert mark_bullets(lines, _frame())[0].text == "● Destroy all monsters"
    assert mark_bullets(lines, _frame("none")) == lines  # dấu nháy thật


def test_real_quote_before_a_word_is_kept():
    frame = _frame("none")
    cv2.rectangle(frame, (22, 23), (24, 29), FG, -1)
    lines = [OcrLine("'Tis but a scratch", Rect(20, 20, 324, 20)), _lines()[1]]
    assert mark_bullets(lines, frame) == lines


def test_big_bullet_in_a_tight_row_is_still_found():
    """Laptop 31/12: khung dòng cao 20, dấu 18 x 17, chiếm gần nửa khoảng được xét."""
    frame = np.full((60, 520, 3), BG, np.uint8)
    cv2.circle(frame, (61, 30), 9, FG, -1, cv2.LINE_AA)
    for x in range(78, 500, 12):
        cv2.rectangle(frame, (x, 22), (x + 2, 37), FG, -1)
    line = OcrLine("'Destroy all Attack Position", Rect(51, 20, 447, 20))
    assert mark_bullets([line], frame)[0].text == "● Destroy all Attack Position"


@pytest.mark.parametrize("size", [8, 12, 15, 18])
@pytest.mark.parametrize("square", [False, True])
def test_bullet_at_the_very_edge_of_the_box_is_erased(size, square):
    # Laptop 31/12, mô tả lá bài: vùng 2 hàng cao 44 px, chấm rộng 18 px sát mép trái khung.
    img = np.full((90, 400, 3), BG, np.uint8)
    for x, y in ((44, 14), (20, 38)):
        for left in range(x, 330, 14):
            cv2.rectangle(img, (left, y + 3), (left + 2, y + 17), FG, -1)
    a, b = (20, 24 - size // 2), (20 + size - 1, 24 - size // 2 + size - 1)
    if square:
        cv2.rectangle(img, a, b, FG, -1)
    else:
        cv2.circle(img, (20 + size // 2, 24), size // 2, FG, -1, cv2.LINE_AA)
    patch = erased_patch(img, Rect(20, 14, 320, 44), 2, 3, marked=True)
    assert np.abs(patch.astype(int) - BG[::-1]).sum(axis=2).max() < 60


def test_text_without_a_bullet_is_erased_as_before():
    img = _frame("")
    box = FIRST.union(SECOND)
    plain, marked = (erased_patch(img, box, 2, 3, marked=on) for on in (False, True))
    assert np.abs(plain.astype(int) - marked.astype(int)).max() < 12
    assert not has_mark("Destroy all monsters - 1 card")
    assert has_mark("Draw 1 card.\n● Destroy all monsters")
