import cv2
import numpy as np
import pytest

from dichtat.engines.ocr.inner_dash import (
    dashes_between,
    find_dashes,
    put_dash,
    restore_dashes,
)

H = 30


def _line(bars, width=420, thick=3, noise=0):
    """Ảnh một dòng: các ô chữ giả lấp đầy, chừa chỗ cho vạch ngang ở `bars`."""
    img = np.full((H, width, 3), 30, np.uint8)
    for x in range(4, width - 22, 24):
        if any(a - 22 < x < b for a, b in bars):
            continue
        for k in range(0, 20, 5):  # nét đứng và ngang như chữ vuông
            cv2.line(img, (x + k, 5), (x + k, 24), (240, 240, 240), 2)
        cv2.line(img, (x, 5 + (x // 24) % 3 * 7), (x + 18, 5 + (x // 24) % 3 * 7), (240,) * 3, 2)
    for a, b in bars:
        img[H // 2 - 1 : H // 2 - 1 + thick, a:b] = 240
    if noise:
        extra = np.random.default_rng(1).integers(-noise, noise + 1, img.shape)
        img = np.clip(img.astype(int) + extra, 0, 255).astype(np.uint8)
    return img


BOX = np.array([[0, 0], [420, 0], [420, H], [0, H]], np.float32)


@pytest.mark.parametrize("noise", [0, 8])
def test_long_bar_between_words_is_found(noise):
    ((a, b),) = find_dashes(_line([(150, 198)], noise=noise))
    assert abs(a - 150) <= 2 and abs(b - 198) <= 2
    assert len(find_dashes(_line([(100, 146), (270, 316)], noise=noise))) == 2


def test_short_bars_blanks_and_thick_blocks_are_not_dashes():
    assert find_dashes(_line([(150, 171)])) == []  # một chữ 一 hay ー
    assert find_dashes(_line([(150, 171), (174, 195)])) == []  # 一一: hai nét rời
    assert find_dashes(_line([(150, 198)], thick=0)) == []  # khoảng trống
    assert find_dashes(_line([(150, 198)], thick=12)) == []
    assert find_dashes(np.zeros((H, 300, 3), np.uint8)) == []
    assert find_dashes(np.zeros((6, 300, 3), np.uint8)) == []


@pytest.mark.parametrize(
    ("text", "before", "after", "out"),
    [
        ("同胞们让战争碾碎一切！", "同胞们", "让战争碾碎一切!", "同胞们——让战争碾碎一切！"),
        ("警报声一一在地牢里", "警报声", "在地牢里", "警报声——在地牢里"),
        ("警报声一一在地牢里", "警报声一", "一在地牢里", "警报声——在地牢里"),
        ("渦巻いてーーいる。", "渦巻いて", "いる。", "渦巻いて——いる。"),
        # Chữ ở đầu xa đọc lệch vẫn đặt được, nhờ phần kia khớp trọn.
        ("一股寒意穿透了你的脊背", "一股赛意穿透了", "你的脊背", "一股寒意穿透了——你的脊背"),
        # Một chữ 一, ー đứng lẻ là chữ thật.
        ("通向上一层的梯子", "通向上", "层的梯子", "通向上一层的梯子"),
        ("エローストーン", "エロースト", "ン", "エローストーン"),
        ("完全不同的字", "甲乙", "丙丁", "完全不同的字"),
        ("同胞们让战争", "", "让战争", "同胞们让战争"),
        ("同胞们的船让战争", "同胞们", "让战争", "同胞们的船让战争"),
    ],
)
def test_dash_goes_only_where_both_halves_meet(text, before, after, out):
    assert put_dash(text, before, after, "——") == out


def test_line_is_read_again_only_when_a_dash_is_missing():
    asked = []

    def read(crops):
        asked.append([c.shape[1] for c in crops])
        return ["甲乙丙丁戊己", "庚辛壬癸子丑寅卯辰"]

    text = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰"
    img = _line([(150, 198)])
    assert restore_dashes(img, BOX, text, "——", read) == "甲乙丙丁戊己——庚辛壬癸子丑寅卯辰"
    assert len(asked) == 1
    whole = "甲乙丙丁戊己——庚辛壬癸子丑寅卯辰"
    assert restore_dashes(img, BOX, whole, "——", read) == whole
    assert restore_dashes(_line([]), BOX, text, "——", read) == text
    tilted = BOX + np.array([[0, 0], [0, 20], [0, 20], [0, 0]], np.float32)
    assert restore_dashes(img, tilted, text, "——", read) == text
    assert len(asked) == 1


def test_dash_across_two_boxes_goes_to_the_left_one():
    img = _line([(150, 198)])
    left = np.array([[0, 0], [160, 0], [160, H], [0, H]], np.float32)
    right = np.array([[190, 0], [420, 0], [420, H], [190, H]], np.float32)
    texts = ["甲乙丙丁戊己一", "庚辛壬癸子丑寅卯"]
    dashes_between(img, [left, right], texts, "——")
    assert texts == ["甲乙丙丁戊己——", "庚辛壬癸子丑寅卯"]
    plain = ["甲乙丙丁戊己", "庚辛壬癸子丑寅卯"]
    dashes_between(_line([(150, 198)], thick=0), [left, right], plain, "——")
    assert plain == ["甲乙丙丁戊己", "庚辛壬癸子丑寅卯"]
