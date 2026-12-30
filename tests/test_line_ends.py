"""Nới khung dòng chữ cho kín …… và ―― mà bước tìm chữ bỏ ngoài."""

import numpy as np
import pytest

from dichtat.engines.ocr.line_ends import cover_ends

BOX = [[100, 40], [200, 40], [200, 64], [100, 64]]  # dòng chữ cao 24 px


def page(fg=(255, 255, 255), bg=(30, 34, 40)):
    """Khung hình có một dòng chữ giả: các nét dọc và ngang lấp khung BOX."""
    img = np.full((110, 420, 3), bg, np.uint8)
    for x in range(103, 198, 20):
        img[43:61, x : x + 3] = fg
        img[43:61, x + 11 : x + 14] = fg
        img[50:53, x : x + 14] = fg
    return img, np.array(fg, np.uint8)


def dots(img, fg, start, count=6, step=7, y=51):
    for i in range(count):
        img[y : y + 3, start + i * step : start + i * step + 3] = fg
    return start + (count - 1) * step + 3


def grown(img, *others):
    out = cover_ends(img, np.array([BOX, *others], np.float32))[0]
    assert out[:, 1].tolist() == [40, 40, 64, 64]  # không đổi chiều cao
    return float(out[0, 0]), float(out[1, 0])


@pytest.mark.parametrize(
    "fg, bg", [((255, 255, 255), (30, 34, 40)), ((20, 20, 30), (235, 230, 215))]
)
def test_dots_after_and_before_the_line_are_covered(fg, bg):
    img, ink = page(fg, bg)
    end = dots(img, ink, 206)
    x0, x1 = grown(img)
    assert x0 == 100 and end <= x1 <= end + 6
    img, ink = page(fg, bg)
    dots(img, ink, 55)
    x0, x1 = grown(img)
    assert 49 <= x0 <= 55 and x1 == 200


def test_dots_already_half_inside_the_box():
    img, ink = page()
    img[40:64, 185:200] = (30, 34, 40)
    end = dots(img, ink, 188)
    assert grown(img)[1] >= end


@pytest.mark.parametrize("gap", [0, 3])
def test_long_dash_is_covered_even_when_drawn_in_two_parts(gap):
    img, ink = page()
    img[51:53, 203:225] = ink
    img[51:53, 225 + gap : 248] = ink
    assert 248 <= grown(img)[1] <= 254


def test_other_things_beside_the_line_are_not_taken():
    plain, ink = page()
    assert grown(plain) == (100, 200)
    icon = plain.copy()
    icon[42:62, 208:228] = (90, 160, 250)
    border = plain.copy()  # viền ô kéo dài mãi
    border[51:53, 203:] = ink
    underline = plain.copy()  # gạch dưới, không nằm giữa dòng
    underline[62:64, 203:245] = ink
    two = plain.copy()  # dấu hai chấm, đốm lẻ
    dots(two, ink, 206, count=2)
    leader = plain.copy()  # chấm dẫn tới con số ở cột bên kia
    dots(leader, ink, 206, count=28)
    uneven = plain.copy()
    for x, y in ((206, 44), (214, 56), (219, 47), (231, 58)):
        uneven[y : y + 3, x : x + 3] = ink
    for img in (icon, border, underline, two, leader, uneven):
        assert grown(img) == (100, 200)


def test_never_reaches_into_another_line_of_text():
    img, ink = page()
    dots(img, ink, 206)
    other = [[222, 40], [300, 40], [300, 64], [222, 64]]
    assert grown(img, other)[1] <= 222


def test_vertical_tilted_tiny_and_odd_input_stay_the_same():
    img, ink = page()
    dots(img, ink, 206)
    boxes = np.array(
        [
            [[100, 10], [120, 10], [120, 100], [100, 100]],
            [[100, 30], [200, 44], [200, 68], [100, 54]],
            [[100, 48], [200, 48], [200, 56], [100, 56]],
        ],
        np.float32,
    )
    assert np.array_equal(cover_ends(img, boxes), boxes)
    assert cover_ends(img, np.empty((0, 4, 2))).shape == (0, 4, 2)
    outside = boxes[1:2] * 0 + np.array(BOX, np.float32) + [0, 60]
    assert np.array_equal(cover_ends(img, outside), outside)


def test_app_reads_and_covers_the_dots(monkeypatch):
    pytest.importorskip("rapidocr")
    import types

    import dichtat.engines.ocr.rapid_ocr as mod

    img, ink = page()
    end = dots(img, ink, 206)
    seen = {}

    class Engine:
        def crop_text_regions(self, image, boxes):
            seen["crop"] = np.array(boxes)
            return []

        def __call__(self, image, **kw):
            self.crop_text_regions(image, np.array([BOX], np.float32))
            return types.SimpleNamespace(
                boxes=np.array([BOX], np.float32), txts=("そうか……",), scores=(0.9,)
            )

    engine = Engine()
    mod._widen_crops(engine, True)
    ocr = object.__new__(mod.RapidOcr)
    ocr._min_score = 0.5
    monkeypatch.setattr(mod.RapidOcr, "_engine", lambda self, lang: engine)
    (line,) = ocr._read(img, "ja", "ja")
    assert line.rect.right >= end and seen["crop"][0, 1, 0] >= end
