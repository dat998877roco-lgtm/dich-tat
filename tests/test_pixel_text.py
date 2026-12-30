"""Chữ pixel trong game: nhận ra ô vuông to rồi làm mịn, chữ thường giữ nguyên."""

import numpy as np
import pytest

from dichtat.engines.ocr.pixel_text import TILE, cell_sizes, soften_pixels


def _glyphs(h: int, w: int, seed: int = 1) -> np.ndarray:
    """Chữ giả: ô sáng tối ngẫu nhiên ở cỡ điểm ảnh gốc."""
    cells = np.random.default_rng(seed).random((h, w)) < 0.4
    return np.where(cells[..., None], 235, 25).astype(np.uint8).repeat(3, axis=2)


def _scaled(k: int, h: int = 192, w: int = 384) -> np.ndarray:
    small = _glyphs(-(-h // k), -(-w // k))
    return small.repeat(k, axis=0).repeat(k, axis=1)[:h, :w]


def _smooth(h: int = 192, w: int = 384) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(_scaled(4, h, w), (0, 0), 1.0)


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6])
def test_finds_the_cell_size(k):
    cells = cell_sizes(_scaled(k, 256, 512)[..., 1])
    assert (cells > 0).all() and np.allclose(cells, k)


def test_finds_a_fractional_cell_size():
    small = _glyphs(80, 160)
    ys, xs = (np.arange(n) * 2 // 5 for n in (200, 400))  # phóng 2,5 lần
    cells = cell_sizes(small[ys][:, xs][..., 1])
    assert cells[1, 1] == pytest.approx(2.5, abs=0.15)


@pytest.mark.parametrize(
    "image",
    [
        _smooth(),  # chữ thường, mép chuyển dần
        _glyphs(192, 384),  # chữ pixel không phóng
        np.full((192, 384, 3), 90, np.uint8),
        np.zeros((5, 300, 3), np.uint8),
    ],
)
def test_other_images_come_back_untouched(image):
    assert soften_pixels(image) is image


def test_only_the_pixel_part_of_a_screen_is_softened():
    pixel, smooth = _scaled(3), _smooth()
    screen = np.concatenate([pixel, np.full_like(pixel, 25), smooth], axis=1)
    before = screen.copy()
    out = soften_pixels(screen)
    assert np.array_equal(screen, before)  # không sửa ảnh gốc
    assert np.array_equal(out[:, 768:], smooth)
    assert not np.array_equal(out[:, : 5 * TILE], pixel[:, : 5 * TILE])


def test_reader_gets_the_softened_image(monkeypatch):
    import dichtat.engines.ocr.rapid_ocr as mod

    seen = []

    class Result:
        boxes = None
        txts = ()

    ocr = mod.RapidOcr("zh")
    monkeypatch.setattr(ocr, "_engine", lambda code: lambda img, **kw: seen.append(img) or Result())
    image = _scaled(3)
    assert ocr.recognize(image) == []
    assert np.array_equal(seen[0], soften_pixels(image)) and not np.array_equal(seen[0], image)
