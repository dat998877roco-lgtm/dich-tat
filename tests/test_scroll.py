"""Nhận ra đoạn cuộn của trang chữ: trang dựng sẵn có thanh đầu đứng yên, quảng cáo động."""

from __future__ import annotations

import numpy as np
import pytest

from dichtat.core.scroll import estimate_scroll, gray_small


def make_page(height: int = 3000, width: int = 800, seed: int = 1) -> np.ndarray:
    """Trang chữ: các dòng chữ (nét đậm nhạt ngẫu nhiên) cách nhau, nền trắng."""
    rng = np.random.default_rng(seed)
    page = np.full((height, width), 245, dtype=np.uint8)
    y = 10
    while y < height - 30:
        line_h = 16
        length = int(rng.integers(width // 3, width - 40))
        ink = rng.integers(0, 2, size=(line_h, length // 4)).repeat(4, axis=1) * 200
        page[y : y + line_h, 20 : 20 + ink.shape[1]] = 245 - ink[:, :length].astype(np.uint8)
        y += line_h + int(rng.integers(10, 30))
    return page


def view(page: np.ndarray, top: int, h: int = 900, header: bool = True, ad_seed=None):
    v = page[top : top + h].copy()
    if header:  # thanh đầu trang đứng yên khi cuộn
        v[:60] = 40
        v[20:40, 30:300] = 230
    if ad_seed is not None:  # quảng cáo động bên phải, đổi mỗi khung
        rng = np.random.default_rng(ad_seed)
        v[200:450, 560:780] = rng.integers(0, 255, size=(250, 220), dtype=np.uint8)
    return np.dstack([v, v, v, np.full_like(v, 255)])  # BGRA như ảnh chụp màn hình


@pytest.mark.parametrize("dy", [40, 120, 250, 380, -60, -200])
def test_detects_scroll_with_static_header_and_animated_ad(dy):
    page = make_page()
    top = 1000
    prev = gray_small(view(page, top, ad_seed=1))
    cur = gray_small(view(page, top + dy, ad_seed=2))
    got = estimate_scroll(prev, cur)
    assert got is not None and abs(got * 2 - dy) <= 2  # ảnh thu nhỏ 2 lần


def test_still_page_and_page_change():
    page = make_page()
    a = gray_small(view(page, 500))
    assert estimate_scroll(a, a.copy()) == 0
    # Chỉ quảng cáo động đổi: vẫn coi là đứng yên hoặc không cuộn, không ra đoạn cuộn sai
    b = gray_small(view(page, 500, ad_seed=3))
    assert estimate_scroll(a, b) in (0, None)
    # Sang chương mới: trang khác hẳn, không phải cuộn
    other = gray_small(view(make_page(seed=7), 500))
    assert estimate_scroll(a, other) is None
    # Khung khác cỡ (cửa sổ vừa đổi cỡ)
    assert estimate_scroll(a, a[:-10]) is None
