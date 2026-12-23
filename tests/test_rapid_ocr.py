"""RapidOCR với ảnh chữ Nhật/Trung vẽ bằng font CJK có sẵn trên máy (bỏ qua nếu thiếu font)."""

from pathlib import Path

import numpy as np
import pytest

from dichtat.core.metrics import cer
from dichtat.core.models import Rect
from dichtat.engines.ocr.rapid_ocr import RapidOcr, is_available, polygon_rect, to_bgr

# Font vẽ ảnh thử theo từng thứ tiếng: font Nhật (MS Gothic) thiếu nhiều chữ giản thể
# (铁 说 剑) nên vẽ ra ô vuông. Linux: WenQuanYi/Noto CJK có đủ cả ba thứ tiếng.
_LINUX_FONTS = [
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]
FONT_CANDIDATES = {
    "ja": ["C:/Windows/Fonts/YuGothM.ttc", "C:/Windows/Fonts/msgothic.ttc", *_LINUX_FONTS],
    "zh": ["C:/Windows/Fonts/msyh.ttc", *_LINUX_FONTS],
    "zh-tw": ["C:/Windows/Fonts/msjh.ttc", *_LINUX_FONTS],
}
FONTS = {
    lang: next((f for f in paths if Path(f).exists()), None)
    for lang, paths in FONT_CANDIDATES.items()
}
FONT = FONTS["ja"]

needs_ocr = pytest.mark.skipif(not is_available(), reason="chưa cài rapidocr/onnxruntime")
needs_font = pytest.mark.skipif(FONT is None, reason="không có font CJK để vẽ ảnh thử")

SAMPLES = {
    "ja": ["鍛冶屋は剣の修理が必要だと言った。", "明日また来てください。"],
    "zh": ["铁匠说你的剑需要修理。", "明天再来吧，炉子还是冷的。"],
    "zh-tw": ["鐵匠說你的劍需要修理。", "明天再來吧。"],
}


def render(lines, size, fg=(20, 20, 20), bg=(255, 255, 255), lang="ja"):
    from PIL import Image, ImageDraw, ImageFont

    if FONTS[lang] is None:
        pytest.skip(f"không có font cho {lang}")
    font = ImageFont.truetype(FONTS[lang], size)
    w = max(int(font.getlength(t)) for t in lines) + 40
    h = (size + 12) * len(lines) + 24
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    for i, t in enumerate(lines):
        d.text((20, 12 + i * (size + 12)), t, font=font, fill=fg)
    rgb = np.array(im)
    bgra = np.dstack([rgb[:, :, ::-1], np.full(rgb.shape[:2], 255, np.uint8)])
    return np.ascontiguousarray(bgra)


@pytest.fixture(scope="module")
def engines():
    if not is_available() or FONT is None:
        pytest.skip("thiếu rapidocr hoặc font")
    return {lang: RapidOcr(lang) for lang in SAMPLES}


def test_polygon_rect_and_to_bgr():
    assert polygon_rect([[10.2, 5.7], [50.9, 5.1], [51, 20.4], [10, 21]]) == Rect(10, 5, 41, 16)
    assert polygon_rect([[-3, -2], [4, -2], [4, 3], [-3, 3]]) == Rect(0, 0, 4, 3)
    bgra = np.zeros((2, 3, 4), np.uint8)
    bgra[0, 0] = (1, 2, 3, 4)
    out = to_bgr(bgra)
    assert out.shape == (2, 3, 3) and out.flags["C_CONTIGUOUS"] and tuple(out[0, 0]) == (1, 2, 3)
    assert to_bgr(np.zeros((2, 2), np.uint8)).shape == (2, 2, 3)
    with pytest.raises(ValueError):
        to_bgr(np.zeros((2, 2, 2), np.uint8))


@needs_ocr
def test_unsupported_lang():
    with pytest.raises(ValueError, match="chưa hỗ trợ"):
        RapidOcr("xx")


@needs_ocr
@needs_font
@pytest.mark.parametrize("lang", list(SAMPLES))
@pytest.mark.parametrize(
    "size,fg,bg",
    [
        (24, (20, 20, 20), (255, 255, 255)),
        (14, (20, 20, 20), (255, 255, 255)),
        (12, (235, 235, 235), (30, 40, 50)),  # chữ sáng nền tối như hộp thoại game
    ],
)
def test_reads_cjk(engines, lang, size, fg, bg):
    lines = SAMPLES[lang]
    img = render(lines, size, fg, bg, lang=lang)
    got = engines[lang].recognize(img)
    assert [ln.lang for ln in got] == [lang] * len(got)
    text = "".join(ln.text for ln in got)
    # Chấp nhận sai 1 ký tự trên ~17: chữ gần giống nhau như 冶/治, 來/来 (đo trên laptop)
    assert cer(text, "".join(lines)) <= 0.10, text
    h, w = img.shape[:2]
    for ln in got:
        assert ln.rect.right <= w + 1 and ln.rect.bottom <= h + 1
    assert [ln.rect.y for ln in got] == sorted(ln.rect.y for ln in got)


@needs_ocr
@needs_font
def test_text_position_in_large_frame(engines):
    frame = np.full((1080, 1920, 4), 40, np.uint8)
    frame[..., 3] = 255
    box = render(SAMPLES["ja"], 20, (235, 235, 235), (40, 40, 40))
    frame[900 : 900 + box.shape[0], 200 : 200 + box.shape[1]] = box
    got = engines["ja"].recognize(frame)
    assert cer("".join(ln.text for ln in got), "".join(SAMPLES["ja"])) <= 0.10
    first = got[0].rect
    assert 200 <= first.x <= 240 and 900 <= first.y <= 930


@needs_ocr
@needs_font
def test_blocks_join_without_spaces_and_no_upscale(engines):
    from dichtat.app.ocr_worker import lines_to_result, recognize_adaptive

    img = render(SAMPLES["ja"], 14)
    calls = []

    class Spy:
        handles_small_text = True

        def recognize(self, image, lang=None):
            calls.append(image.shape)
            return engines["ja"].recognize(image, lang)

    lines, upscaled = recognize_adaptive(Spy(), img, "ja")
    assert not upscaled and len(calls) == 1  # chữ nhỏ nhưng không đọc lại ở 2x
    res = lines_to_result(lines, "ja", 1.0)
    assert " " not in res.text  # tiếng Nhật nối dòng không chèn dấu cách
    assert cer(res.text.replace("\n", ""), "".join(SAMPLES["ja"])) <= 0.10


@needs_ocr
def test_empty_image(engines):
    assert engines["ja"].recognize(np.zeros((0, 0, 4), np.uint8)) == []
    assert engines["ja"].recognize(np.full((60, 200, 4), 255, np.uint8)) == []


@needs_ocr
def test_default_factory_routes_cjk_to_rapidocr():
    from dichtat.app import snip_app

    assert isinstance(snip_app.default_ocr_factory("ja"), RapidOcr)
    langs = snip_app.available_ocr_langs()
    assert {"en", "ja", "zh", "zh-tw", "ko"} <= set(langs)
