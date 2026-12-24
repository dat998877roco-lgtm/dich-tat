"""Đọc cả ô thoại truyện Nhật (engines/ocr/manga_ocr.py) và đường `read_box` của read_comic."""

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest

from dichtat.core.comic import ComicBox, read_comic
from dichtat.core.models import OcrLine, Rect
from dichtat.engines.ocr import manga_ocr


def test_install_keeps_the_old_model_when_a_file_is_broken(tmp_path, monkeypatch):
    content = {name: name.encode() for name in manga_ocr.FILES}
    digests = {name: hashlib.sha256(data).hexdigest() for name, data in content.items()}
    monkeypatch.setattr(manga_ocr, "FILES", digests)
    target = tmp_path / "models" / "manga"
    manga_ocr.install_model(target, "u/", lambda url, dest: dest.write_bytes(content[url[2:]]))
    assert manga_ocr.is_downloaded(target)
    with pytest.raises(OSError, match="sai mã kiểm tra"):
        manga_ocr.install_model(target, "u/", lambda _url, dest: dest.write_bytes(b"hong"))
    assert (target / "vocab.json").read_bytes() == b"vocab.json"
    assert [p.name for p in target.parent.iterdir()] == ["manga"]


def test_characters_are_split_into_columns_and_rows():
    # Hai cột dọc, cột phải trước; rồi hai hàng ngang.
    columns = [[50, y, 60, y + 10] for y in (0, 12, 24)] + [[30, y, 40, y + 10] for y in (0, 12)]
    assert manga_ocr._split_lines(np.array(columns, np.float32)) == [[0, 1, 2], [3, 4]]
    rows = [[x, 0, x + 10, 10] for x in (0, 12, 24)] + [[x, 20, x + 10, 30] for x in (0, 12)]
    assert manga_ocr._split_lines(np.array(rows, np.float32)) == [[0, 1, 2], [3, 4]]
    assert manga_ocr._split_lines(np.array([[0, 0, 9, 9]], np.float32)) == [[0]]


def test_read_comic_uses_the_box_reader_and_falls_back_per_box():
    image = np.zeros((400, 400, 3), np.uint8)
    a, b = Rect(300, 20, 60, 120), Rect(20, 200, 200, 40)
    seen: list[tuple[int, int]] = []

    def box_reader(_image, rect):
        return ("右左", [OcrLine("右左", rect, 0.9, "ja")]) if rect == a else None

    def recognize(part):
        seen.append(part.shape[:2])
        return [OcrLine("www.example.com", Rect(20, 20, 380, 60), 0.99, "ja")]

    boxes = [ComicBox(a, 0.9, True), ComicBox(b, 0.9, False)]
    out = read_comic(image, boxes, recognize, "ja", read_box=box_reader)
    assert [t.text for t in out] == ["右左", "www.example.com"]
    assert seen == [(120, 440)]  # chỉ đọc lại ô thứ hai (phóng 2 lần), không OCR cả màn hình


@pytest.mark.skipif(not os.environ.get("DICHTAT_TEST_MANGA_OCR"), reason="cần thư mục model thật")
def test_real_model_ignores_blank_images():
    ocr = manga_ocr.MangaOcr(Path(os.environ["DICHTAT_TEST_MANGA_OCR"]))
    assert ocr.read(np.full((200, 200, 3), 255, np.uint8)) is None
    assert ocr.read(np.zeros((3, 3, 4), np.uint8)) is None


def test_provider_downloads_in_background_then_loads_once(tmp_path):
    root = tmp_path / "manga"
    calls: list[str] = []
    clock = [0.0]

    def installer(target):
        calls.append("install")
        if len(calls) == 1:
            raise OSError("mất mạng")
        target.mkdir(parents=True)
        for name in manga_ocr.FILES:
            (target / name).write_bytes(b"x")

    def factory(path):
        calls.append("load")
        return "bo-doc"

    provider = manga_ocr.MangaOcrProvider(
        root, installer=installer, factory=factory, clock=lambda: clock[0]
    )
    assert provider.get() is None  # chưa có model: tải ở luồng riêng, trong lúc đó đọc cách cũ
    provider._thread.join(5)
    assert provider.get() is None and calls == ["install"]  # tải lỗi: chưa thử lại ngay
    clock[0] = manga_ocr.RETRY_S + 1
    assert provider.get() is None
    provider._thread.join(5)
    assert provider.get() == "bo-doc" and provider.get() == "bo-doc"
    assert calls == ["install", "install", "load"]


def test_provider_gives_up_for_the_session_when_the_model_cannot_load(tmp_path):
    root = tmp_path / "manga"
    root.mkdir()
    for name in manga_ocr.FILES:
        (root / name).write_bytes(b"hong")
    seen: list[tuple[str, bool]] = []

    def factory(path):
        raise RuntimeError("onnxruntime: tệp hỏng")

    provider = manga_ocr.MangaOcrProvider(
        root, on_status=lambda text, serious: seen.append((text, serious)), factory=factory
    )
    assert provider.get() is None and provider.failed
    assert provider.get() is None and len(seen) == 1 and seen[0][1]


@pytest.mark.skipif(not os.environ.get("DICHTAT_TEST_MANGA_OCR"), reason="cần thư mục model thật")
def test_real_model_reads_vertical_columns_right_to_left():
    font_path = Path("/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf")
    if not font_path.is_file():
        pytest.skip("cần phông IPAGothic")
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(str(font_path), 28)
    img = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(img)
    for x, column in ((300, "お前は"), (260, "もう死んでいる")):  # cột phải đọc trước
        for i, ch in enumerate(column):
            draw.text((x, 40 + i * 32), ch, font=font, fill="black")
    ocr = manga_ocr.MangaOcr(Path(os.environ["DICHTAT_TEST_MANGA_OCR"]))
    image = np.asarray(img)[:, :, ::-1].copy()
    text, lines = manga_ocr.read_box(ocr, image, Rect(20, 20, 360, 360))
    assert text == "お前はもう死んでいる"
    assert [ln.text for ln in lines] == ["お前は", "もう死んでいる"]
    assert lines[0].rect.x > lines[1].rect.x and all(ln.lang == "ja" for ln in lines)
