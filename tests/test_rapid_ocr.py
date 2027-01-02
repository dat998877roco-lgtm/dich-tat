"""RapidOCR với ảnh chữ Nhật/Trung vẽ bằng font CJK có sẵn trên máy (bỏ qua nếu thiếu font)."""

import os
from pathlib import Path

import numpy as np
import pytest

from dichtat.core.metrics import cer
from dichtat.core.models import Rect
from dichtat.engines.ocr.rapid_ocr import RapidOcr, is_available, keep_shape, polygon_rect, to_bgr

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


# ------------------------------------------------- chữ Hàn viết tay (chế độ truyện tranh)


class _Result:
    def __init__(self, text):
        self.boxes = [[[0, 0], [50, 0], [50, 20], [0, 20]]]
        self.txts = [text]
        self.scores = [0.95]


NAMES = {"ko-hw": "viết tay", "ko-v6": "v6", "ja-game": "game"}


def _fake_engine(monkeypatch, tmp_path, fetch=None):
    """RapidOcr với bộ đọc giả: mỗi model trả tên của nó. Model PP-OCRv6 tiếng Hàn coi như không
    tải được (test riêng ở dưới)."""
    import dichtat.engines.ocr.rapid_ocr as mod

    monkeypatch.setattr(mod, "is_available", lambda: True)
    built = []

    def engine(self, lang):
        built.append(lang)
        return lambda image, **kw: _Result(NAMES.get(lang, "thường"))

    monkeypatch.setattr(mod.RapidOcr, "_engine", engine)
    ocr = mod.RapidOcr("ko", hw_dir=tmp_path / "hw", v6_dir=tmp_path / "v6", fetch=fetch)
    ocr._v6.state = ocr._ja_game.state = "failed"
    return ocr, built


def _fake_files(monkeypatch):
    import hashlib

    import dichtat.engines.ocr.rapid_ocr as mod

    data = {name: f"nội dung {name}".encode() for name in mod.KO_HW_FILES}
    monkeypatch.setattr(
        mod, "KO_HW_FILES", {n: hashlib.sha256(b).hexdigest() for n, b in data.items()}
    )
    return lambda url, dest: dest.write_bytes(data[url.rsplit("/", 1)[1]])


def test_ko_hw_install_checks_hash_and_leaves_nothing_on_error(monkeypatch, tmp_path):
    from dichtat.engines.ocr.rapid_ocr import KO_HW_COMMIT, install_ko_hw, ko_hw_ready

    target = tmp_path / "models" / "korean-handwriting-rec"
    urls = []

    def bad(url, dest):
        urls.append(url)
        dest.write_bytes(b"x")

    with pytest.raises(OSError, match="sai mã"):
        install_ko_hw(target, bad)
    assert not target.exists() and list(target.parent.iterdir()) == []
    assert KO_HW_COMMIT in urls[0] and urls[0].startswith("https://raw.githubusercontent.com/")
    install_ko_hw(target, _fake_files(monkeypatch))
    assert ko_hw_ready(target)


def test_comic_korean_uses_handwriting_model_once_downloaded(monkeypatch, tmp_path):
    import threading

    gate = threading.Event()
    fetch = _fake_files(monkeypatch)

    def slow_fetch(url, dest):
        gate.wait(5)
        fetch(url, dest)

    ocr, built = _fake_engine(monkeypatch, tmp_path, slow_fetch)
    img = np.zeros((40, 80, 3), np.uint8)
    # Đang tải: truyện vẫn đọc bằng model thường, không chờ
    assert [ln.text for ln in ocr.recognize_comic(img, "ko")] == ["thường"]
    gate.set()
    for _ in range(100):
        if ocr._hw.state != "loading":
            break
        threading.Event().wait(0.02)
    lines = ocr.recognize_comic(img, "ko")
    assert [(ln.text, ln.lang) for ln in lines] == [("viết tay", "ko")]
    # Game và chữ in nhỏ (recognize thường) không đổi model; tiếng khác cũng không
    assert [ln.text for ln in ocr.recognize(img, "ko")] == ["thường"]
    assert [ln.text for ln in ocr.recognize_comic(img, "ja")] == ["thường"]
    assert built.count("ko-hw") == 1


def test_comic_korean_falls_back_when_download_fails(monkeypatch, tmp_path):
    def offline(url, dest):
        raise OSError("mất mạng")

    ocr, built = _fake_engine(monkeypatch, tmp_path, offline)
    img = np.zeros((40, 80, 3), np.uint8)
    assert [ln.text for ln in ocr.recognize_comic(img, "ko")] == ["thường"]
    for _ in range(100):
        if ocr._hw.state != "loading":
            break
        import time

        time.sleep(0.02)
    assert ocr._hw.state == "failed"
    assert [ln.text for ln in ocr.recognize_comic(img, "ko")] == ["thường"]
    assert "ko-hw" not in built


def test_handwriting_model_load_is_logged(monkeypatch, tmp_path, caplog):
    """Laptop 24/12: log không cho biết truyện Hàn có dùng model viết tay (chỉ ghi khi tải)."""
    import logging

    rapidocr = pytest.importorskip("rapidocr")
    import dichtat.engines.ocr.rapid_ocr as mod

    made = []
    monkeypatch.setattr(rapidocr, "RapidOCR", lambda params: made.append(params) or object())
    ocr = mod.RapidOcr("ko", hw_dir=tmp_path / "hw", v6_dir=tmp_path / "v6")
    with caplog.at_level(logging.INFO, logger=mod.log.name):
        ocr._engine("ko")
        assert "viết tay" not in caplog.text
        ocr._engine("ko-hw")
        ocr._engine("ko-hw")
    assert caplog.text.count("Đã nạp model chữ Hàn viết tay") == 1
    assert made[1]["Rec.model_path"].endswith("rec_korean_hw.onnx")


def _v6_files(monkeypatch):
    import hashlib

    import dichtat.engines.ocr.rapid_ocr as mod

    data = {
        "model.onnx": b"model",
        "inference.yml": "PostProcess:\n  character_dict: ['가', '1', '나', ' ']\n".encode(),
    }
    monkeypatch.setattr(
        mod, "KO_V6_FILES", {n: hashlib.sha256(b).hexdigest() for n, b in data.items()}
    )
    return lambda url, dest: dest.write_bytes(data[url.rsplit("/", 1)[1]])


def test_ko_v6_install_writes_character_table_and_checks_hash(monkeypatch, tmp_path):
    import dichtat.engines.ocr.rapid_ocr as mod

    target = tmp_path / "models" / "v6"
    with pytest.raises(OSError, match="sai mã"):
        mod.install_ko_v6(target, lambda url, dest: dest.write_bytes(b"x"))
    assert list(target.parent.iterdir()) == []
    fetch = _v6_files(monkeypatch)
    urls = []
    mod.install_ko_v6(target, lambda url, dest: (urls.append(url), fetch(url, dest)))
    assert all(mod.KO_V6_COMMIT in u and u.startswith("https://huggingface.co/") for u in urls)
    # Dấu cách cuối bảng bỏ đi: RapidOCR tự thêm, để lại là mọi dấu cách đọc sai một ký tự.
    assert (target / mod.KO_V6_KEYS).read_text(encoding="utf-8") == "가\n1\n나\n"
    assert mod.ko_v6_ready(target)


def test_second_korean_model_is_official_and_optional(monkeypatch, tmp_path):
    import hashlib

    import dichtat.engines.ocr.rapid_ocr as mod

    data = {
        "inference.onnx": b"model",
        "inference.yml": "PostProcess:\n  character_dict: ['가', '나']\n".encode(),
    }
    monkeypatch.setattr(
        mod, "KO_V5_FILES", {n: hashlib.sha256(b).hexdigest() for n, b in data.items()}
    )
    urls = []

    def fetch(url, dest):
        urls.append(url)
        dest.write_bytes(data[url.rsplit("/", 1)[1]])

    target = tmp_path / "models" / "v5"
    mod.install_ko_v5(target, fetch)
    assert all(u.startswith("https://huggingface.co/PaddlePaddle/") for u in urls)
    assert all(mod.KO_V5_COMMIT in u for u in urls)
    assert (target / mod.KO_V6_KEYS).read_text(encoding="utf-8") == "가\n나\n"
    assert mod.ko_v5_ready(target)
    # Chưa tải xong, hoặc nạp hỏng: đọc bằng một model, không báo lỗi.
    ocr, built = _fake_engine(monkeypatch, tmp_path)
    ocr._v5.state = "loading"
    built.clear()
    assert ocr._second_korean() is None and built == []
    ocr._v5.state = "ready"
    assert ocr._second_korean() is None and ocr._v5.state == "failed"


def test_korean_games_switch_to_v6_once_downloaded(monkeypatch, tmp_path):
    import threading
    import time

    gate = threading.Event()
    fetch = _v6_files(monkeypatch)

    def slow_fetch(url, dest):
        gate.wait(5)
        fetch(url, dest)

    ocr, built = _fake_engine(monkeypatch, tmp_path, slow_fetch)
    ocr._v6.state = None
    img = np.zeros((40, 80, 3), np.uint8)
    assert [ln.text for ln in ocr.recognize(img, "ko")] == ["thường"]  # đang tải, không chờ
    gate.set()
    for _ in range(100):
        if ocr._v6.state != "loading":
            break
        time.sleep(0.02)
    assert [(ln.text, ln.lang) for ln in ocr.recognize(img, "ko")] == [("v6", "ko")]
    assert [ln.text for ln in ocr.recognize(img, "ja")] == ["thường"]
    # Truyện tranh: chưa có model viết tay thì đọc bằng v6
    ocr._hw.state = "failed"
    assert [ln.text for ln in ocr.recognize_comic(img, "ko")] == ["v6"]
    # Lần mở sau: đã có trên máy thì dùng ngay, không động tới model cũ
    import dichtat.engines.ocr.rapid_ocr as mod

    built.clear()
    again = mod.RapidOcr("ko", hw_dir=tmp_path / "hw", v6_dir=tmp_path / "v6")
    assert [ln.text for ln in again.recognize(img)] == ["v6"]
    assert set(built) == {"ko-v6"}


def test_broken_v6_model_falls_back_for_the_session(monkeypatch, tmp_path):
    ocr, _ = _fake_engine(monkeypatch, tmp_path)
    good = type(ocr)._engine

    def engine(self, lang):
        if lang == "ko-v6":
            raise ValueError("tệp hỏng")
        return good(self, lang)

    monkeypatch.setattr(type(ocr), "_engine", engine)
    ocr._v6.state = "ready"
    img = np.zeros((40, 80, 3), np.uint8)
    assert [ln.text for ln in ocr.recognize(img, "ko")] == ["thường"]
    assert ocr._v6.state == "failed"


def _ja_files(monkeypatch):
    import hashlib

    import dichtat.engines.ocr.rapid_ocr as mod

    data = {"rec.onnx": b"model", "dict.txt": "あ\nい\n".encode()}
    monkeypatch.setattr(
        mod, "JA_GAME_FILES", {n: hashlib.sha256(b).hexdigest() for n, b in data.items()}
    )
    return lambda url, dest: dest.write_bytes(data[url.rsplit("/", 1)[1]])


def test_japanese_switches_to_the_game_model_once_downloaded(monkeypatch, tmp_path):
    import time

    import dichtat.engines.ocr.rapid_ocr as mod

    fetch, urls = _ja_files(monkeypatch), []
    _fake_engine(monkeypatch, tmp_path)
    folder = tmp_path / "ja"
    ocr = mod.RapidOcr("ja", fetch=lambda u, d: (urls.append(u), fetch(u, d)), ja_dir=folder)
    img = np.zeros((40, 80, 3), np.uint8)
    ocr.recognize(img)
    for _ in range(100):
        if ocr._ja_game.state != "loading":
            break
        time.sleep(0.02)
    assert [(ln.text, ln.lang) for ln in ocr.recognize(img)] == [("game", "ja")]
    assert len(urls) == 2 and all(mod.JA_GAME_COMMIT in u for u in urls)
    assert [ln.text for ln in ocr.recognize(img, "zh")] == ["thường"]  # tiếng Trung giữ model cũ


def test_japanese_reads_with_the_bundled_model_when_the_download_fails(monkeypatch, tmp_path):
    import dichtat.engines.ocr.rapid_ocr as mod

    _fake_engine(monkeypatch, tmp_path)
    ocr = mod.RapidOcr("ja", ja_dir=tmp_path / "ja")
    ocr._ja_game._download()  # mạng bị chặn trong test
    assert ocr._ja_game.state == "failed" and not mod.ja_game_ready(tmp_path / "ja")
    assert [ln.text for ln in ocr.recognize(np.zeros((40, 80, 3), np.uint8))] == ["thường"]


def test_japanese_game_model_gets_its_own_files_and_wider_crops(monkeypatch, tmp_path):
    import rapidocr

    import dichtat.engines.ocr.rapid_ocr as mod

    made = []

    class Engine:
        def __init__(self, params):
            made.append(params)

        def crop_text_regions(self, img, boxes):
            return "gốc"

    monkeypatch.setattr(rapidocr, "RapidOCR", Engine)
    folder = tmp_path / "ja"
    folder.mkdir()
    for name in mod.JA_GAME_FILES:
        (folder / name).write_bytes(b"x")
    ocr = mod.RapidOcr("ja", ja_dir=folder)
    assert list(ocr._engines) == ["ja-game"]  # có sẵn trên máy: không nạp thêm model thường
    assert made[0]["Rec.model_path"] == str(folder / "rec.onnx")
    assert made[0]["Rec.rec_keys_path"] == str(folder / "dict.txt")
    assert ocr._engines["ja-game"].crop_text_regions.__name__ == "crop_wide"


def _char_strip(widths_gaps, height=30):
    """Ảnh xám nền trắng với các khối đen giả làm chữ; trả về (ảnh, danh sách hộp 4 điểm)."""
    total = sum(w + g for w, g in widths_gaps) + 20
    img = np.full((height + 20, total), 245, np.uint8)
    boxes, x = [], 10
    for w, g in widths_gaps:
        img[10 : 10 + height, x : x + w] = 20
        boxes.append([[x, 10], [x + w, 10], [x + w, 10 + height], [x, 10 + height]])
        x += w + g
    return img, boxes


def test_add_word_spaces_from_ink_gaps():
    """Model chữ Hàn viết tay bỏ dấu cách ("코모나가정말좋았어!"): thêm lại theo khe trên ảnh."""
    from dichtat.engines.ocr.rapid_ocr import add_word_spaces

    # chữ cao 30 px: khe 4-8 px trong từ, 14 px giữa hai từ (ngưỡng 0,36 x 30 = 10,8 px)
    img, boxes = _char_strip([(26, 4), (26, 8), (26, 14), (26, 5), (26, 3), (10, 0)])
    chars = list(zip("코모나가정!", boxes, strict=True))
    assert add_word_spaces("코모나가정!", chars, img) == "코모나 가정!"
    # dấu cách có sẵn được giữ, không thêm lần nữa
    assert add_word_spaces("코모나 가정!", chars, img) == "코모나 가정!"
    # không thêm dấu cách trước dấu câu dù khe rộng
    img2, boxes2 = _char_strip([(26, 4), (26, 16), (10, 0)])
    assert add_word_spaces("코모!", list(zip("코모!", boxes2, strict=True)), img2) == "코모!"
    # số chữ không khớp hộp, dòng dọc, ảnh trống: giữ nguyên văn
    assert add_word_spaces("코모나", chars[:2], img) == "코모나"
    tall, tall_boxes = _char_strip([(10, 30), (10, 0)], height=200)
    assert add_word_spaces("가나", list(zip("가나", tall_boxes, strict=True)), tall) == "가나"
    blank = np.full_like(img, 245)
    assert add_word_spaces("코모나가정!", chars, blank) == "코모나가정!"
    # chữ sáng trên nền tối cũng đo được
    assert add_word_spaces("코모나가정!", chars, 255 - img) == "코모나 가정!"


@pytest.mark.skipif(not os.environ.get("DICHTAT_TEST_KOHW"), reason="cần model chữ Hàn viết tay")
def test_handwriting_model_output_gets_word_spaces():
    from PIL import Image, ImageDraw, ImageFont

    import dichtat.engines.ocr.rapid_ocr as mod

    font_path = "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"
    if not os.path.exists(font_path):
        pytest.skip("thiếu phông chữ Hàn")
    font = ImageFont.truetype(font_path, 30)
    ocr = mod.RapidOcr("ko", hw_dir=Path(os.environ["DICHTAT_TEST_KOHW"]), fetch=lambda u, d: None)
    for text in ["코모나가 정말 좋았어!", "시장님이 오셨어요 어서 가자", "안 돼, 그건 내 거야"]:
        img = Image.new("RGB", (480, 80), (250, 248, 240))
        ImageDraw.Draw(img).text((12, 20), text, fill=(30, 30, 40), font=font)
        assert [ln.text for ln in ocr._read(np.asarray(img), "ko-hw", "ko")] == [text]


def _box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _span(box):
    return float(box[:, 0].min()), float(box[:, 0].max())


def test_widen_ends_keeps_away_from_neighbours_and_edges():
    from dichtat.engines.ocr.rapid_ocr import END_MARGIN, widen_ends

    m = END_MARGIN * 20
    boxes = [_box(100, 10, 198, 30), _box(5, 50, 100, 70), _box(110, 50, 195, 70)]
    wide = widen_ends(boxes, 200)
    assert _span(wide[0]) == (100 - m, 199)  # không ra ngoài ảnh
    assert _span(wide[1]) == (0, 100)  # bên phải có khung sát trên cùng dòng
    assert _span(wide[2]) == (110, 199)
    assert np.array_equal(wide[0][:, 1], [10, 10, 30, 30])
    tall, tilted = _box(50, 10, 70, 120), [[10, 10], [110, 40], [105, 60], [5, 30]]
    kept = widen_ends([tall, tilted], 400)
    assert np.array_equal(kept, np.float32([tall, tilted]))
    assert widen_ends(np.empty((0, 4, 2)), 100).shape == (0, 4, 2)


@needs_ocr
@needs_font
@pytest.mark.parametrize(
    ("lang", "text"),
    [("zh", "一直没有领悟到这些"), ("zh", "一些要点摘要如下"), ("ja", "一部の疾患の原因は")],
)
def test_thin_first_character_is_kept(engines, lang, text):
    img = render([text], 26, fg=(250, 250, 250), bg=(30, 40, 50), lang=lang)
    lines = engines[lang].recognize(img)
    assert "".join(ln.text for ln in lines) == text
    ink = np.flatnonzero((img[:, :, 0] > 150).any(axis=0))
    assert lines[0].rect.x <= ink[0]  # khung che cả chữ 一


@pytest.mark.parametrize(
    ("size", "padded"),
    [
        ((80, 300), (96, 320)),  # 80 px bị ép còn 64, 300 px lên 288: đệm cả hai
        ((64, 320), (64, 320)),
        ((63, 641), (63, 641)),  # lệch dưới 2%: để nguyên
        ((10, 200), (32, 224)),
        ((80, 5000), (80, 5000)),  # ảnh lớn bị thu theo cạnh dài
    ],
)
def test_small_crops_are_padded_not_squashed(size, padded):
    img = np.random.default_rng(1).integers(0, 255, (*size, 3), np.uint8)
    out = keep_shape(img)
    assert out.shape[:2] == padded
    assert (out[: size[0], : size[1]] == img).all()
    assert (out[-1, -1] == img[-1, -1]).all()


def test_word_spaces_ignore_ink_of_the_line_above():
    """Chữ sít dòng: khung dòng lẫn chân dòng trên, làm lấp khe và tăng chiều cao nét."""
    from dichtat.engines.ocr.rapid_ocr import add_word_spaces

    img, boxes = _char_strip([(26, 4), (26, 14), (26, 5), (10, 0)])
    rows = np.flatnonzero((img != img[0, 0]).reshape(img.shape[0], -1).any(axis=1))
    top = int(rows[0])
    img = img.copy()
    img[top - 6 : top - 3] = 30  # mép dưới của dòng trên, chạy suốt chiều ngang
    tall = [np.asarray(b) - [[0, 8], [0, 8], [0, 0], [0, 0]] for b in boxes]
    chars = list(zip("코모나!", tall, strict=True))
    assert add_word_spaces("코모나!", chars, img) == "코모 나!"


def test_korean_sentences_get_a_space_after_the_full_stop():
    from dichtat.engines.ocr.rapid_ocr import space_after_stop

    assert space_after_stop("알았어.하지만 왜?몰라!") == "알았어. 하지만 왜? 몰라!"
    assert space_after_stop("3.5배 v1.2 네...") == "3.5배 v1.2 네..."
