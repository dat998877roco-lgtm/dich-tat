"""Chế độ truyện tranh: gom chữ theo vùng lời thoại do bộ dò trả về (ý tưởng và số đo của thread
nghiên cứu 24/12, Pepper&Carrot)."""

import hashlib

import numpy as np
import pytest

from dichtat.core.comic import ComicBox, join_horizontal, read_comic
from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect, TranslationContext
from dichtat.core.pipeline import ScreenPipeline
from dichtat.core.service import TranslationService
from dichtat.engines.detect.comic import (
    ComicDetectorProvider,
    boxes_from_output,
    install_model,
)
from dichtat.engines.translate.mock import MockTranslator
from tests.conftest import FakeOcr, blank, paint


def box(x, y, w, h, in_bubble=True):
    return ComicBox(Rect(x, y, w, h), 0.9, in_bubble)


def line(text, x, y, w, h=20, conf=0.98):
    return OcrLine(text, Rect(x, y, w, h), conf)


def test_adjacent_bubbles_stay_separate_and_text_outside_is_dropped():
    """Hai bong bóng sát nhau: gom theo khoảng cách thì dính lời hai nhân vật (app cũ sai 11-17
    câu ở truyện Trung); gom theo vùng dò được thì mỗi bong bóng một khối."""
    lines = [
        line("Where are you", 100, 100, 120),
        line("going?", 120, 122, 80),
        line("To the market,", 100, 150, 130),  # bong bóng bên dưới, sát ngay
        line("of course.", 110, 172, 100),
        line("Chapter 12 - Next page", 0, 0, 300),  # thanh trang web, ngoài mọi bong bóng
    ]
    merged = group_lines(lines[:4])
    assert len(merged) == 1  # cách cũ: dính làm một
    blocks = read_comic(
        np.zeros((300, 400, 4), np.uint8),
        [box(90, 95, 150, 50), box(90, 146, 150, 50)],
        lambda img: lines,
        "en",
    )
    assert [b.text for b in blocks] == ["Where are you going?", "To the market, of course."]
    assert blocks[0].rect == Rect(90, 95, 150, 50)


def test_vertical_japanese_reads_right_column_first_and_chinese_has_no_spaces():
    cols = [line("学校に", 100, 100, 22, 70), line("早く", 130, 100, 22, 50)]
    blocks = read_comic(
        np.zeros((300, 300, 4), np.uint8), [box(95, 95, 60, 80)], lambda i: cols, "ja"
    )
    assert [b.text for b in blocks] == ["早く学校に"]
    rows = [line("你好，", 100, 100, 60), line("朋友。", 100, 122, 60)]
    blocks = read_comic(
        np.zeros((300, 300, 4), np.uint8), [box(95, 95, 80, 50)], lambda i: rows, "zh"
    )
    assert [b.text for b in blocks] == ["你好，朋友。"]


def test_doubtful_bubble_is_read_again_zoomed_and_better_reading_wins():
    """Chữ Hàn sít dòng: lần đọc cả màn hình gộp hai dòng làm một (chữ vô nghĩa, tin cậy thấp);
    đọc lại vùng đó ở ảnh phóng 2 lần ra hai dòng đúng (thread nghiên cứu: 46 -> 90/108 câu)."""
    image = np.zeros((400, 400, 4), np.uint8)
    calls = []

    def recognize(img):
        calls.append(img.shape[:2])
        if img.shape[:2] == (400, 400):
            return [line("뭐야이건정말", 100, 100, 120, 30, conf=0.55)]
        # ảnh phóng: vùng (90..250, 90..170) nới 10 điểm ảnh, phóng 2 lần
        return [line("뭐야 이건", 40, 40, 200, 36), line("정말?", 40, 90, 120, 36)]

    blocks = read_comic(image, [box(100, 100, 140, 60)], recognize, "ko")
    assert len(calls) == 2 and calls[1] == ((60 + 20) * 2, (140 + 20) * 2)
    assert [b.text for b in blocks] == ["뭐야 이건 정말?"]
    # toạ độ đổi về ảnh gốc
    assert blocks[0].lines[0].rect == Rect(90 + 20, 90 + 20, 100, 18)
    # Lần đọc lại tệ hơn thì giữ lần đầu
    blocks = read_comic(
        image,
        [box(100, 100, 140, 60)],
        lambda img: (
            [line("뭐야이건정말", 100, 100, 120, 30, conf=0.55)]
            if img.shape[:2] == (400, 400)
            else []
        ),
        "ko",
    )
    assert [b.text for b in blocks] == ["뭐야이건정말"]


def test_join_horizontal_orders_fragments_in_a_row():
    parts = [line("world", 160, 100, 60), line("Hello", 100, 102, 50), line("again", 100, 130, 60)]
    assert join_horizontal(parts) == "Hello world again"


def test_model_output_filters_bubbles_low_scores_and_duplicates():
    labels = np.array([1, 0, 2, 1, 1])
    boxes = np.array(
        [
            [10, 10, 110, 60],  # chữ trong bong bóng
            [0, 0, 200, 200],  # bong bóng: bỏ
            [300, 20, 380, 50],  # chữ ngoài bong bóng
            [12, 12, 108, 58],  # trùng khung đầu: bỏ
            [500, 500, 600, 600],  # điểm thấp: bỏ
        ],
        np.float32,
    )
    scores = np.array([0.95, 0.99, 0.8, 0.7, 0.2], np.float32)
    out = boxes_from_output(labels, boxes, scores, 400, 300)
    assert [(b.rect, b.in_bubble) for b in out] == [
        (Rect(10, 10, 100, 50), True),
        (Rect(300, 20, 80, 30), False),
    ]


def test_install_model_checks_sha_and_leaves_nothing_behind(tmp_path):
    data = b"onnx model bytes"
    target = tmp_path / "models" / "comic" / "detector.onnx"

    def fetch(url, dest):
        dest.write_bytes(data)

    install_model(
        target, url="https://x/detector.onnx", sha256=hashlib.sha256(data).hexdigest(), fetch=fetch
    )
    assert target.read_bytes() == data
    target.unlink()
    with pytest.raises(OSError, match="sai mã"):
        install_model(target, url="u", sha256="0" * 64, fetch=fetch)
    assert list(target.parent.iterdir()) == []


def test_provider_downloads_in_background_then_gives_detector(tmp_path):
    import threading

    target = tmp_path / "detector.onnx"
    gate = threading.Event()
    status = []

    def installer(path):
        gate.wait(2)
        path.write_bytes(b"x")

    made = []
    prov = ComicDetectorProvider(
        target,
        on_status=lambda text, serious: status.append(text),
        installer=installer,
        factory=lambda p: made.append(p) or "detector",
    )
    assert prov.get() is None  # đang tải: luồng quét không đứng chờ
    assert prov.get() is None
    gate.set()
    prov._thread.join(2)
    assert prov.get() == "detector" and made == [target]
    assert any("11 MB" in s for s in status)

    # Tải lỗi: báo, rồi chỉ thử lại sau một lúc
    now = [0.0]
    tries = []

    def broken(path):
        tries.append(now[0])
        raise OSError("mất mạng")

    prov = ComicDetectorProvider(
        tmp_path / "other.onnx", on_status=lambda *a: None, installer=broken, clock=lambda: now[0]
    )
    assert prov.get() is None
    prov._thread.join(2)
    now[0] = 30.0
    assert prov.get() is None and len(tries) == 1
    now[0] = 500.0
    prov.get()
    prov._thread.join(2)
    assert len(tries) == 2


class FakeDetector:
    def __init__(self, boxes):
        self.boxes = boxes
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        return list(self.boxes)


ORIGIN = Rect(1000, 500, 320, 200)


def test_pipeline_comic_mode_reads_bubbles_only_when_page_is_still(db):
    frame = blank()
    paint(frame, Rect(20, 20, 120, 40))
    paint(frame, Rect(20, 64, 120, 40))
    ocr = FakeOcr(
        [
            ("Hello there,", Rect(24, 22, 110, 18)),
            ("friend.", Rect(24, 41, 60, 18)),
            ("Who are", Rect(24, 66, 80, 18)),
            ("you?", Rect(24, 85, 50, 18)),
        ]
    )
    ocr.frame = frame
    det = FakeDetector([box(20, 20, 120, 40), box(20, 64, 120, 40)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db), follow_scroll=True)
    pipe.comic = det
    first = pipe.scan(frame, ORIGIN)  # khung đầu: coi như đang đổi, chưa đọc
    assert first.segments == [] and det.calls == 0
    second = pipe.scan(frame, ORIGIN)
    assert det.calls == 1
    assert [s.text for s in second.segments] == ["Hello there, friend.", "Who are you?"]
    rects = sorted((r.rect for r in pipe.tracker.regions()), key=lambda r: (r.y, r.x))
    assert rects == [Rect(1020, 520, 120, 40), Rect(1020, 564, 120, 40)]
    pipe.translate(second.segments, TranslationContext())
    again = pipe.scan(frame, ORIGIN)  # vẫn đứng yên: không dò lại
    assert again.segments == [] and det.calls == 1
    # Trang đổi hẳn (chuyển trang): đợi đứng yên rồi mới dò lại
    frame2 = blank()
    paint(frame2, Rect(20, 120, 200, 40))
    ocr.frame, ocr.lines = frame2, [("Next page text.", Rect(24, 124, 150, 18))]
    det.boxes = [box(20, 120, 200, 40)]
    pipe.scan(frame2, ORIGIN)
    assert det.calls == 1
    res = pipe.scan(frame2, ORIGIN)
    assert det.calls == 2 and [s.text for s in res.segments] == ["Next page text."]
    assert [r.source_text for r in pipe.tracker.regions()] == ["Next page text."]


def test_pipeline_comic_mode_uses_the_ocr_comic_reader(db):
    """Bộ đọc có cách đọc riêng cho truyện (RapidOCR: model chữ Hàn viết tay) thì chế độ truyện
    tranh dùng cách đó; quét thường vẫn dùng recognize."""

    class ComicOcr(FakeOcr):
        comic_calls = 0

        def recognize_comic(self, image, lang=None):
            self.comic_calls += 1
            return self.recognize(image, lang)

    frame = blank()
    paint(frame, Rect(20, 20, 120, 40))
    ocr = ComicOcr([("Hello there,", Rect(24, 22, 110, 18))])
    ocr.frame = frame
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db), follow_scroll=True)
    pipe.comic = FakeDetector([box(20, 20, 120, 40)])
    pipe.scan(frame, ORIGIN)
    res = pipe.scan(frame, ORIGIN)
    assert [s.text for s in res.segments] == ["Hello there,"] and ocr.comic_calls >= 1


def test_comic_reader_reaches_the_engine_through_adaptive_ocr(db):
    """Bộ quét bọc OCR trong AdaptiveOcr: cách đọc riêng cho truyện phải đi xuyên qua lớp bọc
    (laptop 24/12: thiếu nên model chữ Hàn viết tay đã tải mà không được dùng)."""
    from dichtat.app.window_mode import AdaptiveOcr

    class ComicOcr(FakeOcr):
        comic_calls = 0

        def recognize_comic(self, image, lang=None):
            self.comic_calls += 1
            return self.recognize(image, lang)

    frame = blank()
    paint(frame, Rect(20, 20, 120, 40))
    engine = ComicOcr([("Hello there,", Rect(24, 22, 110, 18))])
    engine.frame = frame
    pipe = ScreenPipeline(
        AdaptiveOcr(engine), TranslationService(MockTranslator(), db), follow_scroll=True
    )
    pipe.comic = FakeDetector([box(20, 20, 120, 40)])
    pipe.scan(frame, ORIGIN)
    res = pipe.scan(frame, ORIGIN)
    assert [s.text for s in res.segments] == ["Hello there,"] and engine.comic_calls >= 1
    plain = FakeOcr([("Hi", Rect(24, 22, 40, 18))])  # bộ OCR không có cách đọc riêng: đọc thường
    plain.frame = frame
    assert [ln.text for ln in AdaptiveOcr(plain).recognize_comic(frame, "en")] == ["Hi"]


def test_dialogue_gets_the_room_of_its_bubble():
    """Tiếng Việt dài hơn chữ Trung/Hàn nhiều: bản dịch đặt trong phần trong của bong bóng, không
    chỉ trong khung chữ gốc (laptop 24/12: 'Komon', '...nhưng' bị cắt)."""
    from dichtat.core.comic import drawing_room

    labels = np.array([0, 1, 1, 0], np.int64)
    boxes = np.array(
        [
            [100, 100, 300, 260],  # bong bóng
            [170, 150, 230, 210],  # lời thoại trong bong bóng
            [500, 40, 560, 60],  # lời thoại không có bong bóng nào quanh
            [0, 0, 400, 300],  # bong bóng lớn hơn cũng chứa: lấy cái nhỏ nhất
        ],
        np.float32,
    )
    scores = np.array([0.9, 0.95, 0.9, 0.8], np.float32)
    out = boxes_from_output(labels, boxes, scores, 640, 480)
    inside = next(b for b in out if b.rect == Rect(170, 150, 60, 60))
    alone = next(b for b in out if b.rect == Rect(500, 40, 60, 20))
    assert inside.bubble == Rect(100, 100, 200, 160) and alone.bubble is None
    room = drawing_room(inside)
    assert room == Rect(128, 122, 144, 115)  # 72% bong bóng quanh tâm, ôm trọn chữ gốc
    assert drawing_room(alone) == alone.rect
    # Chữ gốc lệch ra ngoài phần 72%: khung vẽ vẫn che hết chữ gốc
    wide = ComicBox(Rect(110, 170, 180, 20), 0.9, True, Rect(100, 100, 200, 160))
    r = drawing_room(wide)
    assert r.x <= 110 and r.right >= 290 and r.y <= 122 and r.bottom >= 237


def test_drawing_room_covers_every_line_read_into_the_dialogue():
    """Laptop 25/12, truyện Hàn với bộ dò 11 MB: nét chữ gốc lòi ra cạnh hoặc dưới bản dịch. Khung
    chữ của bộ dò hẹp hơn dòng chữ thật; dòng vẫn được nhận (tâm trong khung) nhưng phần thò ra
    ngoài không được che. Khung vẽ phải ôm trọn mọi dòng đã đọc, có bong bóng hay không."""
    from dichtat.core.comic import drawing_room, read_comic

    alone = ComicBox(Rect(200, 100, 80, 40), 0.9, False)
    wide = line("간판 앞에서 보자", 190, 104, 110, 22)  # thò ra trái 10, phải 20
    below = line("내일", 210, 132, 40, 20)  # thò xuống dưới 12
    r = drawing_room(alone, [wide, below])
    assert (r.x, r.y, r.right, r.bottom) == (190, 100, 300, 152)
    assert drawing_room(alone) == alone.rect

    bubble = ComicBox(Rect(170, 150, 60, 60), 0.9, True, Rect(100, 100, 200, 160))
    low = line("끝", 180, 200, 40, 50)  # dòng cuối dài quá đáy phần 72% của bong bóng
    assert drawing_room(bubble, [low]).bottom == 250

    image = np.zeros((300, 400, 3), np.uint8)
    blocks = read_comic(image, [alone], lambda img: [wide, below], "ko")
    assert [b.rect for b in blocks] == [Rect(190, 100, 110, 52)]


def test_read_comic_returns_bubble_room_as_block_rect():
    from dichtat.core.comic import read_comic

    image = np.zeros((300, 400, 3), np.uint8)
    box = ComicBox(Rect(170, 150, 60, 60), 0.9, True, Rect(100, 100, 200, 160))
    line = OcrLine("你好", Rect(175, 160, 50, 20), 0.99, "zh")
    blocks = read_comic(image, [box], lambda img: [line] if img.shape[0] == 300 else [], "zh")
    assert [(b.text, b.rect) for b in blocks] == [("你好", Rect(128, 122, 144, 115))]


def test_weak_boxes_come_back_marked_and_never_replace_strong_ones():
    labels = np.array([1, 2, 1, 0, 2])
    boxes = np.array(
        [
            [10, 10, 110, 60],  # chắc
            [300, 20, 380, 50],  # chữ tượng thanh, điểm thấp: yếu
            [12, 12, 108, 58],  # trùng khung chắc: bỏ
            [0, 100, 200, 200],  # bong bóng điểm thấp: bỏ
            [300, 200, 380, 250],  # quá thấp: bỏ
        ],
        np.float32,
    )
    scores = np.array([0.95, 0.22, 0.25, 0.2, 0.05], np.float32)
    out = boxes_from_output(labels, boxes, scores, 400, 300, weak_score=0.15)
    assert [(b.rect, b.weak, b.in_bubble) for b in out] == [
        (Rect(10, 10, 100, 50), False, True),
        (Rect(300, 20, 80, 30), True, False),
    ]


def test_sure_line_in_a_weak_box_is_kept_without_reading_again():
    """Chữ tượng thanh ngoài bong bóng: bộ dò chấm điểm thấp, nhưng lượt OCR cả màn hình đã đọc
    chắc thì giữ. Dòng đọc không chắc, chữ Latin và chữ ngoài mọi khung vẫn bỏ."""
    lines = [
        line("你好", 100, 100, 60),
        line("咔嗒", 300, 40, 50),
        line("鸣嗡", 300, 120, 50, conf=0.6),
        line("Top 10", 300, 200, 50),
        line("首页", 0, 0, 40),
    ]
    calls = []

    def recognize(img):
        calls.append(img.shape)
        return lines

    weak = [ComicBox(Rect(295, y, 60, 30), 0.3, False, weak=True) for y in (35, 115, 195)]
    image = np.zeros((300, 400, 4), np.uint8)
    blocks = read_comic(image, [box(90, 95, 80, 30), *weak], recognize, "zh")
    assert [b.text for b in blocks] == ["咔嗒", "你好"]
    assert len(calls) == 1
    assert read_comic(image, weak, recognize, "zh") == []  # không có lời thoại nào: không OCR
    assert len(calls) == 1
    english = read_comic(image, [box(90, 95, 80, 30), *weak], recognize, "en")
    assert [b.text for b in english] == ["你好"]  # chỉ tiếng Trung dùng khung yếu


def test_pipeline_comic_mode_reads_again_after_a_short_cover(db):
    """Cửa sổ khác che lời thoại rồi biến mất giữa hai lần quét: trang trông y như cũ nhưng lời
    thoại đã bị xoá thì phải dò và đọc lại."""
    frame = blank()
    paint(frame, Rect(20, 20, 120, 40))
    ocr = FakeOcr([("Hello there.", Rect(24, 22, 110, 18))])
    ocr.frame = frame
    det = FakeDetector([box(20, 20, 120, 40)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    pipe.comic = det
    pipe.scan(frame, ORIGIN)
    first = pipe.scan(frame, ORIGIN)
    assert [s.text for s in first.segments] == ["Hello there."]
    masked = frame.copy()
    masked[10:70, 10:160, :3] = 0
    cover = Rect(ORIGIN.x + 10, ORIGIN.y + 10, 150, 60)
    assert pipe.quick_check(masked, ORIGIN, hidden=[cover]) == [first.segments[0].region_id]
    res = pipe.scan(frame, ORIGIN)
    assert [s.text for s in res.segments] == ["Hello there."]
    calls = det.calls
    pipe.scan(frame, ORIGIN)
    assert det.calls == calls


def test_bubble_with_a_missing_row_is_read_again_and_deeper():
    """Dòng đầu, dòng cuối đọc rất chắc nhưng hai dòng giữa bị bỏ: khoảng trống báo có sót."""
    image = np.zeros((400, 400, 4), np.uint8)
    sizes = []

    def recognize(img):
        sizes.append(img.shape[:2])
        if img.shape[:2] == (400, 400):
            return [line("첫째줄", 100, 100, 120, 20), line("넷째줄", 100, 160, 120, 20)]
        if img.shape[1] == 320:  # phóng 2 lần: vẫn sót
            return [line("첫째줄", 20, 20, 240, 40)]
        rows = ["첫째줄", "둘째줄", "셋째줄", "넷째줄"]
        return [line(t, 30, 30 + 60 * i, 360, 60) for i, t in enumerate(rows)]

    blocks = read_comic(image, [box(100, 100, 140, 80)], recognize, "ko")
    assert len(sizes) == 3 and sizes[2][1] == 480
    assert [b.text for b in blocks] == ["첫째줄 둘째줄 셋째줄 넷째줄"]


@pytest.mark.parametrize(
    ("rows", "text"),
    [
        (["THIS IS HAPPEN-", "ING TO US!"], "THIS IS HAPPENING TO US!"),
        (["HE IS A WELL-", "KNOWN MAN"], "HE IS A WELL-KNOWN MAN"),
        (["W-", "WHAT?"], "W-WHAT?"),
        (["BUT I--", "WAIT!"], "BUT I-- WAIT!"),
        (["CHAPTER 3 -", "THE END"], "CHAPTER 3 - THE END"),
    ],
)
def test_words_cut_at_the_end_of_a_row_are_joined(rows, text):
    lines = [line(t, 10, 10 + 30 * i, 200) for i, t in enumerate(rows)]
    assert join_horizontal(lines) == text
