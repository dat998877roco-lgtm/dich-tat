from dichtat.core.models import Rect, TranslationContext
from dichtat.core.pipeline import ScreenPipeline
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from tests.conftest import FakeOcr, blank, paint

ORIGIN = Rect(1000, 500, 320, 200)  # khung hình nằm ở (1000, 500) trên màn hình


def make(db, lines):
    ocr = FakeOcr(lines)
    tr = MockTranslator()
    pipe = ScreenPipeline(ocr, TranslationService(tr, db))
    return pipe, ocr, tr


def test_first_frame_translates_and_maps_to_screen_coords(db):
    pipe, ocr, _ = make(db, [("Hello hero", Rect(10, 10, 120, 20))])
    frame = paint(blank(), Rect(10, 10, 120, 20))
    ocr.frame = frame
    res = pipe.scan(frame, ORIGIN)
    assert len(res.segments) == 1
    region = pipe.tracker.get(res.segments[0].region_id)
    assert region.rect == Rect(1010, 510, 120, 20)
    out = pipe.translate(res.segments, TranslationContext())
    assert out[0].text == "[vi] Hello hero"


def test_static_frame_skips_ocr(db):
    pipe, ocr, _ = make(db, [("Hi", Rect(10, 10, 50, 20))])
    frame = paint(blank(), Rect(10, 10, 50, 20))
    ocr.frame = frame
    pipe.scan(frame, ORIGIN)
    calls = ocr.calls
    again = frame.copy()
    ocr.frame = again
    res = pipe.scan(again, ORIGIN)
    assert res.segments == [] and ocr.calls == calls


def test_changed_dialogue_gets_new_version_and_old_result_dropped(db):
    rect = Rect(20, 120, 200, 20)
    pipe, ocr, _ = make(db, [("Line one", rect)])
    f1 = paint(blank(), rect, 200)
    ocr.frame = f1
    seg_old = pipe.scan(f1, ORIGIN).segments

    ocr.lines = [("Line two", rect)]
    f2 = paint(blank(), rect, 90)
    ocr.frame = f2
    seg_new = pipe.scan(f2, ORIGIN).segments
    assert seg_new[0].region_id == seg_old[0].region_id
    assert seg_new[0].version == seg_old[0].version + 1

    # Bản dịch của câu cũ về trễ: bị loại, không tốn lượt dịch.
    assert pipe.translate(seg_old, TranslationContext()) == []
    out = pipe.translate(seg_new, TranslationContext())
    assert out[0].text == "[vi] Line two"


def test_partial_change_rescans_whole_known_region(db):
    rect = Rect(0, 100, 300, 20)
    pipe, ocr, _ = make(db, [("A long dialogue line", rect)])
    f1 = paint(blank(), rect, 200)
    ocr.frame = f1
    pipe.scan(f1, ORIGIN)

    ocr.lines = [("A long dialogue word", rect)]
    f2 = f1.copy()
    f2[100:120, 260:300, :3] = 10  # chỉ đuôi câu đổi
    ocr.frame = f2
    res = pipe.scan(f2, ORIGIN)
    assert [s.text for s in res.segments] == ["A long dialogue word"]


def test_longer_text_prioritised(db):
    pipe, ocr, _ = make(
        db,
        [("HP", Rect(5, 5, 30, 20)), ("Find the lost sword in the cave", Rect(5, 100, 300, 20))],
    )
    f = paint(paint(blank(), Rect(5, 5, 30, 20)), Rect(5, 100, 300, 20))
    ocr.frame = f
    res = pipe.scan(f, ORIGIN)
    assert [s.text for s in res.segments] == ["Find the lost sword in the cave", "HP"]
