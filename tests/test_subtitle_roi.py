"""Tự tìm vùng phụ đề (chế độ "chỉ dịch phụ đề")."""

from dichtat.core.models import Rect, TranslationContext
from dichtat.core.pipeline import ScreenPipeline
from dichtat.core.service import TranslationService
from dichtat.core.subtitle_roi import DEFAULT_ROI, SubtitleLocator, subtitle_boxes
from dichtat.engines.translate.mock import MockTranslator
from tests.conftest import FakeOcr, blank, paint

W, H = 1920, 1080


def test_subtitle_boxes_keep_centred_lines_in_lower_half_only():
    sub = Rect(560, 930, 800, 40)  # căn giữa, nửa dưới, cao 3,7%
    hud_corner = Rect(40, 980, 300, 30)  # tiền, đồng hồ ở góc
    icon = Rect(940, 900, 40, 40)  # biểu tượng vuông
    title = Rect(660, 100, 600, 50)  # tiêu đề nửa trên
    huge = Rect(300, 700, 1300, 200)  # khung lớn, không phải một dòng chữ
    wide_off_centre = Rect(200, 950, 1100, 36)  # câu dài lệch trái nhưng trùm qua giữa
    boxes = subtitle_boxes([sub, hud_corner, icon, title, huge, wide_off_centre], W, H)
    assert len(boxes) == 2
    x0, y0, x1, y1 = boxes[0]
    assert abs(x0 - 560 / W) < 1e-6 and abs(y1 - 970 / H) < 1e-6
    assert subtitle_boxes([sub], 0, H) == []


def test_locator_needs_two_scans_then_fits_room_for_two_lines():
    loc = SubtitleLocator()
    line = subtitle_boxes([Rect(660, 640, 600, 40)], W, H)  # phụ đề ở 60% chiều cao
    assert loc.feed(line, 1.0) is None and loc.current() == DEFAULT_ROI
    roi = loc.feed(line, 1.5)
    assert roi is not None and loc.roi == roi
    x, y, w, h = roi
    assert y < 640 / H and y + h > 680 / H  # trùm dòng phụ đề
    assert h >= 3.2 * 40 / H - 1e-3  # đủ chỗ cho phụ đề hai dòng (làm tròn 4 chữ số)
    assert 0.30 * 2 - 1e-6 <= w <= 0.46 * 2 + 1e-6 and abs(x + w / 2 - 0.5) < 1e-3
    assert loc.contains(Rect(700, 650, 500, 30), W, H)
    assert not loc.contains(Rect(700, 950, 500, 30), W, H)  # dải mặc định không còn dùng
    # dòng mới gần như cùng chỗ: không dời vùng (không nhảy liên tục)
    assert loc.feed(subtitle_boxes([Rect(662, 641, 598, 40)], W, H), 2.0) is None


def test_locator_forgets_old_positions():
    loc = SubtitleLocator()
    old = subtitle_boxes([Rect(660, 640, 600, 40)], W, H)
    loc.feed(old, 0.0)
    loc.feed(old, 1.0)
    new = subtitle_boxes([Rect(660, 960, 600, 40)], W, H)
    loc.feed(new, 400.0)
    roi = loc.feed(new, 401.0)
    assert roi is not None and roi[1] > 900 / H - 0.05  # chỗ cũ đã quá 5 phút: bỏ
    loc.reset()
    assert loc.roi is None and loc.hits == []


def test_pipeline_subtitle_mode_tracks_only_subtitles(db):
    """Video/đoạn phim: chỉ dòng phụ đề được dịch, chữ menu và góc màn hình bị bỏ."""
    fw, fh = 640, 360
    origin = Rect(0, 0, fw, fh)
    sub = Rect(170, 300, 300, 20)
    menu = Rect(20, 20, 200, 20)
    corner = Rect(500, 330, 120, 16)
    ocr = FakeOcr([("Where are you going?", sub), ("Options", menu), ("Gold 120", corner)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    clock = iter(range(100))
    pipe.subtitles, pipe.clock = SubtitleLocator(), lambda: float(next(clock))
    frame = blank(fh, fw)
    for r in (sub, menu, corner):
        paint(frame, r)
    ocr.frame = frame
    res = pipe.scan(frame, origin)
    assert [r.source_text for r in pipe.tracker.regions()] == ["Where are you going?"]
    out = pipe.translate(res.segments, TranslationContext())
    assert [t.text for t in out] == ["[vi] Where are you going?"]
    # Phụ đề đổi chỗ lên giữa màn hình (cảnh khác): thấy ở hai lần quét thì vùng dời theo
    high = Rect(170, 200, 300, 20)
    ocr.lines = [("Over here!", high), ("Options", menu)]
    for value in (120, 121, 122):
        frame = paint(blank(fh, fw), high, value)
        paint(frame, menu)
        ocr.frame = frame
        pipe.scan(frame, origin)
    assert [r.source_text for r in pipe.tracker.regions()] == ["Over here!"]
