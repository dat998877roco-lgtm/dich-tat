"""Xét chữ còn hay mất bằng nét chữ (core/presence.py, theo thread nghiên cứu quét game 24/12)."""

import numpy as np

from dichtat.core.models import Rect
from dichtat.core.pipeline import ScreenPipeline
from dichtat.core.presence import ink_rms, ink_signature, ink_verdict, worth_tracking
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from tests.conftest import FakeOcr

RECT = Rect(20, 40, 200, 24)
ORIGIN = Rect(1000, 500, 320, 200)


def text_frame(seed, bg=90, ink=230):
    rng = np.random.default_rng(seed)
    frame = np.full((200, 320, 4), bg, np.uint8)
    strokes = rng.integers(0, 2, size=(-(-RECT.h // 3), -(-RECT.w // 3))).repeat(3, 0).repeat(3, 1)
    patch = frame[RECT.y : RECT.bottom, RECT.x : RECT.right, :3]
    patch[strokes[: RECT.h, : RECT.w] == 1] = ink
    return frame


def test_dimmed_screen_keeps_text_but_other_text_or_nothing_is_not_same():
    frame = text_frame(1)
    sig = ink_signature(frame, RECT)
    assert sig is not None and sig.clear
    assert ink_verdict(sig, frame, RECT) == "same"
    dimmed = frame.copy()
    dimmed[:, :, :3] = (dimmed[:, :, :3] * 0.35).astype(np.uint8)  # hộp thoại mở, màn tối 65%
    assert ink_verdict(sig, dimmed, RECT) == "same"
    assert ink_verdict(sig, text_frame(2), RECT) in ("gone", "changed")  # chữ khác cùng màu
    assert ink_verdict(sig, np.full_like(frame, 90), RECT) == "gone"
    assert ink_verdict(None, frame, RECT) == "unsure"
    assert ink_verdict(sig, frame, Rect(0, 0, 3, 3)) == "unsure"


def test_worth_tracking_drops_specks_and_bare_numbers():
    for junk in ("●", "4", "N", "1 2", "··"):
        assert not worth_tracking(junk, "en")
    for ok in ("OK", "Gold Pass", "LP 8000"):
        assert worth_tracking(ok, "en")
    assert worth_tracking("中", "zh") and worth_tracking("ね", "ja")
    assert worth_tracking("네", "ko") and not worth_tracking("中", "en")


def test_worth_tracking_drops_frame_rate_counter():
    """Laptop 25/12, Master Duel: bộ đếm FPS ở góc màn hình đổi chữ mỗi giây và bị dịch lại mãi."""
    for counter in (
        "14.4 FPS",
        "136 FPS",
        "FPs",
        "FPS: 60",
        "60fps",
        "fps 59,9",
        "u3 FPS",
        "141 FPS>",
        "uS FPS",
        "Iao FPs",
    ):
        assert not worth_tracking(counter, "en")
    for ok in ("FPS mode", "Best FPS games", "Show FPS counter", "Max FPS", "Limit FPS", "MAX FPS"):
        assert worth_tracking(ok, "en")


def test_quick_check_keeps_text_when_screen_dims_behind_a_dialog(db):
    frame = text_frame(1)
    ocr = FakeOcr([("Gold Pass", RECT)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = frame
    rid = pipe.scan(frame, ORIGIN).segments[0].region_id
    dimmed = frame.copy()
    dimmed[:, :, :3] = (dimmed[:, :, :3] * 0.35).astype(np.uint8)
    assert pipe.quick_check(dimmed, ORIGIN) == [] and pipe.tracker.get(rid) is not None
    assert pipe.quick_check(np.full_like(frame, 90), ORIGIN) == [rid]


def test_text_gone_from_patterned_background_is_removed_quickly(db):
    """Chữ mất trên nền có hoa văn: nét còn hơi giống (không đủ "gone") nhưng ảnh đổi hẳn, thì
    vẫn là mất, xoá ngay ở lần kiểm tra nhanh."""
    frame = text_frame(1, bg=90, ink=230)
    ocr = FakeOcr([("Not Set", RECT)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = frame
    rid = pipe.scan(frame, ORIGIN).segments[0].region_id
    # Nền mới: cùng hoa văn nét (một nửa nét cũ còn) nhưng sáng hẳn lên
    after = frame.copy()
    patch = after[RECT.y : RECT.bottom, RECT.x : RECT.right, :3]
    patch[:, RECT.w // 2 :] = 250
    patch[:, : RECT.w // 2] = np.minimum(255, patch[:, : RECT.w // 2].astype(int) + 140)
    verdict = ink_verdict(pipe._inks[rid], after, RECT)
    assert verdict == "changed"
    assert pipe.quick_check(after, ORIGIN) == [rid]


def card_art(seed):
    """Tranh lá bài nhiều nét, tương phản cao, khác hẳn chữ cũ."""
    rng = np.random.default_rng(seed)
    art = rng.integers(0, 256, size=(-(-RECT.h // 4), -(-RECT.w // 4), 1)).repeat(4, 0).repeat(4, 1)
    return art[: RECT.h, : RECT.w].repeat(3, axis=2).astype(np.uint8)


def test_faint_text_replaced_by_busy_picture_is_removed_after_two_quick_checks(db):
    """Master Duel 24/12: 'Not Set' xám mờ mất đi, sau lưng là tranh lá bài nhiều nét: nét chữ chỉ
    ra "changed", độ sáng đổi vừa, nên trước đây nằm lại 2,9 s. Giờ tương quan ảnh thu nhỏ thấp hai
    lần kiểm tra nhanh liền nhau là xoá."""
    frame = text_frame(1, bg=55, ink=95)
    ocr = FakeOcr([("Not Set", RECT)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = frame
    rid = pipe.scan(frame, ORIGIN).segments[0].region_id
    assert not pipe._inks[rid].clear  # chữ chìm: nét không bao giờ tự kết luận "gone"
    after = frame.copy()
    after[RECT.y : RECT.bottom, RECT.x : RECT.right, :3] = (card_art(7) * 0.35 + 30).astype(
        np.uint8
    )
    assert ink_verdict(pipe._inks[rid], after, RECT) == "changed"
    assert pipe.quick_check(after, ORIGIN) == []  # một lần thấp: có thể chỉ là chớp sáng
    assert pipe.quick_check(after, ORIGIN) == [rid]


def test_faint_text_survives_dimming_and_one_flash(db):
    frame = text_frame(1, bg=55, ink=95)
    ocr = FakeOcr([("Not Set", RECT)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = frame
    rid = pipe.scan(frame, ORIGIN).segments[0].region_id
    dimmed = frame.copy()
    dimmed[:, :, :3] = (dimmed[:, :, :3] * 0.35).astype(np.uint8)
    flash = frame.copy()  # vệt sáng quét qua nút (tương quan ảnh thu nhỏ tụt còn ~0,36)
    glow = np.clip(120 - np.abs(np.arange(RECT.w) - 60) * 3, 0, 120)
    patch = flash[RECT.y : RECT.bottom, RECT.x : RECT.right, :3]
    patch[:] = np.minimum(255, patch.astype(int) + glow[None, :, None])
    for shot in (dimmed, flash, frame, flash, frame, dimmed, dimmed):
        assert pipe.quick_check(shot, ORIGIN) == []
    assert pipe.tracker.get(rid) is not None


def test_text_still_there_after_ocr_miss_is_kept_even_on_busy_background(db):
    """OCR sót chữ một lần (nền động) mà chữ vẫn y nguyên: không xoá."""
    frame = text_frame(1, bg=55, ink=95)
    frame[RECT.y : RECT.bottom, RECT.x : RECT.right, :3] //= 2
    frame[RECT.y : RECT.bottom, RECT.x : RECT.right, :3] += card_art(3) // 4
    ocr = FakeOcr([("Not Set", RECT)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = frame
    rid = pipe.scan(frame, ORIGIN).segments[0].region_id
    ocr.lines = []  # OCR không thấy gì lần này
    sparkles = frame.copy()
    for x in range(RECT.x + 5, RECT.right, 37):  # hạt sáng bay qua chữ: chỗ đó được OCR lại
        sparkles[RECT.y + 8 : RECT.y + 11, x : x + 3, :3] = 255
    ocr.frame = sparkles
    pipe.scan(sparkles, ORIGIN)
    assert pipe.tracker.get(rid) is not None


def _under_panel(frame, alpha=0.9, color=(60, 28, 40)):
    """Bảng trong mờ (độ đục `alpha`) phủ cả khung hình (màu theo thứ tự BGR)."""
    out = frame.copy()
    mixed = frame[:, :, :3].astype(np.float32) * (1 - alpha) + np.array(color) * alpha
    out[:, :, :3] = mixed.astype(np.uint8)
    return out


def test_ink_rms_drops_under_translucent_panel_but_not_when_dimmed():
    frame = text_frame(1)
    sig = ink_signature(frame, RECT)
    assert abs(ink_rms(sig, frame, RECT) - sig.rms) < 1e-3
    panel = _under_panel(frame)
    assert ink_verdict(sig, panel, RECT) == "same"  # nét y cũ, chỉ chìm đi
    assert ink_rms(sig, panel, RECT) < 0.15 * sig.rms
    dimmed = frame.copy()
    dimmed[:, :, :3] = (dimmed[:, :, :3] * 0.35).astype(np.uint8)
    assert ink_rms(sig, dimmed, RECT) > 0.3 * sig.rms


def test_text_under_translucent_panel_is_hidden_then_shown_again(db):
    frame = text_frame(1)
    ocr = FakeOcr([("Exchange rewards", RECT)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = frame
    segs = pipe.scan(frame, ORIGIN).segments
    rid = segs[0].region_id
    from dichtat.core.models import TranslationContext

    assert pipe.translate(segs, TranslationContext())
    # Bảng lá bài trong mờ 90% trượt đè lên: vùng còn, bản dịch giữ, nhưng ẩn.
    panel = _under_panel(frame)
    pipe.fade_changed = False
    assert pipe.quick_check(panel, ORIGIN) == []
    region = pipe.tracker.get(rid)
    assert region is not None and region.faded and pipe.fade_changed
    ocr.frame = panel
    res = pipe.scan(panel, ORIGIN)  # OCR vẫn đọc được chữ chìm: không tạo vùng mới
    assert res.segments == [] and [r.region_id for r in pipe.tracker.regions()] == [rid]
    assert pipe.tracker.get(rid).faded
    # Màn chỉ tối đi (hộp thoại): vẫn hiện.
    dimmed = frame.copy()
    dimmed[:, :, :3] = (dimmed[:, :, :3] * 0.35).astype(np.uint8)
    pipe.quick_check(dimmed, ORIGIN)
    region = pipe.tracker.get(rid)
    assert region is not None and not region.faded
    # Bảng đi: hiện lại ngay với bản dịch cũ, không dịch lại.
    pipe.quick_check(panel, ORIGIN)
    assert pipe.tracker.get(rid).faded
    pipe.quick_check(frame, ORIGIN)
    region = pipe.tracker.get(rid)
    assert not region.faded and region.translated_text == "[vi] Exchange rewards"
    assert not region.needs_translation


def _sparse_text_frame(bg=70, ink=235):
    """Chữ thưa như chữ thật (nét ~25% khung), để trung vị khung là màu nền."""
    rng = np.random.default_rng(7)
    frame = np.full((200, 320, 4), bg, np.uint8)
    strokes = rng.random((-(-RECT.h // 3), -(-RECT.w // 3))) < 0.25
    strokes = strokes.repeat(3, 0).repeat(3, 1)[: RECT.h, : RECT.w]
    frame[RECT.y : RECT.bottom, RECT.x : RECT.right, :3][strokes] = ink
    return frame


def test_whole_screen_dimmed_for_dialog_keeps_translation_but_fading_text_hides_it(db):
    """Master Duel mở hộp thoại làm cả màn tối còn ~0,2 (vết thật B 25/12): bản dịch nền giữ
    nguyên, không chớp. Chữ mờ dần trên nền giữ nguyên độ sáng thì ẩn; tối gần đen thì cũng ẩn."""
    frame = _sparse_text_frame()
    ocr = FakeOcr([("Daily", RECT)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = frame
    segs = pipe.scan(frame, ORIGIN).segments
    rid = segs[0].region_id
    from dichtat.core.models import TranslationContext

    assert pipe.translate(segs, TranslationContext())

    def faded_after(img):
        pipe.quick_check(img, ORIGIN)
        region = pipe.tracker.get(rid)
        assert region is not None and region.translated_text == "[vi] Daily"
        return region.faded

    def dim(k):
        out = frame.copy()
        out[:, :, :3] = (out[:, :, :3] * k).astype(np.uint8)
        return out

    assert not faded_after(dim(0.2))
    assert not faded_after(frame)
    fading = frame.copy()  # nét pha về màu nền còn 15%, nền y nguyên
    fading[:, :, :3] = (70 + (frame[:, :, :3].astype(np.float32) - 70) * 0.15).astype(np.uint8)
    assert faded_after(fading)
    assert not faded_after(frame)
    assert faded_after(dim(0.08))
    assert faded_after(_under_panel(frame))
    assert not faded_after(frame)


def test_whole_screen_dim_keeps_label_whose_brightest_moment_was_a_highlight(db):
    """Vết Master Duel thật B 25/12: hộp 'Deck Reset' làm cả màn tối còn ~0,25 so với khung trước,
    nhưng 'Related Cards' từng sáng hơn hẳn (nút được chọn) nên chỉ còn 0,08 lần lúc rõ nhất và bị
    ẩn rồi hiện lại (chớp). Phần lớn vùng cùng tụt một tỉ lệ thì là màn tối đi: giữ cả. Bảng trong
    mờ đè lên một vùng thì vùng đó vẫn ẩn, kể cả sau khi màn sáng lại."""
    from dichtat.core.models import TranslationContext

    rows = [Rect(20, 10 + 50 * i, 200, 18) for i in range(4)]
    rng = np.random.default_rng(3)
    masks = [
        (rng.random((-(-r.h // 3), -(-r.w // 3))) < 0.25).repeat(3, 0).repeat(3, 1)[: r.h, : r.w]
        for r in rows
    ]

    def screen(inks):
        frame = np.full((200, 320, 4), 70, np.uint8)
        for rect, mask, ink in zip(rows, masks, inks, strict=True):
            frame[rect.y : rect.bottom, rect.x : rect.right, :3][mask] = ink
        return frame

    names = ["Related Cards", "Generate", "Fire Deck", "Water Deck"]  # không có trong bảng nút
    highlighted = screen([250, 200, 200, 200])
    normal = screen([120, 200, 200, 200])  # nút hết sáng: nét còn ~0,28 lần lúc rõ nhất
    ocr = FakeOcr(list(zip(names, rows, strict=True)))
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = highlighted
    segs = pipe.scan(highlighted, ORIGIN).segments
    assert len(segs) == 4 and pipe.translate(segs, TranslationContext())
    ids = {s.text: s.region_id for s in segs}

    def faded_after(img):
        pipe.quick_check(img, ORIGIN)
        regions = [pipe.tracker.get(ids[name]) for name in names]
        assert all(r is not None and r.translated_text == f"[vi] {r.source_text}" for r in regions)
        return [r.faded for r in regions]

    assert faded_after(normal) == [False] * 4
    dimmed = normal.copy()
    dimmed[:, :, :3] = (dimmed[:, :, :3] * 0.25).astype(np.uint8)
    assert faded_after(dimmed) == [False] * 4
    assert faded_after(dimmed) == [False] * 4
    assert faded_after(normal) == [False] * 4
    panel = normal.copy()
    y0 = rows[3].y - 4
    panel[y0:, :, :3] = _under_panel(normal)[y0:, :, :3]
    assert faded_after(panel) == [False, False, False, True]
    assert faded_after(normal) == [False] * 4


def _label_screen(rows, masks, inks, size=(300, 640)):
    frame = np.full((*size, 4), 70, np.uint8)
    for rect, mask, ink in zip(rows, masks, inks, strict=True):
        frame[rect.y : rect.bottom, rect.x : rect.right, :3][mask] = ink
    return frame


def _label_masks(rows, seed):
    rng = np.random.default_rng(seed)
    return [
        (rng.random((-(-r.h // 3), -(-r.w // 3))) < 0.25).repeat(3, 0).repeat(3, 1)[: r.h, : r.w]
        for r in rows
    ]


def _dim(frame, k):
    out = frame.copy()
    out[:, :, :3] = (out[:, :, :3] * k).astype(np.uint8)
    return out


def test_screen_dimming_in_two_steps_with_a_scan_between_keeps_translations(db):
    """Vết B 25/12, hộp 'Deck Reset': màn tối hai nấc cách nhau 0,25 s (0,745 rồi 0,265), lần quét
    đầy đủ ở nấc đầu đọc lại mọi vùng. Mốc so phải đo lại bằng nét mới, không bỏ trống, để nấc hai
    vẫn được tính là màn tối đi (SAVE từng bị ẩn rồi hiện lại)."""
    from dichtat.core.models import TranslationContext

    origin = Rect(1000, 500, 640, 300)
    rows = [Rect(20, 10 + 50 * i, 200, 18) for i in range(4)]
    masks = _label_masks(rows, 5)
    names = ["SAVE", "Card List", "Main Deck", "Extra Deck"]
    ocr = FakeOcr(list(zip(names, rows, strict=True)))
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = highlighted = _label_screen(rows, masks, [250, 200, 200, 200])
    segs = pipe.scan(highlighted, origin).segments
    assert len(segs) == 4 and pipe.translate(segs, TranslationContext())
    normal = _label_screen(rows, masks, [125, 200, 200, 200])  # 'SAVE' hết sáng: ~0,3 lúc rõ nhất
    pipe.quick_check(normal, origin)
    ocr.frame = first = _dim(normal, 0.7)
    pipe.scan(first, origin)
    second = _dim(normal, 0.22)
    pipe.quick_check(second, origin)
    regions = [pipe.tracker.get(s.region_id) for s in segs]
    assert all(r is not None and r.translated_text for r in regions)
    assert [r.faded for r in regions] == [False] * 4


def test_dialog_closing_clears_the_dim_even_when_its_own_text_vanishes(db):
    """Vết B 25/12: lúc hộp thoại đóng, chữ của chính hộp vừa biến mất vẫn còn trong tracker nên
    chỉ 18/31 vùng cùng sáng lại; hệ số tối của hai nút xám (rõ lại chỉ 0,4 lần lúc rõ nhất) sót
    lại, nhân dồn ở lần mở hộp sau thành 0,04 và bị ẩn ('Related Cards', 'Generate')."""
    from dichtat.core.models import TranslationContext

    origin = Rect(1000, 500, 640, 300)
    rows = [Rect(20, 10 + 50 * i, 200, 18) for i in range(4)]
    masks = _label_masks(rows, 9)
    names = ["Related Cards", "Generate", "Main Deck", "Extra Deck"]
    box = [Rect(330, 10 + 50 * i, 220, 18) for i in range(5)]
    box_masks = _label_masks(box, 11)
    box_names = ["Deck Reset", "Reset this deck?", "All cards return", "OK", "Cancel"]
    ocr = FakeOcr(list(zip(names, rows, strict=True)))
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = highlighted = _label_screen(rows, masks, [250, 250, 200, 200])
    segs = pipe.scan(highlighted, origin).segments
    assert len(segs) == 4 and pipe.translate(segs, TranslationContext())
    normal = _label_screen(rows, masks, [145, 145, 200, 200])  # hai nút xám: ~0,42 lúc rõ nhất
    pipe.quick_check(normal, origin)

    def dialog():
        frame = _dim(normal, 0.2)
        frame[:, 320:, :3] = 70
        for rect, mask in zip(box, box_masks, strict=True):
            frame[rect.y : rect.bottom, rect.x : rect.right, :3][mask] = 230
        return frame

    def faded():
        regions = [pipe.tracker.get(s.region_id) for s in segs]
        assert all(r is not None and r.translated_text for r in regions)
        return [r.faded for r in regions]

    opened = dialog()
    pipe.quick_check(opened, origin)
    assert faded() == [False] * 4
    ocr.lines = list(zip(names + box_names, rows + box, strict=True))
    ocr.frame = opened
    pipe.scan(opened, origin)  # chữ của hộp thành vùng mới
    assert len(pipe.tracker.regions()) == 9
    pipe.quick_check(opened, origin)
    ocr.lines = list(zip(names, rows, strict=True))
    pipe.quick_check(normal, origin)  # hộp đóng
    assert faded() == [False] * 4
    pipe.quick_check(normal, origin)
    pipe.quick_check(dialog(), origin)  # mở lại
    assert faded() == [False] * 4


def test_faint_line_under_panel_is_not_grouped_with_panel_text(db):
    frame = text_frame(1)
    ocr = FakeOcr([("Watch a replay", RECT)])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = frame
    rid = pipe.scan(frame, ORIGIN).segments[0].region_id
    ocr.frame = again = frame.copy()
    pipe.scan(again, ORIGIN)
    # Bảng trong mờ phủ lên; trên bảng có dòng chữ sáng ngay dưới dòng cũ.
    panel = _under_panel(frame)
    stats = Rect(RECT.x, RECT.bottom + 4, RECT.w, RECT.h)
    rng = np.random.default_rng(9)
    strokes = rng.integers(0, 2, size=(stats.h, stats.w)) == 1
    patch = panel[stats.y : stats.bottom, stats.x : stats.right, :3]
    patch[strokes] = 255
    ocr.lines = [("Watch a replay", RECT), ("ATK 2500 DEF 2100", stats)]
    ocr.frame = panel
    res = pipe.scan(panel, ORIGIN)
    old = pipe.tracker.get(rid)
    assert old is not None and old.faded and old.source_text == "Watch a replay"
    assert [s.text for s in res.segments] == ["ATK 2500 DEF 2100"]
