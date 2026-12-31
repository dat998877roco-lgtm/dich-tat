import numpy as np

from dichtat.core.models import Rect, TranslationContext
from dichtat.core.pipeline import ScreenPipeline, _room_beside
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
    # Chữ mới đọc lần đầu được đọc lại đúng một lần (chữ đọc giữa lúc chuyển màn hay sai)
    assert res.segments == [] and ocr.calls == calls + 1
    third = frame.copy()
    ocr.frame = third
    res = pipe.scan(third, ORIGIN)
    assert res.segments == [] and ocr.calls == calls + 1  # sau đó ảnh không đổi: không OCR


def test_changed_dialogue_gets_new_version_and_old_result_dropped(db):
    rect = Rect(20, 120, 200, 20)
    pipe, ocr, _ = make(db, [("Line one", rect)])
    f1 = paint(blank(), rect, 200)
    ocr.frame = f1
    seg_old = pipe.scan(f1, ORIGIN).segments

    ocr.lines = [("Line two", rect)]
    f2 = paint(blank(), rect, 90)
    ocr.frame = f2
    # Chữ chỉ khác chút ít: lần quét này chưa tính là đổi (có thể là OCR đọc lệch vì nền động),
    # lần quét sau đọc lại dù ảnh không đổi, thấy đúng chữ đó thì mới nhận.
    assert pipe.scan(f2, ORIGIN).segments == []
    ocr.frame = f3 = f2.copy()
    seg_new = pipe.scan(f3, ORIGIN).segments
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
    assert pipe.scan(f2, ORIGIN).segments == []  # chờ xác nhận ở lần quét sau
    ocr.frame = f3 = f2.copy()
    res = pipe.scan(f3, ORIGIN)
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


def test_ocr_miss_on_unchanged_pixels_keeps_region_and_quick_check_removes_gone(db):
    rect = Rect(20, 40, 200, 24)
    pipe, ocr, _ = make(db, [("Gold Pass", rect)])
    f1 = paint(blank(), rect, 200)
    ocr.frame = f1
    rid = pipe.scan(f1, ORIGIN).segments[0].region_id
    # Ô khác thay đổi (hạt sáng) làm quét lại cả vùng, OCR lần này sót chữ, ảnh chỗ chữ y nguyên
    ocr.lines = []
    f2 = f1.copy()
    f2[150:190, 250:300, :3] = 255
    ocr.frame = f2
    res = pipe.scan(f2, ORIGIN)
    assert res.removed == () and pipe.tracker.get(rid) is not None
    # Kiểm tra nhanh (không OCR): chỗ chữ đã đổi hẳn -> xoá ngay
    f3 = blank()
    assert pipe.quick_check(f3, ORIGIN) == [rid]
    assert pipe.tracker.get(rid) is None


def _story_page(height=2400, width=320, seed=3):
    """Trang truyện: dòng chữ cao 16, cách 30; mỗi dòng nét riêng (ngẫu nhiên)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    page = np.full((height, width), 240, dtype=np.uint8)
    lines = []
    for i, y in enumerate(range(10, height - 20, 30)):
        length = int(rng.integers(120, 280)) // 4 * 4
        ink = rng.integers(0, 2, size=(16, length // 4)).repeat(4, axis=1).astype(np.uint8)
        page[y : y + 16, 20 : 20 + length] = 240 - ink * 200
        lines.append((f"Story line {i}.", Rect(20, y, length, 16)))
    return page, lines


def _story_view(page, lines, top, h=200):
    import numpy as np

    v = page[top : top + h]
    frame = np.ascontiguousarray(np.dstack([v, v, v, np.full_like(v, 255)]))
    visible = [(text, r.offset(0, -top)) for text, r in lines if r.y >= top and r.bottom <= top + h]
    return frame, visible


def test_scroll_moves_translations_with_text_and_reads_only_new_strip(db):
    page, lines = _story_page()
    f1, vis1 = _story_view(page, lines, 300)
    ocr = FakeOcr(vis1)
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db), follow_scroll=True)
    ocr.frame = f1
    first = pipe.scan(f1, ORIGIN)
    pipe.translate(first.segments, TranslationContext())
    ocr.frame = f1b = f1.copy()
    pipe.scan(f1b, ORIGIN)  # chữ mới đọc lại một lần
    before = {r.source_text: (r.region_id, r.rect) for r in pipe.tracker.regions()}
    assert len(before) == len(vis1)

    # Cuộn xuống 60 px: chữ chạy lên 60 px
    f2, vis2 = _story_view(page, lines, 360)
    ocr.lines, ocr.frame = vis2, f2
    removed = pipe.quick_check(f2, ORIGIN)
    after = {r.source_text: (r.region_id, r.rect) for r in pipe.tracker.regions()}
    kept = [t for t, _ in vis2 if t in before]
    assert kept and set(pipe.last_moved) == {before[t][0] for t in kept}
    for t in kept:  # cùng vùng, cùng bản dịch, khung dời lên đúng 60 px
        rid, rect = after[t]
        assert rid == before[t][0] and rect == before[t][1].offset(0, -60)
        assert pipe.tracker.get(rid).translated_text == f"[vi] {t}"
    # Dòng đã cuộn ra khỏi khung bị xoá ngay, không nằm lại
    assert all(before[t][0] in removed for t in before if t not in dict(vis2))

    # Lần quét đầy đủ sau đó chỉ đọc dải mới lộ ra ở mép dưới
    calls = ocr.calls
    res = pipe.scan(f2, ORIGIN)
    new = [t for t, _ in vis2 if t not in before]
    assert sorted(pipe.tracker.get(s.region_id).source_text for s in res.segments) == sorted(new)
    assert all(a.y >= 200 - 60 - 40 - 8 for a in res.scanned)  # chỉ dải dưới (cộng phần nới)
    assert ocr.calls - calls <= 2


def test_scroll_follow_off_for_games_by_default(db):
    page, lines = _story_page()
    f1, vis1 = _story_view(page, lines, 300)
    ocr = FakeOcr(vis1)
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    ocr.frame = f1
    pipe.scan(f1, ORIGIN)
    f2, vis2 = _story_view(page, lines, 360)
    ocr.lines, ocr.frame = vis2, f2
    pipe.quick_check(f2, ORIGIN)
    assert pipe.last_moved == []


def test_scroll_rechecks_text_that_cannot_follow_instead_of_leaving_it(db):
    """Laptop 24/12: một đoạn văn không dời theo được lúc cuộn nằm lại 9 giây: chỗ đó trông
    "không đổi" so với khung đã dời theo trang nên không bao giờ được đọc lại. Giờ vùng nào không
    dời theo được (kể cả chưa có ảnh mẫu để so) thì lần quét sau OCR lại đúng chỗ đó."""
    page, lines = _story_page()
    f1, vis1 = _story_view(page, lines, 300)
    ocr = FakeOcr(vis1)
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db), follow_scroll=True)
    ocr.frame = f1
    pipe.scan(f1, ORIGIN)
    ocr.frame = f1b = f1.copy()
    pipe.scan(f1b, ORIGIN)
    before = {r.source_text: r.region_id for r in pipe.tracker.regions()}
    stuck_text, stuck_rect = vis1[2]
    pipe._sigs.pop(before[stuck_text])  # không khớp được khi cuộn

    f2, vis2 = _story_view(page, lines, 360)
    ocr.lines, ocr.frame = vis2, f2
    pipe.quick_check(f2, ORIGIN)
    assert pipe.last_moved and before[stuck_text] not in pipe.last_moved
    res = pipe.scan(f2, ORIGIN)
    assert any(a.intersection(stuck_rect) is not None for a in res.scanned)  # đọc lại chỗ cũ
    region = pipe.tracker.get(before[stuck_text])
    # chỗ cũ giờ là dòng khác: vùng cũ không còn giữ chữ cũ ở đó
    assert region is None or region.source_text != stuck_text or region.rect != stuck_rect


def _distinct_texts(n, seed=7):
    import numpy as np

    rng = np.random.default_rng(seed)
    letters = list("abcdefghijklmnopqrstuvwxyz")
    return ["".join(rng.choice(letters, 12)).capitalize() + "." for _ in range(n)]


def test_scroll_drops_text_that_did_not_follow_even_if_thumbnail_looks_same(db, monkeypatch):
    """Laptop 24/12: đoạn văn không dời theo được lúc cuộn, lần quét sau OCR chỗ đó không thấy
    chữ của nó, nhưng ảnh thu nhỏ của đoạn văn nào cũng na ná nhau nên vẫn bị coi là "còn đó",
    rồi bản dịch được vẽ đè lên trang đã cuộn đi 7 giây. Giờ vùng không dời theo được mà OCR
    không thấy lại thì bỏ, không hỏi ảnh thu nhỏ."""
    from dichtat.core.tracker import Presence

    page, lines = _story_page()
    texts = _distinct_texts(len(lines))
    lines = [(texts[i], r) for i, (_, r) in enumerate(lines)]
    f1, vis1 = _story_view(page, lines, 300)
    ocr = FakeOcr(vis1)
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db), follow_scroll=True)
    ocr.frame = f1
    pipe.scan(f1, ORIGIN)
    ocr.frame = f1b = f1.copy()
    pipe.scan(f1b, ORIGIN)
    before = {r.source_text: r for r in pipe.tracker.regions()}
    stuck_text = vis1[2][0]
    stuck = before[stuck_text]
    pipe._sigs.pop(stuck.region_id)  # không khớp được khi cuộn
    stuck.rect = stuck.rect.offset(0, 10)  # lệch nửa dòng: chỗ đó không khớp dòng nào
    monkeypatch.setattr(pipe, "_presence", lambda frame, origin, confirm=1: lambda r: Presence.SAME)

    f2, vis2 = _story_view(page, lines, 360)
    ocr.lines, ocr.frame = vis2, f2
    pipe.quick_check(f2, ORIGIN)
    assert pipe.last_moved and stuck.region_id not in pipe.last_moved
    pipe.scan(f2, ORIGIN)
    assert pipe.tracker.get(stuck.region_id) is None
    # Các vùng dời theo được vẫn giữ nguyên
    moved = [before[t].region_id for t, _ in vis1[3:]]
    assert all(pipe.tracker.get(rid) is not None for rid in moved)


def test_scroll_drops_regions_cut_by_the_frame_edge_and_rereads_the_rest(db):
    """Đoạn vắt qua mép khung sau khi cuộn: bỏ luôn (bản dịch cả đoạn không khớp phần còn lại),
    phần còn thấy được đọc lại."""
    page, lines = _story_page()
    texts = _distinct_texts(len(lines))
    lines = [(texts[i], r) for i, (_, r) in enumerate(lines)]
    f1, vis1 = _story_view(page, lines, 300)
    ocr = FakeOcr(vis1)
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db), follow_scroll=True)
    ocr.frame = f1
    pipe.scan(f1, ORIGIN)
    ocr.frame = f1b = f1.copy()
    pipe.scan(f1b, ORIGIN)
    first = min(pipe.tracker.regions(), key=lambda r: r.rect.y)
    # Kéo dài vùng đầu xuống dưới để sau khi cuộn 60 px nó vắt qua mép trên
    first.rect = Rect(first.rect.x, first.rect.y, first.rect.w, 90)
    f2, vis2 = _story_view(page, lines, 360)
    ocr.lines, ocr.frame = vis2, f2
    removed = pipe.quick_check(f2, ORIGIN)
    assert first.region_id in removed and pipe.last_dy == -60
    res = pipe.scan(f2, ORIGIN)
    assert any(a.y == 0 for a in res.scanned)  # phần còn lại ở mép trên được đọc lại


def test_scroll_is_reported_even_when_no_region_exists_yet(db):
    page, lines = _story_page()
    f1, _ = _story_view(page, lines, 300)
    ocr = FakeOcr([])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db), follow_scroll=True)
    ocr.frame = f1
    pipe.scan(f1, ORIGIN)
    f2, _ = _story_view(page, lines, 360)
    ocr.frame = f2
    pipe.quick_check(f2, ORIGIN)
    assert pipe.last_dy == -60 and pipe.last_moved == []


def _bars(frame, rect, vertical):
    """Chữ giả: sọc 2 điểm ảnh sáng, 2 tối. Sọc dọc và sọc ngang có cùng độ sáng trung bình mọi ô
    (như 'START' và 'BACK' cùng cỡ cùng màu) nhưng nét khác hẳn."""
    ys, xs = np.mgrid[rect.y : rect.bottom, rect.x : rect.right]
    on = ((xs if vertical else ys) % 4) < 2
    frame[rect.y : rect.bottom, rect.x : rect.right, :3] = np.where(on, 230, 20)[..., None]
    return frame


def test_text_swapped_for_text_of_same_brightness_is_reread(db):
    rect = Rect(32, 64, 96, 32)  # trọn các ô 32 px của bộ so khung
    pipe, ocr, _ = make(db, [("START", rect)])
    f1 = _bars(blank(), rect, vertical=True)
    ocr.frame = f1
    rid = pipe.scan(f1, ORIGIN).segments[0].region_id
    ocr.frame = f1b = f1.copy()
    pipe.scan(f1b, ORIGIN)  # chữ mới đọc lại một lần
    # Hoà cảnh: nút giữ chỗ, chữ thành chữ khác cùng độ sáng: vùng thay đổi không thấy gì.
    ocr.lines = [("BACK", rect)]
    f2 = _bars(blank(), rect, vertical=False)
    ocr.frame = f2
    res = pipe.scan(f2, ORIGIN)
    assert [s.text for s in res.segments] == ["BACK"]
    assert pipe.tracker.get(rid).source_text == "BACK"


def test_spot_removed_by_quick_check_is_reread_by_next_scan(db):
    rect = Rect(32, 64, 96, 32)
    pipe, ocr, _ = make(db, [("START", rect)])
    f1 = _bars(blank(), rect, vertical=True)
    ocr.frame = f1
    rid = pipe.scan(f1, ORIGIN).segments[0].region_id
    ocr.frame = f1b = f1.copy()
    pipe.scan(f1b, ORIGIN)
    f2 = _bars(blank(), rect, vertical=False)
    assert pipe.quick_check(f2, ORIGIN) == [rid]  # nét khác hẳn: xoá bản dịch cũ ngay
    # Lần quét đầy đủ sau đọc lại đúng chỗ đó dù độ sáng các ô không đổi.
    ocr.lines = [("BACK", rect)]
    ocr.frame = f2b = f2.copy()
    res = pipe.scan(f2b, ORIGIN)
    assert [s.text for s in res.segments] == ["BACK"]


def test_unchanged_text_outside_changed_cells_is_not_reread(db):
    rect = Rect(32, 64, 96, 32)
    pipe, ocr, _ = make(db, [("START", rect)])
    f1 = _bars(blank(), rect, vertical=True)
    ocr.frame = f1
    pipe.scan(f1, ORIGIN)
    ocr.frame = f1b = f1.copy()
    pipe.scan(f1b, ORIGIN)
    calls = ocr.calls
    # Hạt sáng ở chỗ khác: chỉ OCR chỗ đó; chữ nét y cũ thì không đọc lại.
    f2 = f1.copy()
    f2[150:190, 250:300, :3] = 255
    ocr.frame = f2
    assert pipe.scan(f2, ORIGIN).segments == []
    assert ocr.calls == calls + 1


def test_text_covered_only_between_two_scans_is_read_again(db):
    """Cửa sổ khác che hộp thoại rồi biến mất trước lần quét đầy đủ kế tiếp: khung hình y như lần
    quét trước nên không có vùng thay đổi, nhưng bản dịch đã bị xoá thì phải đọc lại."""
    rect = Rect(32, 64, 96, 32)
    pipe, ocr, _ = make(db, [("START", rect)])
    frame = _bars(blank(), rect, vertical=True)
    ocr.frame = frame
    rid = pipe.scan(frame, ORIGIN).segments[0].region_id
    ocr.frame = second = frame.copy()
    pipe.scan(second, ORIGIN)
    cover = Rect(ORIGIN.x, ORIGIN.y + 60, 320, 60)
    masked = frame.copy()
    masked[60:120, :, :3] = 0
    assert pipe.quick_check(masked, ORIGIN, hidden=[cover]) == [rid]
    ocr.frame = third = frame.copy()
    res = pipe.scan(third, ORIGIN)
    assert [s.text for s in res.segments] == ["START"]
    calls = ocr.calls
    ocr.frame = fourth = frame.copy()
    pipe.scan(fourth, ORIGIN)
    pipe.scan(fourth, ORIGIN)
    assert ocr.calls - calls <= 1  # đọc lại xong là thôi


def test_half_covered_line_is_read_whole_after_the_cover_leaves(db):
    """Che mất nửa phải của dòng: lúc hết che, ảnh chỉ đổi ở nửa đó nhưng phải đọc cả dòng."""
    rect = Rect(16, 64, 280, 32)
    pipe, ocr, _ = make(db, [("The whole line", rect)])
    frame = _bars(blank(), rect, vertical=True)
    ocr.frame = frame
    rid = pipe.scan(frame, ORIGIN).segments[0].region_id
    cover = Rect(ORIGIN.x + 200, ORIGIN.y + 50, 120, 80)
    masked = frame.copy()
    masked[50:130, 200:, :3] = 0
    ocr.frame, ocr.lines = masked, [("The who", Rect(16, 64, 180, 32))]
    res = pipe.scan(masked, ORIGIN, hidden=[cover])
    assert res.segments == [] and rid in res.removed
    again = frame.copy()
    ocr.frame, ocr.lines = again, [("The whole line", rect)]
    res = pipe.scan(again, ORIGIN)
    assert [s.text for s in res.segments] == ["The whole line"]


def test_scan_area_leaves_room_beside_text_it_would_cut_against():
    """Laptop 31/12: ảnh cắt sát mép chữ thì Windows OCR mất chữ đầu ("Main Deck" -> "ain Deck")."""
    label = Rect(605, 258, 104, 19)
    assert _room_beside(Rect(605, 256, 107, 144), [label]) == Rect(597, 256, 115, 144)
    # Mép đã xa chữ thì để nguyên; không nới lên xuống.
    assert _room_beside(Rect(560, 258, 200, 19), [label]) == Rect(560, 258, 200, 19)
    # Không lấn sang chữ của vùng bên cạnh cùng hàng, hàng khác thì không cản.
    left = Rect(500, 258, 101, 19)
    below = Rect(500, 300, 104, 19)
    assert _room_beside(label, [label, left, below]) == Rect(601, 258, 116, 19)
    assert _room_beside(Rect(10, 10, 50, 20), []) == Rect(10, 10, 50, 20)
