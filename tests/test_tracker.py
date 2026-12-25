import pytest

from dichtat.core.models import Rect, TextBlock, Translation
from dichtat.core.tracker import RegionTracker


def block(text, rect):
    return TextBlock(lines=(), rect=rect, text=text)


def test_new_changed_unchanged_regions():
    t = RegionTracker()
    r = Rect(0, 0, 100, 20)
    first = t.update([block("Hello", r)])
    assert len(first.changed) == 1
    rid = first.changed[0].region_id

    same = t.update([block("Hello ", r)])  # khác khoảng trắng: coi như không đổi
    assert same.changed == ()

    changed = t.update([block("Goodbye", Rect(2, 1, 100, 20))])
    assert [c.region_id for c in changed.changed] == [rid]
    assert t.get(rid).version == 2


def test_stale_translation_is_rejected():
    t = RegionTracker()
    r = Rect(0, 0, 100, 20)
    rid = t.update([block("Line 1", r)]).changed[0].region_id
    t.update([block("Line 2", r)])  # đổi chút ít: chờ thấy lại
    t.update([block("Line 2", r)])  # version 2
    assert t.accept(Translation(rid, 1, "Dòng 1")) is False
    assert t.get(rid).translated_text is None
    assert t.accept(Translation(rid, 2, "Dòng 2")) is True
    assert t.get(rid).translated_text == "Dòng 2"
    assert t.get(rid).needs_translation is False


def test_region_removed_after_missing_frames():
    t = RegionTracker(max_missed_frames=1)
    rid = t.update([block("Toast", Rect(0, 0, 50, 10))]).changed[0].region_id
    assert t.update([]).removed == ()
    assert t.update([]).removed == (rid,)
    assert t.accept(Translation(rid, 1, "x")) is False


def test_regions_outside_scanned_area_are_kept():
    t = RegionTracker(max_missed_frames=0)
    rid = t.update([block("HUD", Rect(0, 0, 50, 10))]).changed[0].region_id
    res = t.update([], scanned_areas=[Rect(500, 500, 50, 50)])
    assert res.removed == ()
    assert t.get(rid) is not None


def test_invalid_args():
    with pytest.raises(ValueError):
        RegionTracker(iou_threshold=0)
    with pytest.raises(ValueError):
        RegionTracker(max_missed_frames=-1)


def test_ocr_noise_does_not_change_text_or_move_box():
    """Nền động làm OCR đọc lệch dấu, ký tự và khung lệch vài px: chữ dịch phải đứng yên."""
    t = RegionTracker()
    r = Rect(100, 100, 300, 30)
    rid = t.update([block("Learn the story of each archetype", r)]).changed[0].region_id
    assert t.accept(Translation(rid, 1, "Tìm hiểu cốt truyện"))
    noisy = [
        "Learn the story of each archetype.",  # chỉ khác dấu câu
        "Lęarn the story of each archetype",  # dấu lạ
        "Learn the story of each archėty'pe",
        "Learn the story of each archetvpe",  # đọc sai một ký tự, mỗi lần một kiểu
        "Learn the stoiy of each archetype",
    ]
    for i, text in enumerate(noisy):
        res = t.update([block(text, Rect(100 + i % 3, 99 + i % 2, 296 + i, 31))])
        assert res.changed == ()
    region = t.get(rid)
    assert region.version == 1 and region.rect == r
    assert region.display_text == "Tìm hiểu cốt truyện"


def test_box_moves_only_when_text_really_shifts():
    t = RegionTracker()
    rid = t.update([block("Rewards", Rect(200, 470, 136, 33))]).changed[0].region_id
    t.update([block("Rewards", Rect(200, 456, 136, 59))])  # OCR ôm thêm vệt sáng: giữ khung
    assert t.get(rid).rect == Rect(200, 470, 136, 33)
    t.update([block("Rewards", Rect(200, 485, 136, 33))])  # danh sách cuộn: dời theo
    assert t.get(rid).rect == Rect(200, 485, 136, 33)


def test_paragraph_cut_by_frame_edge_grows_when_rest_is_read():
    """Mô phỏng đọc web 24/12: đoạn văn dài lộ ra ở mép dưới chỉ được đọc mấy dòng đầu. Lần sau
    OCR đọc cả đoạn (đổi chút ít: chữ cũ nằm trong chữ mới) thì lần xác nhận phải đọc cả khung
    mới; trước đây chỉ đọc khung cũ, thấy lại đúng mấy dòng đầu nên phần sau không bao giờ dịch."""
    t = RegionTracker()
    head = "It was a bright cold day in April, and the clocks were striking"
    full = head + " thirteen. Winston Smith slipped quickly through the glass doors."
    cut, whole = Rect(20, 700, 760, 50), Rect(20, 700, 760, 100)
    rid = t.update([block(head, cut)]).changed[0].region_id
    t.accept(Translation(rid, 1, "Một ngày tháng Tư"))
    assert t.update([block(full, whole)]).changed == ()  # chờ xác nhận
    assert t.pending_rects() == [whole]  # đọc lại cả phần mới lộ ra, không chỉ khung cũ
    changed = t.update([block(full, whole)]).changed
    assert [c.region_id for c in changed] == [rid]
    assert t.get(rid).source_text == full and t.get(rid).rect == whole


def test_small_real_change_keeps_old_translation_until_new_one():
    t = RegionTracker()
    r = Rect(0, 0, 200, 20)
    rid = t.update([block("Cleared 3/10 gates", r)]).changed[0].region_id
    t.accept(Translation(rid, 1, "Đã qua 3/10 cổng"))
    assert t.update([block("Cleared 4/10 gates", r)]).changed == ()
    assert t.pending_rects() == [r]  # lần quét sau phải đọc lại chỗ này
    changed = t.update([block("Cleared 4/10 gates", r)]).changed
    assert [c.region_id for c in changed] == [rid]
    region = t.get(rid)
    assert region.needs_translation and region.display_text == "Đã qua 3/10 cổng"
    t.accept(Translation(rid, 2, "Đã qua 4/10 cổng"))
    assert t.get(rid).display_text == "Đã qua 4/10 cổng" and t.pending_rects() == []


def test_big_change_hides_old_translation_at_once():
    t = RegionTracker()
    r = Rect(0, 0, 200, 20)
    rid = t.update([block("Normal Pass", r)]).changed[0].region_id
    t.accept(Translation(rid, 1, "Vé thường"))
    assert [c.region_id for c in t.update([block("Gate Duel", r)]).changed] == [rid]
    assert t.get(rid).display_text is None  # chuyển cảnh: không để bản dịch cũ nằm lại


def test_merged_or_split_ocr_blocks_keep_existing_regions():
    t = RegionTracker()
    a = t.update([block("Normal Pass", Rect(100, 100, 190, 36))]).changed[0].region_id
    b = (
        t.update(
            [
                block("Normal Pass", Rect(100, 100, 190, 36)),
                block("Gold Pass", Rect(110, 180, 160, 36)),
            ]
        )
        .changed[0]
        .region_id
    )
    # OCR lần này gộp hai nút thành một khối: không tạo vùng mới đè lên hai vùng cũ
    res = t.update([block("Normal Pass Gold Pass", Rect(100, 100, 190, 116))])
    assert res.changed == () and res.removed == ()
    assert {r.region_id for r in t.regions()} == {a, b}
    # Một mảnh của vùng đã có: cũng không tạo vùng mới
    t2 = RegionTracker()
    p = t2.update([block("Complete missions to earn rewards", Rect(0, 0, 400, 60))])
    pid = p.changed[0].region_id
    res = t2.update([block("missions to earn", Rect(100, 0, 150, 28))])
    assert res.changed == () and [r.region_id for r in t2.regions()] == [pid]


def test_merged_region_dropped_when_one_of_its_lines_changes():
    t = RegionTracker()
    whole = "SOLO MODE Learn the story of each archetype and earn rewards by clearing gates."
    rid = t.update([block(whole, Rect(120, 80, 440, 130))]).changed[0].region_id
    # Một dòng đổi: OCR đọc tiêu đề riêng (mảnh của vùng cũ) và hai dòng dưới (chữ khác hẳn).
    res = t.update(
        [
            block("SOLO MODE", Rect(120, 80, 260, 40)),
            block(
                "Clear gates to earn more rewards and earn rewards by clearing gates.",
                Rect(120, 146, 430, 64),
            ),
        ]
    )
    assert rid in res.removed and t.get(rid) is None
    assert sorted(r.source_text for r in res.changed) == [
        "Clear gates to earn more rewards and earn rewards by clearing gates.",
        "SOLO MODE",
    ]
    assert len(t.regions()) == 2
    # Dòng đổi đọc riêng một mình (khối nhỏ hơn nửa vùng) cũng vậy.
    t2 = RegionTracker()
    rid2 = t2.update([block(whole, Rect(120, 80, 440, 130))]).changed[0].region_id
    res = t2.update(
        [
            block("SOLO MODE", Rect(120, 80, 260, 40)),
            block("Clear gates to earn more rewards", Rect(120, 146, 400, 28)),
            block("and earn rewards by clearing gates.", Rect(120, 180, 430, 28)),
        ]
    )
    assert rid2 in res.removed
    assert sorted(r.source_text for r in t2.regions()) == [
        "Clear gates to earn more rewards",
        "SOLO MODE",
        "and earn rewards by clearing gates.",
    ]


def test_merged_region_kept_when_lines_are_only_read_apart():
    t = RegionTracker()
    whole = "Complete missions to earn Duel Pass points and rewards."
    rid = t.update([block(whole, Rect(120, 150, 400, 60))]).changed[0].region_id
    # Cùng chữ, OCR tách hai dòng, dòng dưới đọc lệch vài ký tự; mẩu vụn 2 chữ cái: giữ vùng.
    res = t.update(
        [
            block("Complete missions to earn", Rect(120, 150, 300, 28)),
            block("Duel Pass p0ints and rewards", Rect(120, 184, 390, 28)),
            block("ee", Rect(300, 160, 20, 12)),
        ]
    )
    assert res.removed == () and res.changed == ()
    assert [r.region_id for r in t.regions()] == [rid]


def test_new_text_over_old_region_replaces_it_immediately():
    t = RegionTracker(max_missed_frames=5)
    old = t.update([block("Mission List", Rect(100, 300, 200, 40))]).changed[0].region_id
    res = t.update([block("Choose a deck to duel with", Rect(90, 290, 500, 120))])
    assert old in res.removed and len(res.changed) == 1


def test_presence_decides_missing_regions():
    from dichtat.core.tracker import Presence

    t = RegionTracker(max_missed_frames=2)
    a = t.update([block("Title", Rect(0, 0, 100, 30))]).changed[0].region_id
    b = t.update([block("Title", Rect(0, 0, 100, 30)), block("Body", Rect(0, 50, 100, 30))])
    b = b.changed[0].region_id
    verdict = {a: Presence.SAME, b: Presence.GONE}
    res = t.update([], presence=lambda r: verdict[r.region_id])
    assert res.removed == (b,) and t.get(a) is not None and t.get(a).missed_frames == 0
    assert set(res.seen) == {a}


def test_ocr_specks_over_text_do_not_remove_it():
    t = RegionTracker()
    rid = t.update([block("Complete missions to earn", Rect(0, 0, 300, 30))]).changed[0].region_id
    res = t.update(
        [block("Complete missions to earn", Rect(0, 0, 300, 30)), block("●", Rect(40, 10, 8, 8))]
    )
    assert res.changed == () and res.removed == () and [r.region_id for r in t.regions()] == [rid]


def test_text_read_mid_transition_does_not_linger():
    """Chữ đọc nhầm lúc màn hình đang chuyển ('JOY ous', 'sparw\\e' trong Master Duel 24/12):
    màn hình đứng yên ngay sau đó vẫn phải đọc lại một lần và bỏ chữ không còn."""
    from dichtat.core.tracker import Presence

    t = RegionTracker()
    junk = Rect(755, 293, 72, 31)
    rid = t.update([block("JOY ous", junk)]).changed[0].region_id
    assert t.pending_rects() == [junk]  # màn hình đứng yên cũng đọc lại chỗ này
    gone = lambda r: Presence.CHANGED  # noqa: E731
    assert t.update([], scanned_areas=[junk], presence=gone).removed == ()
    assert t.pending_rects() == [junk]  # vẫn đọc lại tới khi rõ
    assert t.update([], scanned_areas=[junk], presence=gone).removed == (rid,)


def test_missed_text_rechecked_until_resolved_even_on_still_screen():
    from dichtat.core.tracker import Presence

    t = RegionTracker()
    r = Rect(160, 365, 120, 30)
    rid = t.update([block("DECK", r)]).changed[0].region_id
    t.update([block("DECK", r)])  # đã đọc lại, chữ thật
    assert t.pending_rects() == []
    up = t.update([], scanned_areas=[r], presence=lambda reg: Presence.CHANGED)
    assert up.removed == () and t.pending_rects() == [r]  # sót một lần: chờ đọc lại
    up = t.update([], scanned_areas=[r], presence=lambda reg: Presence.CHANGED)
    assert up.removed == (rid,)
    # Nền động làm OCR sót một lần rồi thấy lại: giữ nguyên, không dịch lại
    rid2 = t.update([block("SOLO", r)]).changed[0].region_id
    t.update([block("SOLO", r)])
    t.update([], scanned_areas=[r], presence=lambda reg: Presence.CHANGED)
    assert t.update([block("SOLO", r)]).changed == () and t.get(rid2) is not None


def test_sliding_text_moves_its_region_instead_of_duplicating():
    """Menu trượt vào: chữ đọc lúc đang trượt rồi đọc lại ở chỗ dừng là cùng một vùng (trước
    đây thành hai bản dịch lệch nhau, 'Duel Pass' trong Help)."""
    t = RegionTracker()
    mid = Rect(514, 411, 78, 14)
    rid = t.update([block("Duel Pass", mid)]).changed[0].region_id
    t.accept(Translation(rid, 1, "Vé đấu"))
    end = Rect(477, 396, 87, 15)
    up = t.update([block("Duel Pass", end)], scanned_areas=[mid.union(end)])
    assert up.changed == () and up.removed == ()
    assert [r.region_id for r in t.regions()] == [rid]
    assert t.get(rid).rect == end and t.get(rid).display_text == "Vé đấu"
    # Hai nút cùng chữ ở hai chỗ: vẫn là hai vùng
    other = Rect(100, 600, 87, 15)
    up = t.update([block("Duel Pass", end), block("Duel Pass", other)])
    assert len(t.regions()) == 2 and len(up.changed) == 1


def test_box_follows_partial_read_of_two_line_button():
    """Nút hai dòng 'Cannot / Dismantle' đọc lúc mới hiện được một dòng: khi đọc đủ thì lấy
    khung mới (trước đây bản dịch nằm lệch lên, chữ 'Dismantle' lộ ra 76 giây)."""
    t = RegionTracker()
    rid = t.update([block("Cannot Dismantle", Rect(104, 761, 89, 14))]).changed[0].region_id
    t.update([block("Cannot Dismantle", Rect(100, 761, 95, 30))])
    assert t.get(rid).rect == Rect(100, 761, 95, 30)


def test_slid_text_aligns_on_reread_then_stays_steady():
    t = RegionTracker()
    rid = t.update([block("Missions", Rect(700, 40, 200, 45))]).changed[0].region_id
    t.update([block("Missions", Rect(700, 40, 200, 45))])
    # Menu trượt: chữ sang chỗ mới (IoU 0), dời vùng; lần đọc lại khớp chỗ dừng lệch 9 px
    t.update([block("Missions", Rect(300, 40, 200, 45))], scanned_areas=[Rect(0, 0, 1600, 200)])
    t.update([block("Missions", Rect(309, 40, 200, 45))])
    assert t.get(rid).rect == Rect(309, 40, 200, 45)
    # Sau đó OCR lệch 9 px: sai số thường, giữ khung
    t.update([block("Missions", Rect(300, 40, 200, 45))])
    assert t.get(rid).rect == Rect(309, 40, 200, 45)


def test_partial_read_replaced_when_full_text_appears():
    """'Dismantle' đọc thiếu dòng trên rồi đọc đủ 'Cannot Dismantle': thay vùng thiếu bằng vùng
    đủ (trước đây bị coi là gộp vùng cũ, bản dịch thiếu nằm lại 5 phút, chữ 'Cannot' lộ ra)."""
    t = RegionTracker()
    old = t.update([block("Dismantle", Rect(264, 879, 89, 14))]).changed[0].region_id
    up = t.update([block("Cannot Dismantle", Rect(264, 882, 89, 37))])
    assert old in up.removed and [r.source_text for r in up.changed] == ["Cannot Dismantle"]
    # Gộp thật (hai nút đọc chung một khối) vẫn giữ vùng cũ
    t2 = RegionTracker()
    a = t2.update([block("Normal Pass", Rect(100, 100, 190, 36))]).changed[0].region_id
    b = t2.update([block("Gold Pass", Rect(100, 150, 190, 36))]).changed[0].region_id
    up = t2.update([block("Normal Pass Gold Pass", Rect(100, 100, 190, 86))])
    assert up.changed == () and {r.region_id for r in t2.regions()} >= {a, b}


def test_draft_translation_never_overwrites_real_one():
    """Bản nháp (bộ dịch nhanh) chỉ lấp chỗ trống; bản dịch thật luôn thay được bản nháp."""
    t = RegionTracker()
    upd = t.update([block("Hello there, traveler.", Rect(10, 10, 200, 20))])
    rid = next(iter(upd.changed)).region_id
    r = t.get(rid)
    assert r.needs_final and not r.draft
    assert t.accept(Translation(rid, r.version, "nháp"), draft=True)
    assert t.get(rid).draft and t.get(rid).needs_final and not t.get(rid).needs_translation
    assert not t.accept(Translation(rid, r.version, "nháp 2"), draft=True)
    assert t.accept(Translation(rid, r.version, "thật"))
    r = t.get(rid)
    assert (r.translated_text, r.draft, r.needs_final) == ("thật", False, False)
    assert not t.accept(Translation(rid, r.version, "nháp 3"), draft=True)


def test_ocr_confusions_do_not_change_text_or_blink():
    """Master Duel 24/12: OCR đọc lật "LP 8000"/"LP BOOO", "ZS • ARMED SAGE"/"ts • ARMED SAGE",
    "000ku@joker"/"ooohJ@joker"; mỗi lần lật bản dịch biến mất rồi hiện lại (56/69 lần chớp)."""
    from dichtat.core.tracker import ocr_key

    assert ocr_key("LP BOOO") == ocr_key("LP 8000")
    assert ocr_key("ts • ARMED SAGE") == ocr_key("ZS • ARMED SAGE")
    assert ocr_key("Turn 1") != ocr_key("Turn 2")

    t = RegionTracker(confirm_minor=1)
    rect = Rect(10, 10, 200, 20)
    rid = next(iter(t.update([block("ZS • ARMED SAGE", rect)]).changed)).region_id
    v = t.get(rid).version
    assert t.accept(Translation(rid, v, "ZS • HIỀN GIẢ VŨ TRANG"))
    upd = t.update([block("ts • ARMED SAGE", rect)])
    assert not upd.changed and t.get(rid).version == v  # cùng chữ: không đổi, không chớp
    assert t.get(rid).display_text == "ZS • HIỀN GIẢ VŨ TRANG"

    # Hai cách đọc khác hẳn nhau: lần đầu phải dịch, lần lật lại sau hiện ngay bản dịch cũ.
    rid2 = next(iter(t.update([block("Main Phase 1", Rect(10, 100, 200, 20))]).changed)).region_id
    assert t.accept(Translation(rid2, t.get(rid2).version, "Giai đoạn chính 1"))
    t.update([block("ZS • ARMED SAGE", rect), block("Mian Phose l", Rect(10, 100, 200, 20))])
    r2 = t.get(rid2)
    if r2.needs_translation:
        assert t.accept(Translation(rid2, r2.version, "Mian Phose l"))
    t.update([block("ZS • ARMED SAGE", rect), block("Main Phase 1", Rect(10, 100, 200, 20))])
    r2 = t.get(rid2)
    assert not r2.needs_translation and r2.display_text == "Giai đoạn chính 1"


def test_other_text_over_old_region_removes_it_even_if_image_looks_same():
    """Trang đã cuộn: chỗ vùng cũ giờ là hai đoạn khác (mỗi đoạn chỉ phủ một phần vùng cũ),
    ảnh thu nhỏ vẫn "như cũ". Chữ khác phủ quá nửa vùng thì vùng cũ đã đi."""
    from dichtat.core.tracker import Presence

    t = RegionTracker(max_missed_frames=5)
    old = t.update(
        [block("My father and Maria are to come to me in March", Rect(0, 283, 900, 240))]
    )
    oid = old.changed[0].region_id
    res = t.update(
        [
            block("Four weeks passed away, and Jane saw nothing of him.", Rect(0, 304, 900, 64)),
            block("My dearest Lizzy will, I am sure, be incapable", Rect(0, 440, 900, 200)),
        ],
        presence=lambda r: Presence.SAME,
    )
    # (mỗi khối chồng dưới 30% nên không khối nào được coi là chữ mới của chính vùng đó)
    assert oid in res.removed and t.get(oid) is None and len(res.changed) == 2


def test_long_paragraph_read_again_elsewhere_keeps_its_region_and_translation():
    """Đoạn văn dài vừa cuộn đi, OCR đọc lại ở chỗ mới lệch vài ký tự: vẫn là vùng cũ (giữ bản
    dịch), không tạo vùng mới trong khi vùng cũ nằm lại chỗ cũ."""
    text = "Four weeks passed away, and Jane saw nothing of him. She endeavoured to persuade"
    t = RegionTracker()
    rid = t.update([block(text, Rect(0, 679, 900, 64))]).changed[0].region_id
    t.accept(Translation(rid, 1, "Bốn tuần trôi qua"))
    noisy = text.replace("endeavoured", "endeavourcd").replace("weeks", "wecks")
    res = t.update([block(noisy, Rect(0, 304, 900, 64))], scanned_areas=[Rect(0, 280, 900, 100)])
    assert res.changed == () and [r.region_id for r in t.regions()] == [rid]
    r = t.get(rid)
    assert r.rect.y == 304 and r.display_text == "Bốn tuần trôi qua"
    # Đoạn khác hẳn thì không bị nhận nhầm
    other = "My dearest Lizzy will, I am sure, be incapable of triumphing in her better judgement"
    res = t.update([block(other, Rect(0, 600, 900, 64))], scanned_areas=[Rect(0, 590, 900, 80)])
    assert len(res.changed) == 1 and t.get(rid).rect.y == 304


def test_doubtful_region_is_not_kept_by_a_fragment_of_itself():
    """Trang vừa cuộn mà đoạn dài không dời theo được: phần còn thấy của chính đoạn đó (một mảnh
    chữ của nó) nằm trong khung cũ. Trước đây luật "mảnh của vùng đã có thì giữ vùng" giữ nguyên
    đoạn cũ ở chỗ cũ (kẹt 5,7 s). Vùng đáng ngờ thì không giữ, OCR không thấy lại thì bỏ."""
    para = "It was a truth universally acknowledged that a single man in possession of a fortune"
    t = RegionTracker()
    rid = t.update([block(para, Rect(0, 3, 900, 220))]).changed[0].region_id
    piece = block("a single man in possession of a fortune", Rect(0, 46, 900, 41))
    res = t.update([piece], doubtful={rid})
    assert rid in res.removed and [r.source_text for r in res.changed] == [piece.text]
    # Không đáng ngờ (game: OCR lúc tách lúc gộp) thì vẫn giữ như cũ
    t2 = RegionTracker()
    rid2 = t2.update([block(para, Rect(0, 3, 900, 220))]).changed[0].region_id
    res = t2.update([piece])
    assert res.changed == () and [r.region_id for r in t2.regions()] == [rid2]


def test_coverage_counts_height_of_lines_inside_the_region():
    """Đoạn cũ cao 220 bị hai đoạn mới phủ 41 + 73 điểm ảnh chiều cao (52%) nhưng dòng cuối các
    đoạn ngắn nên diện tích chưa tới một nửa: vẫn là chữ khác phủ quá nửa."""
    from dichtat.core.tracker import Presence

    t = RegionTracker(max_missed_frames=5)
    oid = t.update([block("Old paragraph that scrolled away long ago", Rect(0, 3, 900, 220))])
    oid = oid.changed[0].region_id
    res = t.update(
        [
            block("A heading line here", Rect(0, 46, 500, 41)),
            block("Another paragraph begins at this point", Rect(0, 150, 600, 152)),
        ],
        presence=lambda r: Presence.SAME,
    )
    assert oid in res.removed


def test_icon_read_as_letter_does_not_flip_label_or_box():
    """Master Duel 24/12: biểu tượng cạnh nút đọc lúc thành 'I' lúc không ('I SOLO' <-> 'SOLO'):
    khung đổi qua lại. Giờ chuyển một lần sang chữ sạch rồi đứng yên."""
    from dichtat.core.tracker import icon_affix

    assert icon_affix("I SOLO", "SOLO") and icon_affix("Duel Pass ©", "Duel Pass")
    assert not icon_affix("5 Cards", "Cards")  # chữ số: số lượng thật
    assert not icon_affix("Cannot Dismantle", "Dismantle")  # thêm cả một từ
    assert not icon_affix("I GO", "GO")  # nhãn quá ngắn, không đoán

    t = RegionTracker()
    noisy, clean = Rect(1700, 300, 120, 30), Rect(1718, 300, 102, 30)
    rid = t.update([block("I SOLO", noisy)]).changed[0].region_id
    t.accept(Translation(rid, 1, "TÔI CHƠI ĐƠN"))
    for _ in range(2):  # đọc sạch hai lần liền: đổi sang 'SOLO'
        up = t.update([block("SOLO", clean)])
    assert [r.region_id for r in up.changed] == [rid] and t.get(rid).source_text == "SOLO"
    t.accept(Translation(rid, t.get(rid).version, "CHƠI ĐƠN"))
    version = t.get(rid).version
    for text, rect in [("I SOLO", noisy), ("SOLO", clean)] * 3:
        up = t.update([block(text, rect)])
        assert up.changed == () and up.removed == ()
    region = t.get(rid)
    assert (region.source_text, region.rect, region.version) == ("SOLO", clean, version)
    assert region.translated_text == "CHƠI ĐƠN"


def test_block_with_one_line_replaced_is_not_a_minor_change():
    """game_sim 25/12: mô tả hai dòng đổi hẳn dòng đầu, dòng sau giữ nguyên; tỉ lệ giống 0,74 nên
    từng bị coi là OCR đọc lệch và bản dịch cũ nằm lại 2,75 s."""
    from dichtat.core.tracker import is_minor_change

    old = "Learn the story of each archetype and earn rewards by clearing gates."
    lines = ["Clear gates to earn more rewards", "and earn rewards by clearing gates."]
    assert is_minor_change(old, " ".join(lines))  # không biết từng dòng: như cũ
    assert not is_minor_change(old, " ".join(lines), lines)
    # OCR đọc lệch vài chữ trong khối hai dòng: vẫn là đổi chút ít.
    noisy = ["lf you control no face-up cards:", "you can Special Summ0n this card"]
    assert is_minor_change(
        "If you control no face-up cards: you can Special Summon this card", " ".join(noisy), noisy
    )


def test_two_lines_read_apart_then_together_become_one_region():
    """game_sim 25/12, phụ đề hai dòng: lần đầu OCR ra hai vùng, lần sau gộp cả câu. Vùng dòng dưới
    phải nhập vào vùng cả câu, không nằm lại bên dưới; bản dịch hai dòng hiện tạm tới khi có câu."""
    a, b = "The old bridge collapsed last winter,", "so we need another way across."
    top, low, both = Rect(75, 847, 547, 41), Rect(107, 886, 486, 37), Rect(75, 848, 546, 75)
    t = RegionTracker()
    first, second = t.update([block(a, top), block(b, low)]).changed
    t.update([block(f"{a} {b}", both)])
    t.update([block(f"{a} {b}", both)])
    # Chưa dòng nào có bản dịch: giữ cả hai, bản dịch của dòng dưới có thể đang về.
    assert len(t.regions()) == 2 and t.get(first.region_id).source_text == f"{a} {b}"

    t = RegionTracker()
    first, second = t.update([block(a, top), block(b, low)]).changed
    t.accept(Translation(first.region_id, 1, "Cầu cũ sập mùa đông trước,"))
    t.accept(Translation(second.region_id, 1, "nên ta cần lối khác."))
    t.update([block(f"{a} {b}", both)])
    out = t.update([block(f"{a} {b}", both)])
    assert out.removed == (second.region_id,)
    (whole,) = t.regions()
    assert whole.needs_translation
    assert whole.display_text == "Cầu cũ sập mùa đông trước, nên ta cần lối khác."
    t.accept(Translation(whole.region_id, whole.version, "Cả câu"))
    assert whole.display_text == "Cả câu"


def test_label_inside_a_merged_block_stays_when_seen_on_its_own():
    t = RegionTracker()
    big, small = Rect(0, 0, 400, 60), Rect(10, 35, 80, 20)
    t.update([block("Exit now or press Cancel", big), block("Cancel", small)])
    t.update([block("Exit now or press Cancel", big), block("Cancel", small)])
    assert len(t.regions()) == 2


def test_broken_word_pieces_on_one_row_are_absorbed_without_a_joined_translation():
    """Laptop 25/12, vết Master Duel B: OCR đọc 'Missions' thành 'Mi' và 'Ions', lần sau đọc trọn.
    Vùng mẩu thừa bị bỏ, nhưng bản dịch tạm không ghép hai mẩu thành chữ vô nghĩa."""
    t = RegionTracker()
    left, right = Rect(100, 100, 24, 20), Rect(128, 100, 52, 20)
    one, two = t.update([block("Mi", left), block("Ions", right)]).changed
    t.accept(Translation(one.region_id, 1, "[vi] Mi"))
    t.accept(Translation(two.region_id, 1, "[vi] Ions"))
    word = Rect(100, 100, 80, 20)
    t.update([block("Missions", word)])
    t.update([block("Missions", word)])
    (only,) = t.regions()
    assert only.source_text == "Missions"
    assert only.display_text in (None, "[vi] Mi", "[vi] Ions")


def test_heading_over_a_scrolled_paragraph_does_not_keep_it():
    """Laptop 25/12: trang cuộn mà không dời vùng theo được, tiêu đề 'CHAPTER XIV' nằm trên chỗ
    đoạn văn cũ và được coi là mảnh đọc lệch của nó (fuzzy_contains cộng mẩu khớp rải rác), đoạn
    cũ được giữ và bản dịch nằm sai chỗ gần 6 s. Ảnh chỗ đó đã đổi hẳn thì không giữ."""
    from dichtat.core.tracker import Presence

    para = (
        "He was interrupted by a summons from the house, and the whole party walked over to the "
        "parsonage together, where Mr. Collins had been expecting them for some time. To "
        "Catherine and Lydia, who had nothing better to do, it seemed the end of all pleasure."
    )
    for seen, kept in ((Presence.GONE, False), (Presence.UNSURE, True)):
        tracker = RegionTracker()
        tracker.update([TextBlock((), Rect(100, 700, 800, 110), para)])
        heading = TextBlock((), Rect(100, 780, 300, 30), "CHAPTER XIV")
        tracker.update([heading], presence=lambda r, seen=seen: seen)
        texts = [r.source_text for r in tracker.regions()]
        assert (para in texts) is kept
