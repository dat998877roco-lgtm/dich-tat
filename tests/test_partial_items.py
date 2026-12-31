"""Quét một phần mô tả lá bài: mục "● ..." không lúc dính lúc tách, hàng sót không làm vùng co."""

from functools import reduce

import pytest

from dichtat.core.bullets import split_known_items
from dichtat.core.models import OcrLine, Rect, TextBlock
from dichtat.core.tracker import Presence, RegionTracker

HEAD = OcrLine("Activate 1 of these effects;", Rect(50, 418, 252, 19))
ITEM = OcrLine("● Destroy all Attack Position", Rect(51, 447, 268, 20))
MORE = OcrLine("monsters your opponent controls.", Rect(51, 472, 320, 19))
LAST = OcrLine("● Destroy all Spells and Traps", Rect(51, 501, 284, 20))


def _block(*lines, **more):
    rect = reduce(Rect.union, (ln.rect for ln in lines))
    return TextBlock(tuple(lines), rect, " ".join(ln.text for ln in lines), **more)


def _texts(blocks):
    return [b.text for b in blocks]


def test_lone_item_leaves_the_paragraph_when_the_list_is_known():
    out = split_known_items([_block(HEAD, ITEM, MORE)], [(LAST.rect, LAST.text)])
    assert _texts(out) == [HEAD.text, f"{ITEM.text} {MORE.text}"]
    assert out[1].rect == ITEM.rect.union(MORE.rect)


@pytest.mark.parametrize(
    "known",
    [
        [],
        [(LAST.rect, "Destroy all Spells and Traps")],  # vùng cũ không phải mục
        [(Rect(400, 501, 284, 20), LAST.text)],  # danh sách ở cột khác
        [(Rect(51, 850, 284, 20), LAST.text)],  # danh sách ở xa
    ],
)
def test_lone_item_stays_without_a_known_list(known):
    block = _block(HEAD, ITEM, MORE)
    assert split_known_items([block], known) == [block]


def test_item_that_opens_its_block_is_left_alone():
    block = _block(ITEM, MORE)
    assert split_known_items([block], [(LAST.rect, LAST.text)]) == [block]


def _seen(presence):
    return lambda region: presence


def test_missing_row_keeps_the_region_while_the_picture_is_the_same():
    t = RegionTracker()
    whole = _block(ITEM, MORE)
    region = t.update([whole]).changed[0]
    for _ in range(4):
        assert t.update([_block(ITEM)], None, _seen(Presence.SAME)).changed == ()
    assert (region.source_text, region.rect) == (whole.text, whole.rect)


@pytest.mark.parametrize("presence", [Presence.CHANGED, Presence.GONE, Presence.UNSURE])
def test_missing_row_is_believed_when_the_picture_changed(presence):
    t = RegionTracker()
    region = t.update([_block(ITEM, MORE)]).changed[0]
    for _ in range(4):
        t.update([_block(ITEM)], None, _seen(presence))
    assert region.source_text == ITEM.text


def test_region_joined_by_mistake_is_split_when_both_parts_are_read():
    t = RegionTracker()
    t.update([_block(HEAD, ITEM, MORE)])
    for _ in range(4):
        t.update([_block(HEAD), _block(ITEM, MORE)], None, _seen(Presence.SAME))
    assert sorted(r.source_text for r in t.regions()) == sorted(
        [HEAD.text, f"{ITEM.text} {MORE.text}"]
    )


GOOD = "If you control no face-up cards: Activate these effects"
BROKEN = "if you cont roi no face-up caw: Activate these effects"


def test_broken_reading_does_not_replace_the_good_one_while_the_picture_is_the_same():
    t = RegionTracker()
    region = t.update([_block(OcrLine(GOOD, HEAD.rect))]).changed[0]
    for i in range(6):  # đọc hỏng, mỗi lần một khác
        broken = BROKEN if i % 2 else BROKEN.replace("cont roi", "contr ol")
        t.update([_block(OcrLine(broken, HEAD.rect))], None, _seen(Presence.SAME))
    assert region.source_text == GOOD


@pytest.mark.parametrize(
    ("new", "presence"),
    [(BROKEN, Presence.CHANGED), (GOOD.replace("no face-up", "2 face-up"), Presence.SAME)],
)
def test_new_text_is_believed_when_picture_or_number_changed(new, presence):
    t = RegionTracker()
    region = t.update([_block(OcrLine(GOOD, HEAD.rect))]).changed[0]
    for _ in range(3):
        t.update([_block(OcrLine(new, HEAD.rect))], None, _seen(presence))
    assert region.source_text == new


def test_reading_repeated_many_times_wins_in_the_end():
    t = RegionTracker()
    region = t.update([_block(OcrLine(GOOD, HEAD.rect))]).changed[0]
    for _ in range(8):
        t.update([_block(OcrLine(BROKEN, HEAD.rect))], None, _seen(Presence.SAME))
    assert region.source_text == BROKEN


@pytest.mark.parametrize("junk", [" cont±'0y", " corn 01315."])
def test_digits_inside_garbage_do_not_count_as_a_new_number(junk):
    t = RegionTracker()
    region = t.update([_block(OcrLine(GOOD, HEAD.rect))]).changed[0]
    t.update([_block(OcrLine(BROKEN + junk, HEAD.rect))], None, _seen(Presence.SAME))
    assert region.source_text == GOOD


def test_first_row_of_an_item_is_not_left_inside_the_whole_item():
    head = OcrLine("● Destroy all Attack Position", Rect(51, 447, 268, 20))
    tail = OcrLine("monsiefS youf opponeni", Rect(51, 472, 320, 20))
    whole = OcrLine("monsters your opponent controls.", tail.rect)
    t = RegionTracker()
    t.update([_block(head), _block(tail)])
    t.update([_block(head, whole)], None, _seen(Presence.SAME))
    assert [r.source_text for r in t.regions()] == [_block(head, whole).text]
