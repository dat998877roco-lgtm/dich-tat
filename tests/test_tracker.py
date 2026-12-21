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
