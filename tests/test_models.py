import pytest

from dichtat.core.models import Rect


def test_rect_iou_and_union():
    a = Rect(0, 0, 10, 10)
    b = Rect(5, 0, 10, 10)
    assert a.intersection(b) == Rect(5, 0, 5, 10)
    assert a.union(b) == Rect(0, 0, 15, 10)
    assert a.iou(b) == pytest.approx(50 / 150)
    assert a.iou(Rect(20, 20, 5, 5)) == 0.0


def test_rect_touching_edges_do_not_intersect():
    assert Rect(0, 0, 10, 10).intersection(Rect(10, 0, 5, 5)) is None


def test_rect_rejects_negative_size():
    with pytest.raises(ValueError):
        Rect(0, 0, -1, 5)
