"""Chỉ số đổi dấu ngay tại chỗ: vùng chữ phải nhận chữ mới, OCR đọc lệch thì không (vòng 50)."""

from __future__ import annotations

import pytest

from dichtat.core.models import OcrLine, Rect, TextBlock, Translation
from dichtat.core.tracker import RegionTracker, same_reading

RECT = Rect(100, 100, 160, 30)


def block(text: str) -> TextBlock:
    return TextBlock((OcrLine(text, RECT, 1.0, "en"),), RECT, text, "en")


def tracked(text: str, translation: str) -> RegionTracker:
    tracker = RegionTracker()
    for _ in range(3):
        tracker.update([block(text)])
    region = tracker.regions()[0]
    tracker.accept(Translation(region.region_id, region.version, translation))
    return tracker


@pytest.mark.parametrize(
    ("a", "b"), [("ATK +5", "ATK -5"), ("Speed 1.5", "Speed 15"), ("ATK 5", "ATK +5")]
)
def test_value_changes_are_not_the_same_reading(a, b):
    assert not same_reading(a, b)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("1,000 G", "1000 G"),
        ("LP BOOO", "LP 8000"),
        ("LP 2.5", "LP 2,5"),
        ("Damage \u22125", "Damage -5"),
        ("Duel Pass.", "Duel Pass"),
        ("10-12 days", "10\u201312 days"),
    ],
)
def test_ocr_noise_is_the_same_reading(a, b):
    assert same_reading(a, b)


def test_region_takes_the_new_sign_and_reuses_old_text_when_it_returns():
    tracker = tracked("ATK +5", "Công +5")
    tracker.update([block("ATK -5")])
    assert tracker.regions()[0].source_text == "ATK +5"  # đọc lệch một lần thì chưa đổi
    tracker.update([block("ATK -5")])
    region = tracker.regions()[0]
    assert region.source_text == "ATK -5"
    assert region.translated_text is None
    for _ in range(2):
        tracker.update([block("ATK +5")])
    region = tracker.regions()[0]
    assert (region.source_text, region.translated_text) == ("ATK +5", "Công +5")
