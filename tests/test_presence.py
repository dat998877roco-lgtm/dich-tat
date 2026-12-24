"""Xét chữ còn hay mất bằng nét chữ (core/presence.py, theo thread nghiên cứu quét game 24/12)."""

import numpy as np

from dichtat.core.models import Rect
from dichtat.core.pipeline import ScreenPipeline
from dichtat.core.presence import ink_signature, ink_verdict, worth_tracking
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
