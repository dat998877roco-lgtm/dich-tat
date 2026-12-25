"""Dời bản dịch theo chữ trôi trong game (core/chase.py, ScreenPipeline._chase)."""

import threading

import cv2
import numpy as np

from dichtat.core.chase import can_chase, find_move
from dichtat.core.models import Rect, TranslationContext
from dichtat.core.pipeline import ScreenPipeline
from dichtat.core.presence import ink_signature
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from tests.conftest import FakeOcr

W, H = 640, 360
ORIGIN = Rect(100, 50, W, H)


def screen(*texts, bg=60):
    """Khung hình có các dòng chữ (chữ, x, y); trả về cả khung chữ của từng dòng."""
    frame = np.full((H, W, 3), bg, np.uint8)
    boxes = []
    for text, x, y in texts:
        (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.putText(
            frame,
            text,
            (x + 3, y + 3 + h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        boxes.append((text, Rect(x, y, w + 6, h + 9)))
    return frame, boxes


def test_find_move_follows_text_and_ignores_other_text():
    a, [(_, rect)] = screen(("Structure Deck", 100, 200))
    sig = ink_signature(a, rect)
    assert can_chase(sig)
    b, _ = screen(("Structure Deck", 137, 121), ("Rental Shop", 100, 200))
    assert find_move(sig, b, rect) == (37, -79)
    c, _ = screen(("Rental Shop", 100, 200), ("Missions today", 60, 120))
    assert find_move(sig, c, rect) is None


def test_very_short_text_is_not_chased():
    a, [(_, rect)] = screen(("I", 100, 200))
    assert not can_chase(ink_signature(a, rect))
    assert not can_chase(None)


def start(db, *texts):
    ocr = FakeOcr([])
    pipe = ScreenPipeline(ocr, TranslationService(MockTranslator(), db))
    frame, ocr.lines = screen(*texts)
    ocr.frame = frame
    for tr in pipe.translate(pipe.scan(frame, ORIGIN).segments, TranslationContext()):
        pipe.tracker.accept(tr)
    return pipe, ocr


def shown(pipe):
    return {r.source_text: (r.rect.x - 100, r.rect.y - 50, r.display_text) for r in regions(pipe)}


def regions(pipe):
    return pipe.tracker.regions()


def test_sliding_list_keeps_its_translations(db):
    pipe, _ = start(db, ("Structure Deck", 60, 100), ("Rental Shop", 60, 220))
    before = shown(pipe)
    frame, _ = screen(("Structure Deck", 60, 40), ("Rental Shop", 60, 160))
    assert pipe.quick_check(frame, ORIGIN) == []
    assert len(pipe.last_moved) == 2
    after = shown(pipe)
    for text, (x, y, translated) in before.items():
        assert after[text] == (x, y - 60, translated)


def test_replaced_text_is_still_removed(db):
    pipe, _ = start(db, ("Structure Deck", 60, 100))
    frame, _ = screen(("Friend battles", 60, 100))
    assert len(pipe.quick_check(frame, ORIGIN)) == 1
    assert regions(pipe) == [] and pipe.last_moved == []


def test_text_does_not_jump_onto_an_identical_label(db):
    pipe, _ = start(db, ("Structure Deck", 60, 60), ("Structure Deck", 60, 160))
    frame, _ = screen(("Structure Deck", 60, 160))
    assert len(pipe.quick_check(frame, ORIGIN)) == 1
    assert [r.rect.y - 50 for r in regions(pipe)] == [160]


def test_subtitle_only_mode_does_not_chase(db):
    pipe, _ = start(db, ("Structure Deck", 60, 100))
    pipe.subtitles = object()
    frame, _ = screen(("Structure Deck", 60, 40))
    assert len(pipe.quick_check(frame, ORIGIN)) == 1


class OneFrame:
    """Bộ chụp màn hình giả: luôn trả khung hình `frame`."""

    def __init__(self, frame):
        self.frame = frame

    def grab(self, rect):
        return self.frame, rect


def test_scanner_looks_more_often_while_text_drifts(qapp, db):
    from dichtat.app.window_mode import CHASE_TICK_S, CHASE_WINDOW_S, WindowScanner

    pipe, _ = start(db, ("Structure Deck", 60, 100), ("Rental Shop", 60, 220))
    now = [10.0]
    scanner = WindowScanner(
        ocr_factory=lambda lang: None,
        translator_factory=lambda name: MockTranslator(),
        db_factory=lambda: db,
        window_api=object(),
        clock=lambda: now[0],
    )
    scanner._tracker = pipe.tracker
    assert scanner._tick(0.25, now[0]) == 0.25

    def look(*texts):
        return scanner._quick_once(pipe, OneFrame(screen(*texts)[0]), 0, ORIGIN, threading.Event())

    # Chỉ trôi: dời bản dịch, không đòi OCR đọc lại cả màn hình, và xem lại sớm hơn.
    assert look(("Structure Deck", 60, 70), ("Rental Shop", 60, 190)) is False
    assert shown(pipe)["Rental Shop"][:2] == (60, 190)
    assert scanner._tick(0.25, now[0]) == CHASE_TICK_S
    assert scanner._tick(0.25, now[0] + CHASE_WINDOW_S) == 0.25
    # Vừa trôi vừa có chữ mất hẳn: đọc lại ngay như trước.
    assert look(("Structure Deck", 60, 40)) is True
    # Đọc web giữ nguyên nhịp cũ.
    scanner.follow_scroll = True
    assert scanner._tick(0.25, now[0]) == 0.25
