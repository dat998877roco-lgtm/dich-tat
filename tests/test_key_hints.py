"""Hình phím bấm cạnh tên nút trong game (core/key_hints.py)."""

from __future__ import annotations

import cv2
import numpy as np

from dichtat.context.ui_words import ui_word_translation
from dichtat.core.key_hints import split_key, without_keys
from dichtat.core.models import OcrLine, Rect
from dichtat.core.pipeline import ScreenPipeline
from tests.conftest import FakeOcr


def label(text: str) -> bool:
    return ui_word_translation(text, None) is not None


def test_key_beside_a_button_name():
    assert split_key("[E] Open", label) == ("Open", True)
    assert split_key("Esc BACK", label) == ("BACK", True)
    assert split_key("Heal RB", label) == ("Heal", False)
    assert split_key("Shift設定", label) == ("設定", True)
    assert split_key("回ポーズ", label) == ("ポーズ", True)  # phím Q đọc thành chữ Hán
    assert split_key("②スキップ", label) == ("スキップ", True)
    assert split_key("닫기 ㄴ2", label) == ("닫기", False)
    assert split_key("hift MAP", label) == ("MAP", True)  # khung cắt xén nửa cái phím
    assert split_key("戻る⊗", label) == ("戻る", False)


def test_words_and_speech_are_not_keys():
    for text in (
        "Open",
        "I agree",
        "Jump!",
        "- Next",
        "Status:",
        "Topen",
        "Level 5",
        "Open the door",
        "E Talk to the old man",
        "不使用",  # "không dùng", không phải phím kèm "使用"
        "新地图",
        "",
    ):
        assert split_key(text, label) is None, text


def picture(left_key: bool) -> tuple[np.ndarray, Rect]:
    """Phím vuông 30 px, cách 12 px, rồi chữ "Open" trên nền tối."""
    img = np.full((120, 400, 4), 30, np.uint8)
    key_x, text_x = (40, 82) if left_key else (150, 60)
    cv2.rectangle(img, (key_x, 40), (key_x + 30, 70), (240, 240, 240, 255), 2)
    cv2.putText(img, "E", (key_x + 8, 63), 0, 0.7, (240, 240, 240, 255), 2)
    cv2.putText(img, "Open", (text_x, 64), 0, 1.0, (240, 240, 240, 255), 2)
    return img, Rect(38, 38, 124, 36) if left_key else Rect(58, 38, 124, 36)


def cropper(img):
    whole = Rect(0, 0, img.shape[1], img.shape[0])
    return lambda r: img[r.y : r.bottom, r.x : r.right] if r.intersection(whole) == r else None


def test_translation_box_leaves_the_key_visible():
    img, rect = picture(left_key=True)
    [line] = without_keys([OcrLine("E Open", rect)], cropper(img), label)
    assert line.text == "Open" and 72 <= line.rect.x <= 86 and line.rect.right == rect.right
    img, rect = picture(left_key=False)
    [line] = without_keys([OcrLine("Open E", rect)], cropper(img), label)
    assert line.text == "Open" and line.rect.x == rect.x and 125 <= line.rect.right <= 150


def test_without_a_clear_gap_the_line_is_kept():
    flat = np.full((120, 400, 4), 30, np.uint8)
    line = OcrLine("E Open", Rect(38, 38, 124, 36))
    assert without_keys([line], cropper(flat), label) == [line]
    outside = OcrLine("E Open", Rect(380, 38, 124, 36))
    assert without_keys([outside], cropper(flat), label) == [outside]
    # Mẩu viền của phím đọc thành dấu ngoặc: bỏ mẩu đó, khung giữ nguyên.
    [scrap] = without_keys([OcrLine(")Open", line.rect)], cropper(flat), label)
    assert scrap == OcrLine("Open", line.rect)


def test_key_read_as_its_own_line():
    name, key = OcrLine("Open", Rect(100, 40, 80, 30)), OcrLine("RB", Rect(60, 42, 30, 26))
    far = OcrLine("RB", Rect(400, 42, 30, 26))
    none = without_keys([key, name, far], lambda r: None, label)
    assert none == [name, far]


def test_game_scan_translates_the_name_only_and_web_pages_are_untouched():
    img, rect = picture(left_key=True)
    for follow, expected in ((False, "Open"), (True, "E Open")):
        ocr = FakeOcr([("E Open", rect)])
        ocr.frame = img
        pipeline = ScreenPipeline(ocr, ocr_lang="en", follow_scroll=follow)
        res = pipeline.scan(img, Rect(0, 0, 400, 120))
        assert [s.text for s in res.segments] == [expected]
