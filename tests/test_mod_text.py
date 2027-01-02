"""Chữ mod gửi: giao diện đi model nhanh và giữ thẻ định dạng, hiệu ứng lá bài đi bộ dịch chính."""

from __future__ import annotations

import pytest

from dichtat.app.mod_text import is_effect, translate_pieces
from dichtat.app.xunity_server import XUnityServer
from dichtat.core.models import Translation, TranslationContext

EFFECT = (
    'If you control no face-up cards: You can Special Summon 1 "Dark Magician" from your hand. '
    "You can only use this effect once per turn."
)


class _Service:
    def __init__(self, tag, fail=False):
        self.tag, self.fail, self.asked, self.ctx = tag, fail, [], None

    def translate(self, segments, ctx):
        self.ctx = ctx
        self.asked += [s.text for s in segments]
        if self.fail:
            raise RuntimeError("no model")
        return [Translation(s.region_id, 1, f"{self.tag}:{s.text}") for s in segments]


def _server(main, fast):
    ctx = TranslationContext(source_lang="en", glossary={"GY": "Mộ"})
    return XUnityServer(lambda: main, lambda: ctx, 0, make_fast=lambda: fast)


def _shout(segments):
    return {s.region_id: s.text.upper() for s in segments}


def test_effect_text_is_told_from_interface_text():
    assert is_effect(EFFECT)
    for text in ("Special Summon 5 monsters", "Close", "New pack out now! " * 20):
        assert not is_effect(text)


def test_markup_placeholders_and_line_breaks_stay():
    text = "<size=32>New pack</size>\r\nGet <color=#FF0000>100</color> gems, {0}"
    assert translate_pieces(text, _shout) == (
        "<size=32>NEW PACK</size>\r\nGET <color=#FF0000>100</color> GEMS, {0}"
    )
    assert translate_pieces("<b>12</b>", _shout) == "<b>12</b>"
    assert translate_pieces("one\ntwo", lambda segs: {0: "một"}) == ""


@pytest.mark.parametrize(
    ("text", "vi"),
    [
        ("- Jan 14 11:59", "- 14/1 11:59"),
        ("Jan 08 10:59 - Jan 14, 2027", "8/1 10:59 - 14/1/2027"),
        ("31 Dec 2026 22:00", "31/12/2026 22:00"),
        ("Ends 2027 Jan 06 10:59", "ENDS 6/1/2027 10:59"),
        ("You may 2", "YOU MAY 2"),
        ("<b>29 day(s) left</b> LOG", "<b>Còn 29 ngày</b> NHẬT KÝ"),
    ],
)
def test_dates_keep_their_numbers(text, vi):
    assert translate_pieces(text, _shout) == vi


def test_fast_model_for_interface_main_model_for_effects():
    main, fast = _Service("main"), _Service("fast")
    server = _server(main, fast)
    assert server.translate("New pack") == "fast:New pack"
    assert server.translate(EFFECT) == f"main:{EFFECT}"
    assert fast.asked == ["New pack"] and main.asked == [EFFECT.replace("Dark Magician", "ZX1")]
    assert main.ctx.glossary == {"GY": "Mộ"}  # tên bài đã che, từ điển không đổi theo câu


@pytest.mark.parametrize("fast", [None, _Service("fast", fail=True)])
def test_main_model_takes_over_without_the_fast_one(fast):
    assert _server(_Service("main"), fast).translate("New pack") == "main:New pack"


def test_light_mode_never_reaches_the_main_model():
    def no_main():
        raise AssertionError("game đang mở mà vẫn gọi model trên card đồ hoạ")

    ctx = TranslationContext(source_lang="en", glossary={})
    fast = _Service("fast")
    server = XUnityServer(no_main, lambda: ctx, 0, lambda: fast, light_only=lambda: True)
    assert server.translate("New pack") == "fast:New pack"
    assert "fast:" in server.translate(EFFECT) and '"Dark Magician"' in server.translate(EFFECT)
    for broken in (None, _Service("fast", fail=True)):
        dead = XUnityServer(no_main, lambda: ctx, 0, lambda b=broken: b, light_only=lambda: True)
        assert dead.translate("New pack") == "" and dead.translate(EFFECT) == ""


@pytest.mark.parametrize(
    ("text", "vi"),
    [
        ("【Spell】", "【Phép】"),
        ("【Trap】", "【Bẫy】"),
        ("[SPELL CARD    ]", "[BÀI PHÉP    ]"),
        ("【Cyberse/Effect】", "【Cyberse/Effect】"),
        ("[Cyberse/Link/Effect]", "[Cyberse/Link/Effect]"),
        ("Normal Trap", "Bẫy Thường"),
    ],
)
def test_card_type_lines(text, vi):
    assert translate_pieces(text, lambda segs: {}) == vi
