"""Cổng dịch cho XUnity: trả đúng bản dịch, chỉ nhận yêu cầu từ chương trình trên máy."""

from __future__ import annotations

import urllib.error
import urllib.request
from urllib.parse import quote

import pytest

from dichtat.app.xunity_server import MAX_CHARS, XUnityServer
from dichtat.core.models import Translation, TranslationContext


class _Service:
    def __init__(self):
        self.asked = []

    def translate(self, segments, ctx):
        text = segments[0].text
        self.asked.append(text)
        if text == "boom":
            raise RuntimeError("model down")
        return [] if text == "skip" else [Translation(0, 1, f"vi: {text}")]


@pytest.fixture
def server():
    service = _Service()
    s = XUnityServer(lambda: service, lambda: TranslationContext(source_lang="en"), port=0)
    s.start()
    yield s, service
    s.stop()


def _get(server, path, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{server.port}{path}", headers=headers or {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=5) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")


def test_translates_the_text_xunity_sends(server):
    s, service = server
    path = "/translate?from=en&to=vi&text=" + quote("Draw 1 card.\nRồi & + %")
    assert _get(s, path) == (200, "vi: Draw 1 card.\nRồi & + %")


@pytest.mark.parametrize(
    "headers",
    [{"Origin": "https://x.example"}, {"Sec-Fetch-Site": "cross-site"}, {"Host": "x.example"}],
)
def test_web_pages_are_refused(server, headers):
    s, service = server
    assert _get(s, "/translate?text=hi", headers) == (403, "")
    assert service.asked == []


@pytest.mark.parametrize(
    ("path", "status"),
    [
        ("/translate", 400),
        ("/translate?text=" + "a" * (MAX_CHARS + 1), 400),
        ("/other?text=hi", 404),
        ("/translate?text=boom", 500),
        ("/translate?text=skip", 500),
    ],
)
def test_bad_requests_and_failures_return_no_text(server, path, status):
    s, _ = server
    assert _get(s, path) == (status, "")
    assert _get(s, "/translate?text=ok") == (200, "vi: ok")


def test_busy_port_is_reported(server):
    s, _ = server
    other = XUnityServer(lambda: None, lambda: None, port=s.port)
    with pytest.raises(OSError):
        other.start()


def test_switching_the_port_on_and_off_from_the_app(qapp):
    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import SnipController
    from dichtat.storage.db import Database
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map

    m = screen_map(qapp)
    c = SnipController(
        qapp,
        Settings(translator="mock", xunity_port=0),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda s: None,
        db_factory=lambda: Database(":memory:"),
    )
    seen = []
    c.xunity_toggled.connect(seen.append)
    c.set_xunity(True)
    assert c.xunity_mode and c.settings.xunity_server
    assert _get(c._xunity, "/translate?text=Hello")[0] == 200
    c.set_xunity(False)
    assert not c.xunity_mode and not c.settings.xunity_server
    assert seen == [True, False]
    c.stop()


def test_ollama_is_not_used_while_the_game_is_open(qapp, monkeypatch):
    from dichtat.app import snip_app
    from tests.test_settings_dialog import _controller

    made = {}
    monkeypatch.setattr(snip_app, "XUnityServer", lambda *a, **kw: made.update(kw) or _Quiet())
    c = _controller(qapp, [])
    try:
        for name, light in (("ollama", True), ("gemini", c.settings.local_fallback)):
            c.settings.translator = name
            c._start_xunity()
            c._xunity_ctx = TranslationContext(source_lang="en")
            assert made["light_only"]() is light
    finally:
        c.stop()


class _Quiet:
    port = 0

    def start(self):
        pass

    stop = start


def test_duel_screen_wording_is_used(server):
    s, service = server
    assert _get(s, "/translate?text=Turn%203") == (200, "Lượt 3")
    owner = "© 2020 Studio Dice\n© 2026 Konami Digital Entertainment"
    assert _get(s, "/translate?text=" + quote(owner)) == (200, owner)
    prompt = quote("Select the <c>card</c> to send to the <c>Graveyard</c>.")
    assert _get(s, f"/translate?text={prompt}")[1] == ("Chọn <c>lá bài</c> để gửi vào <c>Mộ</c>.")
    assert service.asked == []


@pytest.mark.parametrize(
    ("text", "vi"),
    [
        ("01 Jan\xa008:00 - 01 Feb\xa005:59", "1/1 08:00 - 1/2 05:59"),
        ("~ 04 Jan\xa010:59", "~ 4/1 10:59"),
        (
            "You are <color=#FFF400><size=120%>Going Second</size></color>.",
            "Bạn <color=#FFF400><size=120%>đi sau</size></color>.",
        ),
        ("<style=notice1>RANK UP!!</style>", "<style=notice1>LÊN HẠNG!!</style>"),
        (
            "Select <c>Xyz Material(s)</c> to be detached.",
            "Chọn <c>nguyên liệu Xyz</c> để tách ra.",
        ),
        ('New Selection Pack "A B" is here!', 'Selection Pack mới "A B" đã có mặt!'),
        ("NEXT BRONZE Tier 5", "Tiếp theo: BRONZE Bậc 5"),
        ("RANK\xa0UP!!", "LÊN HẠNG!!"),
        ("Main1", "Main 1"),
        ("Secret/Equip a card (2/100)", "Bí mật: Trang bị 1 lá bài (2/100)"),
        ("Activate a Spell Card (2/3)", "Kích hoạt 1 Bài Phép (2/3)"),
        (
            "Select Xyz Material(s) to be detached.\n\uff080/2\uff09",
            "Chọn nguyên liệu Xyz để tách ra.\n\uff080/2\uff09",
        ),
        ("Destroy", "Phá hủy"),
    ],
)
def test_lines_seen_in_real_duels(server, text, vi):
    s, service = server
    assert _get(s, "/translate?text=" + quote(text)) == (200, vi)
    assert service.asked == []


def test_the_letter_the_font_lacks_is_never_sent(server):
    s, service = server
    for source, vi in (
        ("Destroy", "Phá hủy"),
        ("kỷ niệm, tỷ lệ, quỷ", "vi: kỉ niệm, tỉ lệ, quỉ"),
        ("In 21h\nUnlocked", "Mở sau 21 giờ"),
    ):
        assert _get(s, "/translate?text=" + quote(source)) == (200, vi)


def test_short_rule_sentences_take_the_card_path():
    from dichtat.app.mod_text import is_effect

    assert is_effect("This card is unaffected by other cards' effects.")
    assert is_effect("The next battle or effect damage you take this turn will become 0.")
    assert not is_effect("Sound Effect Volume")


def test_selected_choice_is_a_sentence_not_a_card_name(server, monkeypatch):
    s = server[0] if isinstance(server, tuple) else server
    monkeypatch.setattr(s, "_translate_text", lambda text, ctx: f"[{text}]")
    assert s.translate('"Use the effect." was selected.') == '"[Use the effect.]" đã được chọn.'
    assert s.translate('"Ash Blossom" was selected.') == '["Ash Blossom" was selected.]'


@pytest.mark.parametrize(
    ("text", "card"),
    [
        ("Destroy it.", True),
        ("increase its Level by 1.", True),
        ("Your opponent draws 1 card.", True),
        ("Shuffle it into the Deck.", True),
        ("Change your Protector.", False),
        ("Send a friend request.", False),
        ("Set", False),
        ("Add to Favorites", False),
    ],
)
def test_short_effects_take_the_card_path(text, card):
    from dichtat.app.xunity_server import _SHORT_EFFECT

    assert bool(_SHORT_EFFECT.match(text)) is card
