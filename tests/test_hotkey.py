import pytest

pytest.importorskip("PySide6")

from dichtat.platform.hotkey import (  # noqa: E402
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    MOD_WIN,
    format_hotkey,
    parse_hotkey,
)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Ctrl+Alt+D", (MOD_CONTROL | MOD_ALT, 0x44)),
        ("ctrl + shift + 5", (MOD_CONTROL | MOD_SHIFT, 0x35)),
        ("Alt+F12", (MOD_ALT, 0x7B)),
        ("Win+Space", (MOD_WIN, 0x20)),
        ("Control+Meta+F1", (MOD_CONTROL | MOD_WIN, 0x70)),
    ],
)
def test_parse_ok(text, expected):
    assert parse_hotkey(text) == expected


@pytest.mark.parametrize(
    "text",
    ["", "D", "Ctrl+", "Ctrl+Ctrl+D", "Ctrl+Alt", "Hyper+D", "Ctrl+F25", "Ctrl+Enter", "Ctrl++"],
)
def test_parse_bad(text):
    with pytest.raises(ValueError):
        parse_hotkey(text)


def test_format():
    assert format_hotkey("ctrl+alt+d") == "Ctrl+Alt+D"
    assert format_hotkey("control+shift+f5") == "Ctrl+Shift+F5"
    assert format_hotkey("alt+space") == "Alt+Space"


def test_global_hotkeys_off_windows(qapp):
    import sys

    from dichtat.platform.hotkey import GlobalHotkeys

    hk = GlobalHotkeys()
    if sys.platform == "win32":
        pytest.skip("chỉ kiểm tra nhánh không phải Windows")
    assert not hk.supported
    assert "Windows" in hk.register("select", "Ctrl+Alt+D")
    assert "cần ít nhất một phím" in hk.register("select", "D")
