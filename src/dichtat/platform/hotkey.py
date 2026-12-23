"""Phím tắt toàn cục trên Windows (RegisterHotKey) cho Qt.

- `parse_hotkey("Ctrl+Alt+D")` đổi chuỗi phím tắt thành (modifiers, virtual-key).
- `GlobalHotkeys` đăng ký phím tắt ở luồng giao diện và phát signal `activated(name)`.

RegisterHotKey với hwnd = NULL gắn phím tắt vào luồng gọi; Windows gửi WM_HOTKEY vào
hàng đợi của luồng đó và bộ lọc native event của Qt nhận được. Phải gọi từ luồng UI.
Khi app nhận WM_HOTKEY, Windows cho phép app đưa cửa sổ của mình lên trước.
"""

from __future__ import annotations

import ctypes
import logging
import sys

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Signal

log = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
MOD_NOREPEAT = 0x4000
WM_HOTKEY = 0x0312

_MODIFIERS = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "meta": MOD_WIN,
}
_NAMED_KEYS = {
    "space": 0x20,
    "tab": 0x09,
    "insert": 0x2D,
    "ins": 0x2D,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "pause": 0x13,
}


def parse_hotkey(text: str) -> tuple[int, int]:
    """'Ctrl+Alt+D' -> (MOD_CONTROL | MOD_ALT, 0x44). Báo ValueError nếu không hợp lệ.

    Bắt buộc có ít nhất một phím bổ trợ để không chặn phím gõ thường của game.
    """
    parts = [p.strip().lower() for p in text.split("+")]
    if not text.strip() or any(not p for p in parts):
        raise ValueError(f"Phím tắt không hợp lệ: {text!r}")
    *mod_parts, key = parts
    mods = 0
    for p in mod_parts:
        if p not in _MODIFIERS:
            raise ValueError(f"Phím bổ trợ không hợp lệ: {p!r} (dùng Ctrl, Alt, Shift, Win)")
        bit = _MODIFIERS[p]
        if mods & bit:
            raise ValueError(f"Phím bổ trợ bị lặp: {p!r}")
        mods |= bit
    if key in _MODIFIERS:
        raise ValueError(f"Thiếu phím chính trong {text!r}")
    if mods == 0:
        raise ValueError(f"Phím tắt {text!r} cần ít nhất một phím Ctrl, Alt, Shift hoặc Win")
    return mods, _virtual_key(key)


def _virtual_key(key: str) -> int:
    if len(key) == 1 and ("a" <= key <= "z" or "0" <= key <= "9"):
        return ord(key.upper())
    if key.startswith("f") and key[1:].isdigit() and 1 <= int(key[1:]) <= 24:
        return 0x70 + int(key[1:]) - 1
    if key in _NAMED_KEYS:
        return _NAMED_KEYS[key]
    raise ValueError(f"Phím chính không hỗ trợ: {key!r} (dùng A-Z, 0-9, F1-F24, Space...)")


def hotkey_label(text: str) -> str:
    """Như format_hotkey nhưng không báo lỗi: phím sai thì hiện nguyên văn để người dùng thấy."""
    try:
        return format_hotkey(text)
    except ValueError:
        return text


def format_hotkey(text: str) -> str:
    """Chuẩn hoá cách viết để hiển thị: 'ctrl+alt+d' -> 'Ctrl+Alt+D'."""
    parse_hotkey(text)
    names = {
        "ctrl": "Ctrl",
        "control": "Ctrl",
        "alt": "Alt",
        "shift": "Shift",
        "win": "Win",
        "meta": "Win",
    }
    out = []
    for p in (p.strip().lower() for p in text.split("+")):
        if p in names:
            out.append(names[p])
        elif len(p) == 1 or (p.startswith("f") and p[1:].isdigit()):
            out.append(p.upper())
        else:
            out.append(p.capitalize())
    return "+".join(out)


class _Filter(QAbstractNativeEventFilter):
    def __init__(self, on_hotkey) -> None:  # noqa: ANN001
        super().__init__()
        self._on_hotkey = on_hotkey
        self._last: tuple[int, int] | None = None

    def nativeEventFilter(self, event_type, message):  # noqa: ANN001, ANN201, N802
        try:
            if not bytes(event_type.data()).startswith(b"windows"):
                return False, 0
            from ctypes import wintypes

            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                # Một WM_HOTKEY có thể đi qua bộ lọc hai lần (dispatcher và window proc).
                key = (int(msg.wParam), int(msg.time))
                if key != self._last:
                    self._last = key
                    self._on_hotkey(int(msg.wParam))
        except Exception:  # bộ lọc không được làm hỏng vòng lặp sự kiện
            log.exception("Lỗi trong bộ lọc phím tắt")
        return False, 0


class GlobalHotkeys(QObject):
    activated = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._ids: dict[int, str] = {}
        self._next_id = 0xD100
        self._filter: _Filter | None = None
        if sys.platform == "win32":
            self._filter = _Filter(self._dispatch)
            app = QCoreApplication.instance()
            if app is None:
                raise RuntimeError("Cần tạo QApplication trước GlobalHotkeys")
            app.installNativeEventFilter(self._filter)

    @property
    def supported(self) -> bool:
        return self._filter is not None

    def register(self, name: str, text: str) -> str | None:
        """Đăng ký phím tắt. Trả None nếu thành công, ngược lại là thông báo lỗi."""
        try:
            mods, vk = parse_hotkey(text)
        except ValueError as e:
            return str(e)
        if not self.supported:
            return "Phím tắt toàn cục chỉ có trên Windows"
        self.unregister(name)
        hk_id = self._next_id
        self._next_id += 1
        ok = ctypes.windll.user32.RegisterHotKey(None, hk_id, mods | MOD_NOREPEAT, vk)
        if not ok:
            return f"Không đăng ký được {text}: phím tắt đang bị ứng dụng khác dùng"
        self._ids[hk_id] = name
        return None

    def unregister(self, name: str) -> None:
        for hk_id, n in list(self._ids.items()):
            if n == name:
                if self.supported:
                    ctypes.windll.user32.UnregisterHotKey(None, hk_id)
                del self._ids[hk_id]

    def unregister_all(self) -> None:
        for name in set(self._ids.values()):
            self.unregister(name)

    def _dispatch(self, hk_id: int) -> None:
        name = self._ids.get(hk_id)
        if name is not None:
            self.activated.emit(name)


def send_hotkey(text: str) -> None:
    """Giả lập bấm phím tắt (dùng cho --self-test). Chỉ Windows."""
    if sys.platform != "win32":
        raise OSError("Chỉ chạy trên Windows")
    mods, vk = parse_hotkey(text)
    order = [(MOD_CONTROL, 0x11), (MOD_ALT, 0x12), (MOD_SHIFT, 0x10), (MOD_WIN, 0x5B)]
    keys = [code for bit, code in order if mods & bit] + [vk]
    user32 = ctypes.windll.user32
    keyup = 0x0002
    for code in keys:
        user32.keybd_event(code, 0, 0, 0)
    for code in reversed(keys):
        user32.keybd_event(code, 0, keyup, 0)
