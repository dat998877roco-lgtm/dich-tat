"""Nghe giọng bằng Live Captions có sẵn của Windows 11 (Win+Ctrl+L).

Live Captions tự nhận giọng từ loa mặc định, chạy trên máy, không gửi âm thanh lên mạng, hỗ trợ
tiếng Anh, Nhật, Hàn, Trung... App chỉ đọc chữ trong cửa sổ Live Captions qua UI Automation rồi
tách thành từng câu để dịch. Ưu điểm so với Whisper: gần như không tốn CPU, không phải tải model,
chữ ra nhanh hơn. Cần bật Live Captions một lần để đồng ý và tải gói ngôn ngữ.

Cách đọc cửa sổ (tên lớp "LiveCaptionsDesktopWindow", ô chữ có AutomationId
"CaptionsTextBlock", thu nhỏ và ẩn khỏi thanh tác vụ) học theo LiveCaptions-Translator
(github.com/SakiRinn/LiveCaptions-Translator, giấy phép Apache-2.0, C#). Code ở đây viết lại
bằng Python, cách tách câu đơn giản hoá cho phụ đề.
"""

from __future__ import annotations

import difflib
import logging
import os
import re
import subprocess
import sys
import time
from collections import deque

from dichtat.engines.stt.base import normalize

log = logging.getLogger(__name__)

EOS = ".!?。！？"
_SENTENCE = re.compile(r"[^.!?。！？]+[.!?。！？]+[\"'”’」』)]*")
_CJK = r"\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uff00-\uffef"
_CJK_GAP = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")


def clean_caption_text(text: str) -> str:
    """Live Captions xuống dòng giữa câu (nhất là tiếng Nhật): nối lại, bỏ khoảng trắng thừa."""
    t = re.sub(r"\s+", " ", text.replace("\r", " ").replace("\n", " ")).strip()
    t = _CJK_GAP.sub("", t)  # chữ Nhật/Trung/Hàn không cần khoảng trắng do xuống dòng
    return re.sub(r"\s+([.!?,])", r"\1", t)


class CaptionSentenceTracker:
    """Nhận toàn bộ chữ đang hiện trong Live Captions mỗi lần đọc, trả về câu mới hoàn chỉnh.

    - Chữ trong Live Captions cuộn dần, câu cuối thường đang nói dở và còn bị sửa lại.
    - Câu có dấu kết thúc: phát ra khi đã có câu khác sau nó, hoặc đứng yên `stable_s`.
    - Câu nói dở không có dấu: đứng yên `idle_s` (người nói ngừng) thì phát ra luôn; khi câu đó
      nói tiếp, chỉ phát phần mới.
    - Lần đọc đầu tiên: bỏ qua chữ cũ có sẵn (nói trước khi bật).
    - So câu mới với các câu đã phát gần đây (giống >= `similar` thì bỏ) để không dịch lặp khi
      Live Captions sửa vài chữ.
    """

    def __init__(
        self,
        stable_s: float = 0.6,
        idle_s: float = 1.5,
        min_chars: int = 2,
        similar: float = 0.8,
        memory: int = 12,
    ) -> None:
        self._stable_s = stable_s
        self._idle_s = idle_s
        self._min_chars = min_chars
        self._similar = similar
        self._recent: deque[str] = deque(maxlen=memory)  # câu đã phát (đã chuẩn hoá)
        self._first = True
        self._last_key = ""
        self._key_since = 0.0
        self._partial = ""  # câu dở đã phát vì người nói ngừng (nguyên văn)

    def _seen(self, norm: str) -> bool:
        return any(
            norm == r or difflib.SequenceMatcher(None, norm, r).ratio() >= self._similar
            for r in self._recent
        )

    def _long_enough(self, text: str) -> bool:
        return len(normalize(text).replace(" ", "")) >= self._min_chars

    def _emit(self, text: str, out: list[str]) -> bool:
        text = text.strip()
        if self._partial and text.startswith(self._partial):
            # Câu này đã phát một phần lúc người nói ngừng: chỉ dịch phần nói tiếp.
            rest = text[len(self._partial) :].strip(" ,、，")
            self._recent.append(normalize(text))
            self._partial = ""
            if self._long_enough(rest):
                out.append(rest)
                return True
            return False
        norm = normalize(text)
        if not self._long_enough(text) or self._seen(norm):
            return False
        self._recent.append(norm)
        out.append(text)
        return True

    def feed(self, raw: str, now: float) -> list[str]:
        text = clean_caption_text(raw)
        matches = list(_SENTENCE.finditer(text))
        complete = [m.group().strip() for m in matches]
        tail = text[matches[-1].end() :].strip() if matches else text
        out: list[str] = []
        if self._first:  # chữ có sẵn từ trước khi bật: không dịch
            self._first = False
            self._recent.extend(normalize(c) for c in complete)
            if tail:
                self._recent.append(normalize(tail))
            self._last_key, self._key_since = text, now
            return out
        key = text
        if key != self._last_key:
            self._last_key, self._key_since = key, now
        steady = now - self._key_since
        for c in complete[:-1]:  # đã có câu sau: chắc chắn xong
            self._emit(c, out)
        if complete and (tail or steady >= self._stable_s):
            self._emit(complete[-1], out)
        if tail and steady >= self._idle_s and tail != self._partial:
            if self._emit(tail, out):
                self._partial = tail
        return out


# ----------------------------------------------------------------- đọc cửa sổ Live Captions

WINDOW_CLASS = "LiveCaptionsDesktopWindow"
TEXT_ID = "CaptionsTextBlock"
CONSENT_HINT = (
    "Chưa đọc được chữ của Live Captions. Bấm Win+Ctrl+L để mở Live Captions một lần, "
    "đồng ý và tải gói ngôn ngữ, rồi bật lại."
)


def live_captions_exe() -> str:
    root = os.environ.get("SystemRoot", r"C:\Windows")
    return os.path.join(root, "System32", "LiveCaptions.exe")


def is_available() -> bool:
    return sys.platform == "win32" and os.path.exists(live_captions_exe())


RPC_E_CHANGED_MODE = -2147417850  # 0x80010106: luồng đã khởi tạo COM theo kiểu khác


def prepare_com() -> None:
    """Gọi ở luồng giao diện trước khi đọc Live Captions ở luồng nền.

    `import comtypes` tự khởi tạo COM ở luồng import và đăng ký atexit gỡ COM ở luồng chính.
    Laptop 23/12: import lần đầu trong luồng nền làm (1) luồng đó bị khởi tạo STA nên đổi sang MTA
    bị từ chối, (2) lúc thoát app gỡ COM lệch ở luồng chính, app chết với 0xC0000005. Import ở
    luồng chính (Qt đã khởi tạo OLE STA ở đây, comtypes chỉ cộng thêm một lần) thì cân bằng.
    Sinh luôn module UI Automation (comtypes.gen) ở đây cho luồng nền khỏi phải ghi file.
    """
    if sys.platform != "win32":
        return
    import comtypes
    import comtypes.client

    comtypes.client.GetModule("UIAutomationCore.dll")


class LiveCaptionsReader:
    """Mở (nếu chưa mở) và đọc chữ cửa sổ Live Captions. Gọi mọi hàm trên cùng một luồng."""

    name = "Live Captions"

    def __init__(self, hide: bool = True, timeout_s: float = 20.0) -> None:
        self._hide = hide
        self._timeout = timeout_s
        self._proc: subprocess.Popen | None = None
        self._hwnd = 0
        self._uia = None
        self._window = None
        self._text = None
        self._saved_exstyle: int | None = None
        self._com = False

    def start(self) -> None:
        if not is_available():
            raise RuntimeError(
                "Máy này không có Live Captions (cần Windows 11 22H2 trở lên). "
                "Đổi cách nghe sang Whisper trong Cài đặt."
            )
        import ctypes

        import comtypes
        import comtypes.client

        try:
            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            self._com = True
        except OSError as e:
            if getattr(e, "winerror", None) != RPC_E_CHANGED_MODE:
                raise
            # Luồng này đã có COM kiểu STA: gọi UI Automation đồng bộ vẫn được, không gỡ COM.
            log.info("COM của luồng đọc Live Captions đã khởi tạo sẵn (STA)")
        comtypes.client.GetModule("UIAutomationCore.dll")
        from comtypes.gen.UIAutomationClient import CUIAutomation, IUIAutomation

        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(WINDOW_CLASS, None)
        if not hwnd:
            log.info("Mở Live Captions")
            self._proc = subprocess.Popen([live_captions_exe()])
            deadline = time.monotonic() + self._timeout
            while not hwnd and time.monotonic() < deadline:
                time.sleep(0.2)
                hwnd = user32.FindWindowW(WINDOW_CLASS, None)
            if not hwnd:
                raise RuntimeError("Không mở được Live Captions của Windows")
        self._hwnd = int(hwnd)
        self._uia = comtypes.client.CreateObject(CUIAutomation, interface=IUIAutomation)
        self._window = self._uia.ElementFromHandle(self._hwnd)
        deadline = time.monotonic() + self._timeout
        while self._text is None:
            self._text = self._find_text()
            if self._text is None:
                if time.monotonic() > deadline:
                    raise RuntimeError(CONSENT_HINT)
                time.sleep(0.3)
        if self._hide:
            self._hide_window()

    def _find_text(self):  # noqa: ANN202
        from comtypes.gen.UIAutomationClient import UIA_AutomationIdPropertyId

        cond = self._uia.CreatePropertyCondition(UIA_AutomationIdPropertyId, TEXT_ID)
        try:
            el = self._window.FindFirst(4, cond)  # 4 = TreeScope_Descendants
        except Exception:  # noqa: BLE001 - COMError khi cửa sổ đang dựng
            return None
        return el if el else None

    def _hide_window(self) -> None:
        import ctypes

        user32 = ctypes.windll.user32
        gwl_exstyle, ws_ex_toolwindow, sw_minimize = -20, 0x80, 6
        self._saved_exstyle = user32.GetWindowLongW(self._hwnd, gwl_exstyle)
        user32.ShowWindow(self._hwnd, sw_minimize)
        user32.SetWindowLongW(self._hwnd, gwl_exstyle, self._saved_exstyle | ws_ex_toolwindow)

    def read(self) -> str:
        """Toàn bộ chữ đang hiện. Lỗi nếu Live Captions đã bị đóng."""
        import ctypes

        if not ctypes.windll.user32.IsWindow(self._hwnd):
            raise RuntimeError("Live Captions đã bị đóng")
        try:
            return str(self._text.CurrentName or "")
        except Exception:  # noqa: BLE001 - ô chữ được dựng lại: tìm lại một lần
            self._text = self._find_text()
            if self._text is None:
                return ""
            return str(self._text.CurrentName or "")

    def stop(self) -> None:
        import ctypes

        user32 = ctypes.windll.user32 if sys.platform == "win32" else None
        try:
            if self._proc is not None:
                # App tự mở thì tự đóng.
                if self._hwnd and user32 is not None:
                    user32.PostMessageW(self._hwnd, 0x0010, 0, 0)  # WM_CLOSE
                try:
                    self._proc.wait(3)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
            elif self._saved_exstyle is not None and user32 is not None:
                # Người dùng đã mở sẵn: trả lại cửa sổ như cũ.
                user32.SetWindowLongW(self._hwnd, -20, self._saved_exstyle)
                user32.ShowWindow(self._hwnd, 9)  # SW_RESTORE
        except Exception:  # noqa: BLE001
            log.exception("Lỗi khi tắt Live Captions")
        finally:
            self._text = self._window = self._uia = None
            self._proc = None
            if self._com:
                import comtypes

                comtypes.CoUninitialize()
                self._com = False
