"""Hàm Win32 qua ctypes: DPI, liệt kê cửa sổ, vị trí cửa sổ, loại overlay khỏi ảnh chụp.

Đã chạy trên Windows 11 (21/12/2026): liệt kê cửa sổ, vị trí cửa sổ,
exclude_from_capture (SP-04 đạt).
Import an toàn trên nền tảng khác: các hàm sẽ báo lỗi rõ ràng khi gọi ngoài Windows.
"""

from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes
from dataclasses import dataclass

from dichtat.core.models import Rect

IS_WINDOWS = sys.platform == "win32"

# https://learn.microsoft.com/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity
WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
# DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
_DPI_PER_MONITOR_V2 = -4
# DWMWA_EXTENDED_FRAME_BOUNDS: khung cửa sổ thật, không tính viền bóng
_DWMWA_EXTENDED_FRAME_BOUNDS = 9


def _require_windows() -> None:
    if not IS_WINDOWS:
        raise OSError("Chức năng này chỉ chạy trên Windows")


@dataclass(frozen=True, slots=True)
class MonitorInfo:
    name: str  # ví dụ \\.\DISPLAY1, trùng QScreen.name() trên Windows
    rect: Rect  # pixel vật lý
    primary: bool


@dataclass(frozen=True, slots=True)
class WindowInfo:
    hwnd: int
    title: str
    rect: Rect


def enable_per_monitor_dpi() -> bool:
    """Gọi càng sớm càng tốt, trước khi tạo cửa sổ Qt. Trả về True nếu thành công."""
    _require_windows()
    user32 = ctypes.windll.user32
    try:
        return bool(user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(_DPI_PER_MONITOR_V2)))
    except AttributeError:
        return False


def window_rect(hwnd: int) -> Rect:
    """Vị trí cửa sổ trên màn hình theo pixel vật lý."""
    _require_windows()
    rect = wintypes.RECT()
    hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd),
        wintypes.DWORD(_DWMWA_EXTENDED_FRAME_BOUNDS),
        ctypes.byref(rect),
        ctypes.sizeof(rect),
    )
    if hr != 0 and not ctypes.windll.user32.GetWindowRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
        raise OSError(f"Không lấy được vị trí cửa sổ hwnd={hwnd}")
    return Rect(rect.left, rect.top, max(0, rect.right - rect.left), max(0, rect.bottom - rect.top))


def list_windows() -> list[WindowInfo]:
    """Cửa sổ đang hiện, có tiêu đề, không thu nhỏ. Dùng cho ô chọn cửa sổ game."""
    _require_windows()
    user32 = ctypes.windll.user32
    found: list[WindowInfo] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(hwnd, _lparam):  # noqa: ANN001
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length == 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        try:
            rect = window_rect(int(hwnd))
        except OSError:
            return True
        if rect.w > 0 and rect.h > 0:
            found.append(WindowInfo(int(hwnd), buf.value, rect))
        return True

    user32.EnumWindows(_cb, 0)
    return found


def exclude_from_capture(hwnd: int) -> bool:
    """Không cho cửa sổ (overlay) xuất hiện trong ảnh chụp màn hình.

    Cần Windows 10 bản 2004 trở lên; bản cũ hơn Windows xử lý như WDA_MONITOR.
    Trả về False nếu API báo lỗi.
    """
    _require_windows()
    user32 = ctypes.windll.user32
    return bool(user32.SetWindowDisplayAffinity(wintypes.HWND(hwnd), WDA_EXCLUDEFROMCAPTURE))


class _MONITORINFOEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.DWORD),
        ("rcMonitor", wintypes.RECT),
        ("rcWork", wintypes.RECT),
        ("dwFlags", wintypes.DWORD),
        ("szDevice", wintypes.WCHAR * 32),
    ]


_MONITORINFOF_PRIMARY = 0x1


def list_monitors() -> list[MonitorInfo]:
    """Các màn hình theo pixel vật lý (process phải DPI-aware, Qt 6 đã bật sẵn)."""
    _require_windows()
    user32 = ctypes.windll.user32
    found: list[MonitorInfo] = []

    @ctypes.WINFUNCTYPE(
        wintypes.BOOL, wintypes.HANDLE, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
    )
    def _cb(hmon, _hdc, _rect, _lparam):  # noqa: ANN001
        info = _MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(info)
        if user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            found.append(
                MonitorInfo(
                    name=info.szDevice,
                    rect=Rect(r.left, r.top, r.right - r.left, r.bottom - r.top),
                    primary=bool(info.dwFlags & _MONITORINFOF_PRIMARY),
                )
            )
        return True

    user32.EnumDisplayMonitors(None, None, _cb, 0)
    return found


# ----- cửa sổ game cho chế độ dịch cả cửa sổ -----

_GA_ROOT = 2


def _user32():  # noqa: ANN202
    """user32 với kiểu trả về đúng cho HWND (mặc định ctypes cắt còn 32 bit)."""
    _require_windows()
    user32 = ctypes.windll.user32
    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.GetForegroundWindow.argtypes = []
    user32.GetAncestor.restype = wintypes.HWND
    user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
    return user32


def foreground_window() -> int:
    """Cửa sổ gốc (top-level) đang được chọn. 0 nếu không có."""
    user32 = _user32()
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return 0
    root = user32.GetAncestor(hwnd, _GA_ROOT)
    return int(root or hwnd)


def idle_seconds() -> float:
    """Bao lâu chưa ai chạm chuột hay bàn phím."""
    _require_windows()

    class LastInput(ctypes.Structure):
        _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

    last = LastInput(ctypes.sizeof(LastInput), 0)
    if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last)):
        return 0.0
    # Hai đồng hồ 32 bit quay về 0 sau 49 ngày: trừ rồi cắt 32 bit thì vẫn đúng.
    return ((ctypes.windll.kernel32.GetTickCount() - last.dwTime) & 0xFFFFFFFF) / 1000


def fullscreen_app() -> bool:
    """Cửa sổ đang dùng phủ kín một màn hình: game hay phim. Không tính màn hình nền."""
    hwnd = foreground_window()
    if not hwnd or window_class(hwnd) in ("Progman", "WorkerW"):
        return False
    r = window_rect(hwnd)
    return any(
        r.x <= m.rect.x
        and r.y <= m.rect.y
        and r.x + r.w >= m.rect.x + m.rect.w
        and r.y + r.h >= m.rect.y + m.rect.h
        for m in list_monitors()
    )


def window_at(x: int, y: int) -> int:
    """Cửa sổ gốc nằm trên cùng tại điểm (x, y) pixel vật lý. 0 nếu không có."""
    user32 = _user32()
    user32.WindowFromPoint.restype = wintypes.HWND
    user32.WindowFromPoint.argtypes = [wintypes.POINT]
    hwnd = user32.WindowFromPoint(wintypes.POINT(int(x), int(y)))
    if not hwnd:
        return 0
    root = user32.GetAncestor(hwnd, _GA_ROOT)
    return int(root or hwnd)


_HWND_TOPMOST = -1
_SWP_NOSIZE_NOMOVE_NOACTIVATE = 0x0001 | 0x0002 | 0x0010


def bring_to_top(hwnd: int) -> bool:
    """Đưa cửa sổ lên trên cùng (topmost), không lấy focus."""
    user32 = _user32()
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    return bool(
        user32.SetWindowPos(
            wintypes.HWND(hwnd),
            wintypes.HWND(_HWND_TOPMOST),
            0,
            0,
            0,
            0,
            _SWP_NOSIZE_NOMOVE_NOACTIVATE,
        )
    )


def is_window(hwnd: int) -> bool:
    return bool(_user32().IsWindow(wintypes.HWND(hwnd)))


def is_minimized(hwnd: int) -> bool:
    return bool(_user32().IsIconic(wintypes.HWND(hwnd)))


def window_title(hwnd: int) -> str:
    user32 = _user32()
    length = user32.GetWindowTextLengthW(wintypes.HWND(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(wintypes.HWND(hwnd), buf, length + 1)
    return buf.value


def window_class(hwnd: int) -> str:
    """Tên lớp cửa sổ (vd. "Shell_TrayWnd" là thanh tác vụ). Chuỗi rỗng nếu không đọc được."""
    buf = ctypes.create_unicode_buffer(256)
    n = _user32().GetClassNameW(wintypes.HWND(hwnd), buf, 256)
    return buf.value if n > 0 else ""


def window_pid(hwnd: int) -> int:
    pid = wintypes.DWORD(0)
    _user32().GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
    return int(pid.value)


_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def process_exe_name(pid: int) -> str:
    """Tên file .exe của tiến trình (chữ thường, không có thư mục). '' nếu không đọc được.

    Dùng quyền đọc tối thiểu nên đọc được cả game chạy bằng quyền admin.
    """
    _require_windows()
    if pid <= 0:
        return ""
    kernel32 = ctypes.windll.kernel32
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buf = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return ""
        return buf.value.replace("/", "\\").rsplit("\\", 1)[-1].lower()
    finally:
        kernel32.CloseHandle(handle)


_UWP_HOST = "applicationframehost.exe"


class _ProcessEntry(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("cntUsage", wintypes.DWORD),
        ("th32ProcessID", wintypes.DWORD),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", wintypes.DWORD),
        ("cntThreads", wintypes.DWORD),
        ("th32ParentProcessID", wintypes.DWORD),
        ("pcPriClassBase", wintypes.LONG),
        ("dwFlags", wintypes.DWORD),
        ("szExeFile", wintypes.WCHAR * 260),
    ]


def process_running(exe: str) -> bool:
    """Có tiến trình nào tên `exe` đang chạy không. Lỗi khi hỏi thì coi như có."""
    _require_windows()
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    kernel32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    kernel32.Process32FirstW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
    kernel32.Process32NextW.argtypes = [wintypes.HANDLE, ctypes.POINTER(_ProcessEntry)]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    snapshot = kernel32.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
    if snapshot in (None, ctypes.c_void_p(-1).value):
        return True
    try:
        entry = _ProcessEntry(dwSize=ctypes.sizeof(_ProcessEntry))
        more = kernel32.Process32FirstW(snapshot, ctypes.byref(entry))
        while more:
            if entry.szExeFile.lower() == exe.lower():
                return True
            more = kernel32.Process32NextW(snapshot, ctypes.byref(entry))
        return False
    finally:
        kernel32.CloseHandle(snapshot)


def window_exe_name(hwnd: int) -> str:
    """Tên file .exe của chương trình sở hữu cửa sổ, vd 'genshinimpact.exe'.

    App/game tải từ Microsoft Store chạy trong khung của applicationframehost.exe: khi đó lấy
    tên file của cửa sổ con thuộc tiến trình khác (chính là app/game).
    """
    host_pid = window_pid(hwnd)
    exe = process_exe_name(host_pid)
    if exe != _UWP_HOST:
        return exe
    user32 = _user32()
    found: list[str] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(child, _lparam):  # noqa: ANN001
        pid = window_pid(int(child))
        if pid and pid != host_pid:
            name = process_exe_name(pid)
            if name:
                found.append(name)
                return False  # dừng duyệt
        return True

    user32.EnumChildWindows(wintypes.HWND(hwnd), _cb, 0)
    return found[0] if found else exe


_GWL_EXSTYLE = -20
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_LAYERED = 0x00080000
_LWA_ALPHA = 0x2
# DWMWA_CLOAKED: cửa sổ "ẩn" kiểu UWP (desktop ảo khác, app nền) dù IsWindowVisible vẫn True
_DWMWA_CLOAKED = 14


def _ex_style(user32, hwnd) -> int:  # noqa: ANN001
    get = getattr(user32, "GetWindowLongPtrW", None) or user32.GetWindowLongW
    get.restype = ctypes.c_ssize_t
    get.argtypes = [wintypes.HWND, ctypes.c_int]
    return int(get(hwnd, _GWL_EXSTYLE)) & 0xFFFFFFFF


def _cloaked(hwnd) -> bool:  # noqa: ANN001
    value = wintypes.DWORD(0)
    hr = ctypes.windll.dwmapi.DwmGetWindowAttribute(
        hwnd, wintypes.DWORD(_DWMWA_CLOAKED), ctypes.byref(value), ctypes.sizeof(value)
    )
    return hr == 0 and value.value != 0


def _see_through(user32, hwnd, ex_style: int) -> bool:  # noqa: ANN001
    """Cửa sổ trong suốt bấm xuyên qua được (lớp phủ FPS, overlay của card màn hình...) hoặc
    đặt độ mờ 0: không che thứ bên dưới."""
    if ex_style & _WS_EX_TRANSPARENT:
        return True
    if ex_style & _WS_EX_LAYERED:
        key, alpha, flags = wintypes.DWORD(0), ctypes.c_ubyte(255), wintypes.DWORD(0)
        user32.GetLayeredWindowAttributes.argtypes = [
            wintypes.HWND,
            ctypes.POINTER(wintypes.DWORD),
            ctypes.POINTER(ctypes.c_ubyte),
            ctypes.POINTER(wintypes.DWORD),
        ]
        ok = user32.GetLayeredWindowAttributes(
            hwnd, ctypes.byref(key), ctypes.byref(alpha), ctypes.byref(flags)
        )
        if ok and flags.value & _LWA_ALPHA and alpha.value == 0:
            return True
    return False


def windows_above(hwnd: int, limit: int = 512) -> list[tuple[int, Rect]]:
    """Cửa sổ gốc đang thật sự hiện trên màn hình và nằm trên `hwnd` (theo thứ tự chồng),
    kèm vị trí theo pixel vật lý. Dùng để biết phần nào của cửa sổ game đang bị che.

    EnumWindows duyệt từ trên xuống: dừng khi gặp `hwnd`. Bỏ cửa sổ ẩn, thu nhỏ, bị "cloak",
    trong suốt bấm xuyên qua.
    """
    user32 = _user32()
    found: list[tuple[int, Rect]] = []
    reached = [False]

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(h, _lparam):  # noqa: ANN001
        if int(h or 0) == hwnd:
            reached[0] = True
            return False
        if len(found) >= limit:
            return False
        if not user32.IsWindowVisible(h) or user32.IsIconic(h) or _cloaked(h):
            return True
        if _see_through(user32, h, _ex_style(user32, h)):
            return True
        try:
            rect = window_rect(int(h))
        except OSError:
            return True
        if rect.w > 0 and rect.h > 0:
            found.append((int(h), rect))
        return True

    user32.EnumWindows(_cb, 0)
    return found if reached[0] else []


# Lớp cửa sổ con chứa nội dung trang của trình duyệt nhân Chromium (Chrome, Edge, Cốc Cốc...).
_CHROMIUM_CONTENT_CLASS = "Chrome_RenderWidgetHostHWND"


def browser_content_rect(hwnd: int) -> Rect | None:
    """Vùng hiện trang web trong cửa sổ trình duyệt nhân Chromium (bỏ thanh địa chỉ, tên thẻ,
    thanh dấu trang), theo pixel vật lý. None nếu không tìm thấy (Firefox, trình duyệt khác)."""
    user32 = _user32()
    found: list[Rect] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _cb(child, _lparam):  # noqa: ANN001
        if window_class(int(child)) == _CHROMIUM_CONTENT_CLASS and user32.IsWindowVisible(child):
            r = wintypes.RECT()
            if (
                user32.GetWindowRect(child, ctypes.byref(r))
                and r.right > r.left
                and r.bottom > r.top
            ):
                found.append(Rect(r.left, r.top, r.right - r.left, r.bottom - r.top))
        return True

    user32.EnumChildWindows(wintypes.HWND(hwnd), _cb, 0)
    return max(found, key=lambda r: r.w * r.h) if found else None


def client_rect(hwnd: int) -> Rect:
    """Vùng nội dung của cửa sổ (bỏ thanh tiêu đề, viền) theo pixel vật lý trên màn hình."""
    user32 = _user32()
    rect = wintypes.RECT()
    if not user32.GetClientRect(wintypes.HWND(hwnd), ctypes.byref(rect)):
        raise OSError(f"Không lấy được vùng nội dung cửa sổ hwnd={hwnd}")
    origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(wintypes.HWND(hwnd), ctypes.byref(origin)):
        raise OSError(f"Không đổi được toạ độ cửa sổ hwnd={hwnd}")
    return Rect(origin.x, origin.y, max(0, rect.right - rect.left), max(0, rect.bottom - rect.top))
