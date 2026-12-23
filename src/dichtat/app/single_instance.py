"""Chỉ cho chạy một bản Dịch Tất mỗi tài khoản Windows.

Mở app lần hai (bấm lối tắt khi app đang nằm dưới khay) thì bản thứ hai báo cho bản đang
chạy hiện cửa sổ rồi tự thoát, thay vì mở thêm một bản giành phím tắt với bản cũ.
Dùng QLocalServer (named pipe trên Windows): không cần file khoá, app đổ ngang cũng không kẹt.
"""

from __future__ import annotations

import getpass
import hashlib
import logging
from collections.abc import Callable

from PySide6.QtCore import QObject
from PySide6.QtNetwork import QLocalServer, QLocalSocket

log = logging.getLogger(__name__)

_SHOW = b"show\n"
_ACK = b"ok\n"


def server_name(app_id: str = "DichTat") -> str:
    """Tên kênh riêng cho từng tài khoản: hai người dùng chung máy vẫn mở được mỗi người một bản."""
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - biến môi trường thiếu
        user = "user"
    digest = hashlib.sha1(user.encode("utf-8")).hexdigest()[:12]
    return f"{app_id}-{digest}"


def is_running(name: str | None = None, timeout_ms: int = 300) -> bool:
    """Có bản Dịch Tất khác đang chạy không (chỉ hỏi, không báo nó hiện cửa sổ)."""
    sock = QLocalSocket()
    sock.connectToServer(name or server_name())
    ok = sock.waitForConnected(timeout_ms)
    if ok:
        sock.disconnectFromServer()
    return ok


class SingleInstance(QObject):
    """`acquire()` trả về False nếu đã có bản khác chạy (bản đó đã được báo hiện cửa sổ)."""

    def __init__(self, on_show: Callable[[], None], name: str | None = None) -> None:
        super().__init__()
        self._name = name or server_name()
        self._on_show = on_show
        self._server: QLocalServer | None = None

    def acquire(self, timeout_ms: int = 500) -> bool:
        if self._notify_running(timeout_ms):
            log.info("Dịch Tất đang chạy: đã báo bản cũ hiện cửa sổ")
            return False
        server = QLocalServer(self)
        server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
        if not server.listen(self._name):
            # Kênh cũ còn sót (Linux/macOS khi app đổ ngang): xoá rồi thử lại một lần.
            QLocalServer.removeServer(self._name)
            if not server.listen(self._name):
                log.warning("Không mở được kênh một-bản: %s", server.errorString())
                return True  # không chặn người dùng mở app vì lỗi này
        server.newConnection.connect(self._on_connection)
        self._server = server
        return True

    def release(self) -> None:
        server, self._server = self._server, None
        if server is None:
            return
        for sock in server.findChildren(QLocalSocket):
            sock.abort()
            sock.deleteLater()
        server.close()
        server.deleteLater()

    def _notify_running(self, timeout_ms: int) -> bool:
        sock = QLocalSocket()
        sock.connectToServer(self._name)
        if not sock.waitForConnected(timeout_ms):
            return False
        sock.write(_SHOW)
        sock.flush()
        sock.waitForBytesWritten(timeout_ms)
        # Đợi bản đang chạy báo đã nhận rồi mới ngắt: ngắt ngay thì trên Windows lời nhắn có thể
        # mất cùng đường ống. Không nhận được thì vẫn coi là đã có bản chạy (không mở bản thứ hai).
        if not sock.waitForReadyRead(timeout_ms * 4):
            log.warning("Bản đang chạy không trả lời lời nhắn hiện cửa sổ")
        sock.disconnectFromServer()
        if sock.state() != QLocalSocket.LocalSocketState.UnconnectedState:
            sock.waitForDisconnected(timeout_ms)
        return True

    def _on_connection(self) -> None:
        server = self._server
        if server is None:
            return
        while server.hasPendingConnections():
            sock = server.nextPendingConnection()
            # Nối thẳng vào method (không dùng lambda giữ self): tránh vòng tham chiếu mà
            # bộ dọn rác Python có thể giải phóng trên luồng khác, làm Qt đổ.
            sock.readyRead.connect(self._on_ready_read)
            sock.disconnected.connect(self._on_disconnected)
            if sock.bytesAvailable():  # dữ liệu tới trước khi kịp nối readyRead
                self._read(sock)

    def _on_ready_read(self) -> None:
        sock = self.sender()
        if isinstance(sock, QLocalSocket):
            self._read(sock)

    def _on_disconnected(self) -> None:
        sock = self.sender()
        if isinstance(sock, QLocalSocket):
            if sock.bytesAvailable():  # đọc nốt phần còn lại trước khi xoá
                self._read(sock)
            sock.deleteLater()

    def _read(self, sock: QLocalSocket) -> None:
        data = bytes(sock.readAll())
        if _SHOW.strip() in data:
            if sock.state() == QLocalSocket.LocalSocketState.ConnectedState:
                sock.write(_ACK)
                sock.flush()
            self._on_show()
