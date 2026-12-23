"""Chuẩn bị đóng gói (PR-04): một bản duy nhất, chạy không có cửa sổ dòng lệnh, file bộ cài."""

import os
import re
import sys
import time
import tomllib
import uuid
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_version_matches_pyproject():
    from dichtat.version import __version__

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert meta["project"]["version"] == __version__


def test_installer_script():
    iss = (ROOT / "packaging" / "dichtat.iss").read_bytes()
    assert iss.startswith(b"\xef\xbb\xbf")  # UTF-8 có BOM: Inno Setup đọc đúng chữ có dấu
    text = iss.decode("utf-8-sig").replace("\r\n", "\n")  # git trên Windows đổi sang CRLF
    assert "PrivilegesRequired=lowest" in text  # không cần quyền admin
    m = re.search(r"^AppId=\{\{([0-9A-F-]+)\}$", text, re.M)  # "{{" là cách viết "{" trong Inno
    assert m and uuid.UUID(m.group(1))
    assert "{autopf}" in text and "OutputBaseFilename=DichTat-Setup-{#AppVersion}" in text
    assert ".dichtat" not in re.sub(r"^;.*$", "", text, flags=re.M)  # không xoá dữ liệu người dùng
    assert (ROOT / "packaging" / "dichtat.ico").stat().st_size > 1000
    assert 'MessagesFile: "Vietnamese.isl"' in text
    isl = (ROOT / "packaging" / "Vietnamese.isl").read_bytes()
    assert isl.startswith(b"\xef\xbb\xbf")  # không BOM thì Inno đọc theo cp1258, sai dấu
    isl_text = isl.decode("utf-8-sig")
    assert "SetupAppTitle=Cài đặt" in isl_text and "ButtonNext=" in isl_text


def test_build_script_is_ascii():
    ps1 = (ROOT / "tools" / "build_windows.ps1").read_bytes()
    ps1.decode("ascii")  # PowerShell 5.1 đọc sai UTF-8 không BOM
    assert b"packaging\\dichtat.spec" in ps1 and b"/DAppVersion=$Version" in ps1


def test_spec_names_both_executables():
    spec = (ROOT / "packaging" / "dichtat.spec").read_text(encoding="utf-8")
    compile(spec, "dichtat.spec", "exec")
    assert 'name="DichTat", console=False' in spec
    assert 'name="DichTat-kiemtra", console=True' in spec
    assert 'collect_data_files("rapidocr")' in spec
    assert 'collect_data_files("faster_whisper")' in spec
    assert '"pyaudiowpatch", "ctranslate2", "comtypes"' in spec


def test_ensure_std_streams_utf8(monkeypatch):
    import io

    from dichtat.app.snip_app import _ensure_std_streams

    raw = io.BytesIO()
    cp = io.TextIOWrapper(raw, encoding="cp1252")  # như khi chuyển hướng trên Windows
    monkeypatch.setattr(sys, "stdout", cp)
    _ensure_std_streams()
    print("Dịch Tất")
    cp.flush()
    assert raw.getvalue().decode("utf-8").strip() == "Dịch Tất"


def test_ensure_std_streams(monkeypatch):
    from dichtat.app.snip_app import _ensure_std_streams

    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    _ensure_std_streams()
    print("không lỗi khi không có cửa sổ dòng lệnh")
    assert sys.stdout is not None and sys.stderr is not None
    sys.stdout.close()
    sys.stderr.close()


pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


_SECOND_INSTANCE = """
import sys
from PySide6.QtCore import QCoreApplication
app = QCoreApplication([])
from dichtat.app.single_instance import SingleInstance
print("acquired" if SingleInstance(lambda: None, name=sys.argv[1]).acquire() else "running")
"""


def _run_second(qapp, name):
    """Mở "bản thứ hai" ở tiến trình riêng như thật, trong lúc bản này vẫn xử lý sự kiện."""
    import subprocess

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "QT_QPA_PLATFORM": "offscreen"}
    proc = subprocess.Popen(
        [sys.executable, "-c", _SECOND_INSTANCE, name],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    end = time.monotonic() + 30
    while proc.poll() is None and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
    out, err = proc.communicate(timeout=5)
    assert proc.returncode == 0, err
    for _ in range(50):  # lời nhắn tới trước, tín hiệu xử lý ngay sau
        qapp.processEvents()
    return out.strip()


def test_single_instance(qapp):
    from PySide6.QtCore import QEvent

    from dichtat.app.single_instance import SingleInstance, server_name

    assert server_name().startswith("DichTat-")
    name = f"DichTatTest-{uuid.uuid4().hex[:8]}"
    shown = []
    first = SingleInstance(lambda: shown.append(1), name=name)
    try:
        assert first.acquire()
        assert _run_second(qapp, name) == "running"  # đã có bản chạy: bản thứ hai thoát
        assert shown == [1]  # bản cũ được báo hiện cửa sổ
    finally:
        first.release()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
    assert _run_second(qapp, name) == "acquired"  # bản cũ tắt: mở lại được
    first.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def test_app_icon_sizes(qapp):
    from dichtat.app.tray import app_icon

    icon = app_icon((16, 256))
    assert sorted(s.width() for s in icon.availableSizes()) == [16, 256]


def test_is_running(qapp):
    from PySide6.QtCore import QEvent

    from dichtat.app.single_instance import SingleInstance, is_running

    name = f"DichTatTest-{uuid.uuid4().hex[:8]}"
    assert not is_running(name)
    inst = SingleInstance(lambda: None, name=name)
    assert inst.acquire() and is_running(name)
    inst.release()
    inst.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
