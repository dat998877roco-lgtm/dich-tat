"""Phiên bản app. Sửa cùng lúc với version trong pyproject.toml."""

from __future__ import annotations

import sys
from pathlib import Path

__version__ = "0.2.0"


def build_commit() -> str | None:
    """Mã commit của bản đang chạy (7 ký tự), để nhật ký app cho biết đúng bản nào đã cài.

    Bản đóng gói: tools/build_windows.ps1 ghi dichtat/_build.py lúc dựng (không đưa lên git).
    Chạy từ mã nguồn: đọc thẳng thư mục .git cạnh src (không gọi lệnh git), vì _build.py còn lại
    sau lần dựng trước có thể đã cũ. Không biết thì None."""
    if not getattr(sys, "frozen", False):
        commit = _git_commit(Path(__file__).resolve().parents[2] / ".git")
        if commit:
            return commit
    try:
        from dichtat import _build  # type: ignore[attr-defined]  # noqa: PLC0415
    except ImportError:
        return None
    return getattr(_build, "COMMIT", None) or None


def _git_commit(git: Path) -> str | None:
    """Commit HEAD đọc từ thư mục .git: HEAD trỏ thẳng commit, hoặc trỏ nhánh (refs/... hay
    packed-refs)."""
    try:
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head[:7] or None
        ref = head[5:]
        ref_file = git / ref
        if ref_file.is_file():
            return ref_file.read_text(encoding="utf-8").strip()[:7] or None
        for line in (git / "packed-refs").read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1] == ref:
                return parts[0][:7]
    except OSError:
        return None
    return None


def version_text() -> str:
    """'0.2.0 (abb1da5)', hoặc chỉ số phiên bản khi không biết commit."""
    commit = build_commit()
    return f"{__version__} ({commit})" if commit else __version__
