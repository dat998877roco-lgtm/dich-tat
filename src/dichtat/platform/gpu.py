"""Card đồ hoạ NVIDIA có đang bận không, hỏi qua nvidia-smi (cài kèm driver)."""

from __future__ import annotations

import subprocess
import time

SETTLE_S = 3.0  # Ollama vừa trả bộ nhớ: chờ driver thu hồi xong
MAX_LOAD = 15  # phần trăm
MAX_USED_MB = 1000  # màn hình và trình duyệt dùng vài trăm MB, game 3D dùng nhiều hơn


def read_usage(text: str) -> tuple[int, int] | None:
    """Card bận nhất trong các dòng "phần trăm, MB"."""
    try:
        rows = [[int(x) for x in line.split(",")] for line in text.splitlines() if line.strip()]
        return (max(r[0] for r in rows), max(r[1] for r in rows)) if rows else None
    except (ValueError, IndexError):
        return None


def is_free(settle_s: float = SETTLE_S) -> bool:
    """False cả khi không hỏi được: thà không chạy việc nền còn hơn chạy cạnh game."""
    time.sleep(settle_s)
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return False
    usage = read_usage(out.stdout) if out.returncode == 0 else None
    return usage is not None and usage[0] <= MAX_LOAD and usage[1] <= MAX_USED_MB
