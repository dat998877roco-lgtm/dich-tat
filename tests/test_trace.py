import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dichtat.app.trace import WindowTrace, compose_overlay  # noqa: E402
from dichtat.core.models import Rect, Segment, TextRegion, Translation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trace_records_and_report_measures_flicker(tmp_path):
    now = [10.0]
    trace = WindowTrace(tmp_path, clock=lambda: now[0])
    frame = np.zeros((90, 160, 4), dtype=np.uint8)
    origin = Rect(100, 50, 160, 90)
    region = TextRegion(1, Rect(110, 60, 50, 20), "Gold Pass")
    trace.scan(
        frame,
        origin,
        [Rect(0, 0, 160, 90)],
        [Segment(1, 1, "Gold Pass")],
        [],
        [region],
        {"ocr": 12.3},
        moved=False,
    )
    trace.translated(
        [Segment(1, 1, "Gold Pass")],
        [Translation(1, 1, "Vé vàng")],
        [Translation(1, 1, "Vé vàng")],
        850.0,
        cached=False,
    )
    paints = [
        [[10, 10, 50, 20, "Vé vàng"]],
        [[10, 10, 50, 20, "Vé vàng"]],  # không đổi: không ghi
        [[13, 10, 50, 20, "Vé vàng"]],  # xê dịch 3 px
        [],  # biến mất
        [[13, 10, 50, 20, "Vé vàng"]],  # hiện lại đúng chỗ: chớp
        [[13, 10, 50, 20, "Vé thường"]],  # đổi chữ tại chỗ
    ]
    written = 0
    for items in paints:
        now[0] += 0.5
        if trace.paint_changed(items):
            trace.paint(items, None)
            written += 1
    now[0] += 0.5
    trace.scan(frame, origin, [], [], [1], [], {}, moved=False)
    trace.close()
    assert written == 5
    assert (tmp_path / "f000001.jpg").exists()
    report = _tool("trace_report")
    rep = report.report(report.load(tmp_path))
    assert rep["model_calls"] == 1 and rep["results_used"] == 1
    assert rep["move"] == 1 and rep["blink"] == 1 and rep["text_swap"] == 1
    assert rep["regions_new"] == 1 and rep["regions_removed"] == 1


def test_compose_overlay_maps_logical_overlay_onto_physical_frame(qapp):
    from PySide6.QtGui import QColor, QImage

    from dichtat.render.screens import ScreenMap

    # Màn hình 125%: lớp phủ logic 800x480 = vật lý 1000x600; game ở (200, 100) vật lý
    screen = ScreenMap("s", Rect(0, 0, 800, 480), Rect(0, 0, 1000, 600), "name")
    overlay = QImage(1000, 600, QImage.Format.Format_ARGB32)  # grab ở tỉ lệ 1.25
    overlay.fill(QColor(0, 0, 0, 0))
    # khung đỏ ở toạ độ logic (200, 120)-(240, 140) = vật lý (250, 150)-(300, 175)
    for x in range(250, 300):
        for y in range(150, 175):
            overlay.setPixelColor(x, y, QColor(255, 0, 0))
    frame = np.full((200, 300, 4), 30, dtype=np.uint8)
    out = compose_overlay(frame, Rect(200, 100, 300, 200), overlay, screen, 800)
    assert out.shape == (200, 300, 4)
    b, g, r = out[60, 70, :3]  # vật lý (270, 160) trong khung game
    assert r > 200 and g < 60 and b < 60
    assert tuple(out[5, 5, :3]) == (30, 30, 30)
