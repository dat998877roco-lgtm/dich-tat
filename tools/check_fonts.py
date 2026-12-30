"""Phông trên máy này có tách được chữ đậm với chữ thường không (render/weight.py).

Vẽ vài nhãn menu bằng các phông hay gặp, nét thường và nét đậm, rồi chấm bằng đúng hàm của app.
Chạy vài giây, không mở cửa sổ, không dùng GPU, không ghi tệp nào.

Dùng (từ thư mục gốc của repo):
    python tools/check_fonts.py

Trên Windows để Qt dùng nền tảng mặc định: đặt QT_QPA_PLATFORM=offscreen thì Qt dựng chữ bằng bộ
phông khác với app đang chạy thật, số đo không còn đúng.
"""

from __future__ import annotations

import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from PySide6.QtCore import QPointF  # noqa: E402
from PySide6.QtGui import (  # noqa: E402
    QColor,
    QFont,
    QFontInfo,
    QFontMetricsF,
    QImage,
    QPainter,
)
from PySide6.QtWidgets import QApplication  # noqa: E402

from dichtat.core.models import Rect  # noqa: E402
from dichtat.render import weight  # noqa: E402
from dichtat.render.style import source_ink  # noqa: E402

WORDS = {
    "en": ["Start Game", "Quest Log", "Exchange rewards", "Inventory", "Options"],
    "ja": ["ゲーム開始", "設定", "装備変更", "報酬を受け取る", "アイテム"],
    "ko": ["게임 시작", "설정", "장비 변경", "보상 받기", "인벤토리"],
    "zh": ["开始游戏", "设置", "更换装备", "领取奖励", "背包"],
}
FONTS = {
    "en": ["Arial", "Segoe UI", "Tahoma", "Verdana", "Times New Roman"],
    "ja": ["Yu Gothic UI", "Meiryo", "Yu Gothic", "MS Gothic"],
    "ko": ["Malgun Gothic", "Gulim"],
    "zh": ["Microsoft YaHei UI", "SimHei"],
}
SIZES = (16, 24, 36)
NORMAL_MAX, BOLD_MIN = 0.3, 0.5  # số giữa cần đạt, chừa khoảng quanh ngưỡng BOLD_SCORE


def score(text: str, font: QFont) -> float | None:
    """Vẽ một nhãn rồi chấm: 0 như chữ thường, 1 như chữ đậm."""
    ink = QFontMetricsF(font).tightBoundingRect(text)
    w, h = int(ink.width()) + 40, int(ink.height()) + 40
    image = QImage(w, h, QImage.Format.Format_RGB32)
    image.fill(QColor(30, 34, 48))
    painter = QPainter(image)
    painter.setFont(font)
    painter.setPen(QColor(240, 240, 240))
    painter.drawText(QPointF(20 - ink.x(), 20 - ink.y()), text)
    painter.end()
    frame = np.frombuffer(image.constBits(), np.uint8).reshape(h, w, 4).copy()
    box = Rect(17, 17, w - 34, h - 34)
    return weight.bold_score(text, source_ink(frame, box, text))


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    app = QApplication.instance() or QApplication([])
    print("Mã đang đo:", weight.__file__, "| nền tảng Qt:", app.platformName())
    bad = 0
    for lang, words in WORDS.items():
        for family in FONTS[lang]:
            for bold in (False, True):
                font = QFont(family)
                font.setBold(bold)
                found = []
                for px in SIZES:
                    font.setPixelSize(px)
                    found += [score(text, font) for text in words]
                kind = "đậm   " if bold else "thường"
                name = f"{lang} {family} (Qt dùng: {QFontInfo(font).family()}) {kind}"
                scores = [s for s in found if s is not None]
                if not scores:
                    bad += 1
                    print(name, "LỆCH: không đo được")
                    continue
                mid = statistics.median(scores)
                ok = mid > BOLD_MIN if bold else mid < NORMAL_MAX
                bad += not ok
                over = sum(s > weight.BOLD_SCORE for s in scores)
                verdict = "đạt" if ok else "LỆCH"
                print(
                    f"{name} {verdict}: số giữa {mid:.2f}, coi là đậm {over}/{len(scores)}, "
                    f"không đo được {len(found) - len(scores)}"
                )
    print("Tất cả đạt" if not bad else f"{bad} dòng lệch")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
