"""Mô phỏng menu game kiểu Master Duel có đáp án đúng: chữ cũ nằm lại, chữ dịch chớp, độ trễ.

Vết game thật (laptop) không có đáp án: không biết chữ nào thật sự còn trên màn hình. Bộ này tự
vẽ cảnh nên biết từng khung chữ nào đang hiện, mờ bao nhiêu, bị cái gì che. Chạy lại qua đúng
WindowScanner/ScreenPipeline/RegionTracker của app với OCR thật (RapidOCR trên máy chủ, Windows OCR
trên laptop) và bộ dịch giả có độ trễ, đồng hồ giả theo khung hình nên kết quả lặp lại được.

Cảnh "menu" (64 s, 4 khung/giây, 1600x900): nền động (vệt sáng trôi, hạt lấp lánh, ô tranh đổi
màu), nút vàng có vệt sáng quét, nút đổi màu khi rê chuột, dòng "Tap to continue" nhấp nháy, bảng
phụ trượt vào/ra và cuộn danh sách, hộp thoại làm tối nền, thông báo trượt xuống, mờ dần sang cảnh
khác, hoà cảnh, chữ đổi tại chỗ. Cảnh "tabs" (44 s): đổi tab danh sách (tức thì, hoà mờ), hội
thoại hiện dần từng chữ, bảng lá bài trong mờ 90% trượt vào đè lên danh sách.

Dùng:
    python tools/game_sim.py make --out <thư mục> [--seed 3]
        [--scene menu|tabs|play|captions|scroll]
    python tools/game_sim.py run <thư mục> [--ocr rapid] [--ocr-s 0.3] [--latency 1.5]
        [--gate 4] [--json kết_quả.json] [--debug]

Số đo (thứ người chơi thấy, so với đáp án):
- kẹt: khung chữ dịch nằm ở chỗ không còn chữ gốc của nó (chữ đã mất, bị che, đã trượt đi),
- chớp: chữ gốc vẫn hiện, đứng yên, đã có bản dịch, bản dịch biến mất rồi hiện lại,
- mất hẳn: như chớp nhưng không hiện lại trong lúc chữ gốc còn (ít nhất 1 s),
- độ trễ: từ lúc chữ hiện rõ tới lúc có bản dịch; xê dịch; đổi chữ tại chỗ khi chữ gốc không đổi.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from dichtat.core.models import Translation  # noqa: E402

W, H = 1600, 900
FPS = 4
DURATION = 64.0  # cảnh "menu"
T0 = 100.0  # giờ của khung đầu trong vết (như vết thật)
ORIGIN = (151, 66, W, H)
PRESENT = 0.25  # độ rõ tối thiểu để coi là chữ còn trên màn hình
PULSE_LOW = 0.4  # chữ nhấp nháy mờ nhất còn chừng này phần độ rõ lúc sáng nhất
FOLLOW_S = 1.0  # chữ đang di chuyển, hoặc vừa dừng chưa tới chừng này giây
CLEAR = 0.7  # độ rõ để coi là chữ hiện rõ (phải có bản dịch, không được chớp)
STALE_MIN_S = 0.5  # kẹt ngắn hơn chừng này (chuyển động, một lượt quét) không tính

PHASES_MENU = [
    ("menu chính", 0.0, 12.0),
    ("bảng phụ trượt vào", 12.0, 16.0),
    ("cuộn danh sách", 16.0, 20.0),
    ("bảng phụ trượt ra", 20.0, 24.0),
    ("hộp thoại", 24.0, 30.0),
    ("đóng hộp thoại", 30.0, 33.0),
    ("thông báo", 33.0, 40.0),
    ("mờ sang cảnh mới", 40.0, 44.0),
    ("cảnh mới", 44.0, 48.0),
    ("đổi chữ tại chỗ", 48.0, 52.0),
    ("hoà cảnh", 52.0, 56.0),
    ("cảnh cuối", 56.0, 64.0),
]
# Cảnh "tabs": đổi tab danh sách (chữ thay tại chỗ), hội thoại hiện dần từng chữ, bảng lá bài trượt
# vào đè lên danh sách.
PHASES_TABS = [
    ("tab đầu", 0.0, 10.0),
    ("đổi tab tức thì", 10.0, 16.0),
    ("đổi tab hoà mờ", 16.0, 22.0),
    ("hội thoại hiện dần", 22.0, 28.0),
    ("câu thoại sau", 28.0, 32.0),
    ("bảng lá bài", 32.0, 38.5),
    ("đóng bảng lá bài", 38.5, 44.0),
]
# Cảnh "play": đang chơi, máy quay di chuyển trên nền nhiều chi tiết. Phụ đề viền đen không có hộp,
# bảng nhiệm vụ có số mét đổi liên tục, dòng nhặt đồ xếp chồng, số sát thương, lời nhắc phím.
PHASES_PLAY = [
    ("đi, phụ đề", 0.0, 16.0),
    ("đứng yên", 16.0, 24.0),
    ("đánh nhau", 24.0, 36.0),
    ("đi tiếp", 36.0, 48.0),
]
# Cảnh "captions": video có phụ đề chạy chữ kiểu YouTube: hộp đen hai dòng, từng từ hiện thêm ở dòng
# dưới, đầy dòng thì dòng dưới nhảy lên trên và dòng mới bắt đầu.
PHASES_CAPTIONS = [("nói liền", 0.0, 24.0), ("ngừng", 24.0, 30.0), ("nói tiếp", 30.0, 52.0)]
# Cảnh "scroll": nhật ký nhiệm vụ cuộn từng nấc rồi cuộn đều, khung thoại và tên nhân vật trôi theo
# máy quay. Chữ y nguyên, chỉ đổi chỗ: bản dịch phải đi theo.
PHASES_SCROLL = [
    ("đứng yên", 0.0, 6.0),
    ("cuộn từng nấc", 6.0, 22.0),
    ("nghỉ", 22.0, 26.0),
    ("cuộn đều", 26.0, 36.0),
    ("cuối", 36.0, 42.0),
]
QUESTS = (
    "Find the missing blacksmith", "Deliver the sealed letter", "Defeat the swamp troll",
    "Collect twelve moon flowers", "Escort the merchant home", "Repair the broken bridge",
    "Search the abandoned mine", "Return the stolen necklace", "Talk to the village elder",
    "Light the northern beacon", "Catch a silver salmon", "Win the archery contest",
    "Explore the frozen temple", "Free the captured scouts", "Brew a healing potion",
    "Guard the harvest wagon", "Track the white stag", "Close the shadow gate",
)  # fmt: skip
SCENES = {
    "scroll": (42.0, PHASES_SCROLL),
    "menu": (DURATION, PHASES_MENU),
    "tabs": (44.0, PHASES_TABS),
    "play": (48.0, PHASES_PLAY),
    "captions": (52.0, PHASES_CAPTIONS),
}
PHASES = PHASES_MENU  # pha của cảnh đang đo (run đặt lại theo truth.json)

TABS = {
    "Daily": ("Win 3 duels", "Use 10 Spell Cards", "Summon 5 monsters", "Play a ranked duel"),
    "Weekly": ("Win 20 duels", "Use 50 Trap Cards", "Draw 100 cards", "Clear 5 solo gates"),
    "Event": ("Fusion Festival", "Collect event tokens", "Exchange rewards", "Watch a replay"),
}
LINES = (
    "Welcome back, duelist! Your rewards are waiting.",
    "Check the event page for new limited missions.",
)
CARD = (
    "Dark Magician",
    "The ultimate wizard in terms",
    "of attack and defense.",
    "ATK 2500 DEF 2100",
)
SUBS = (  # (bắt đầu, kết thúc, các dòng)
    (1.0, 5.0, ("We should not stay here after sunset.",)),
    (5.25, 9.5, ("The old bridge collapsed last winter,", "so we need another way across.")),
    (10.5, 14.5, ("Do you hear that sound?",)),
    (17.0, 21.5, ("There is a door behind the waterfall.",)),
    (21.75, 25.0, ("Stay close to me.",)),
    (26.0, 30.0, ("Watch out, they are coming from above!",)),
    (30.25, 34.5, ("Use the lantern, they hate the light.",)),
    (37.0, 41.5, ("That was too close.", "Let me look at your wound.")),
    (42.0, 46.5, ("We can rest at the village tonight.",)),
)
PICKUPS = (  # (lúc hiện, chữ), mỗi dòng ở lại 4 giây, dòng mới đẩy dòng cũ lên
    (3.0, "Obtained Healing Herb"),
    (4.5, "Obtained Rusty Key"),
    (18.0, "Obtained Silver Coin"),
    (32.0, "Obtained Wolf Fang"),
    (33.0, "Level Up"),
    (39.0, "Obtained Ancient Map"),
)
QUEST = ("Main Quest", "Find the hidden passage")
KEY = "Open Door"
SPEECH = (  # (bắt đầu nói, lời), khoảng 2,6 từ mỗi giây
    (
        1.0,
        "Today I want to show you a small village in the mountains. Very few people live here now. "
        "Most of the young families moved to the city years ago, but the old houses are still "
        "standing. This one was built more than two hundred years ago by a man who sold salt.",
    ),
    (
        30.5,
        "Let's go inside and look at the kitchen. You can still see the smoke on the walls. "
        "My grandmother cooked rice over a fire like this every single morning, and she never "
        "complained about it.",
    ),
)
SPEECH_WPS = 2.6
CAPTION_CHARS = 34  # số ký tự một dòng phụ đề chạy chữ

_FONT_DIR = Path("/usr/share/fonts/truetype")
BOLD = [
    _FONT_DIR / "dejavu/DejaVuSans-Bold.ttf",
    Path("C:/Windows/Fonts/arialbd.ttf"),
]
BODY = [
    _FONT_DIR / "liberation/LiberationSans-Bold.ttf",
    Path("C:/Windows/Fonts/arialbd.ttf"),
]


# ----------------------------------------------------------------- vẽ cảnh


@dataclass
class Item:
    """Một dòng chữ trên khung hình (toạ độ trong khung) và độ rõ của nó (0..1)."""

    key: str
    text: str
    x: int
    y: int
    w: int
    h: int
    vis: float
    pulse: bool = False

    def area(self) -> int:
        return self.w * self.h


def _font(paths: list[Path], size: int):  # noqa: ANN202
    from PIL import ImageFont

    for p in paths:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    raise FileNotFoundError(f"Không thấy phông nào trong {paths}")


class Canvas:
    """Ảnh đang vẽ kèm danh sách chữ đã vẽ lên nó."""

    def __init__(self, image) -> None:  # noqa: ANN001
        from PIL import ImageDraw

        self.image = image
        self.draw = ImageDraw.Draw(image, "RGBA")
        self.items: list[Item] = []

    def text(  # noqa: PLR0913
        self,
        key: str,
        text: str,
        xy: tuple[float, float],
        font,  # noqa: ANN001
        fill: tuple[int, int, int],
        alpha: float = 1.0,
        anchor: str = "la",
        pulse: bool = False,
        outline: int = 0,
    ) -> None:
        from PIL import Image, ImageDraw

        a = max(0, min(255, round(255 * alpha)))
        x0, y0, x1, y1 = self.draw.textbbox(xy, text, font=font, anchor=anchor)
        if a >= 255:
            self.draw.text(
                xy, text, font=font, fill=fill, anchor=anchor, stroke_width=outline, stroke_fill=0
            )
        elif a > 0:  # PIL bỏ qua độ trong của chữ trên ảnh RGB: vẽ qua mặt nạ
            ox, oy = int(x0) - 2, int(y0) - 2
            mask = Image.new("L", (int(x1 - ox) + 3, int(y1 - oy) + 3), 0)
            ImageDraw.Draw(mask).text(
                (xy[0] - ox, xy[1] - oy), text, font=font, fill=a, anchor=anchor
            )
            self.image.paste(fill, (ox, oy), mask)
        x0, y0, x1, y1 = (round(v) for v in (x0, y0, x1, y1))
        self.items.append(Item(key, text, x0, y0, x1 - x0, y1 - y0, alpha, pulse))

    def cover(self, rect: tuple[int, int, int, int], amount: float = 1.0) -> None:
        """Lớp đục phủ lên `rect` (x0, y0, x1, y1) với độ đục `amount`: chữ bên dưới bị che.
        Che gần hết thì chữ mất; che một phần thì phần còn lại vẫn đọc được: chữ "có thể còn"
        (bản dịch nằm lại hay biến mất đều không tính lỗi)."""
        x0, y0, x1, y1 = rect
        for it in self.items:
            ix = max(0, min(x1, it.x + it.w) - max(x0, it.x))
            iy = max(0, min(y1, it.y + it.h) - max(y0, it.y))
            share = ix * iy / max(1, it.area())
            if share >= 0.9:
                it.vis *= 1 - amount
            elif share > 0.1:
                it.vis = min(it.vis, 1 - 0.5 * amount)

    def scale(self, k: float) -> None:
        for it in self.items:
            it.vis *= k


def _ease(p: float) -> float:
    p = max(0.0, min(1.0, p))
    return p * p * (3 - 2 * p)


class Scenes:
    def __init__(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        self.seed = seed
        self._world: np.ndarray | None = None
        self.parts = rng.uniform(0, 1, size=(140, 4))
        yy, xx = np.mgrid[0 : H // 4, 0 : W // 4].astype(np.float32)
        self.yy, self.xx = yy * 4, xx * 4
        self.base = np.stack(
            [20 + 15 * self.yy / H, 25 + 10 * self.xx / W, 45 + 30 * self.yy / H], -1
        ).astype(np.float32)
        self.f = {
            "title": _font(BOLD, 44),
            "body": _font(BODY, 24),
            "button": _font(BOLD, 26),
            "small": _font(BOLD, 18),
            "panel_title": _font(BOLD, 32),
            "item": _font(BODY, 24),
            "dialog_title": _font(BOLD, 30),
            "toast": _font(BOLD, 28),
            "toast_small": _font(BODY, 20),
            "bar": _font(BODY, 20),
            "pulse": _font(BOLD, 22),
        }

    # ----- nền -----
    def background(self, t: float, tint: tuple[float, float, float]):  # noqa: ANN201
        import cv2
        from PIL import Image

        img = self.base.copy()
        for j in range(3):
            cx = W * (0.3 + 0.25 * j + 0.1 * math.sin(t * 0.7 + j))
            cy = H * (0.5 + 0.2 * math.cos(t * 0.5 + 2 * j))
            g = np.exp(-(((self.xx - cx) / 260) ** 2 + ((self.yy - cy) / 200) ** 2))
            img += (g * (25 + 10 * math.sin(t + j)))[..., None] * np.array(tint, np.float32)
        # ô tranh động (nhân vật, lá bài 3D trong game thật): không có chữ
        x0, y0, x1, y1 = 900 // 4, 180 // 4, 1300 // 4, 700 // 4
        hue = np.sin(self.xx[y0:y1, x0:x1] / 60 + t * 1.3) + np.cos(self.yy[y0:y1, x0:x1] / 45 - t)
        art = np.stack([90 + 60 * hue, 70 + 50 * np.sin(hue + t), 120 + 40 * np.cos(hue)], -1)
        img[y0:y1, x0:x1] = art
        small = np.clip(img, 0, 255).astype(np.uint8)
        im = Image.fromarray(cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR))
        c = Canvas(im)
        for x, y, sp, ph in self.parts:
            px, py = (x * W + t * 40 * sp) % W, (y * H - t * 25 * sp) % H
            a = int(120 + 120 * math.sin(t * 3 * sp + ph * 6))
            c.draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=(a, a, min(255, a + 40)))
        return c

    def button(  # noqa: PLR0913
        self,
        c: Canvas,
        key: str,
        label: str,
        rect: tuple[int, int, int, int],
        t: float,
        colors: tuple[tuple[int, int, int], tuple[int, int, int]] = ((230, 200, 60), (20, 20, 20)),
        shine: bool = True,
        font_name: str = "button",
    ) -> None:
        from PIL import Image, ImageDraw

        x0, y0, x1, y1 = rect
        bg, fg = colors
        c.draw.rounded_rectangle(rect, 10, fill=bg)
        if shine:  # vệt sáng quét ngang nút
            w, h = x1 - x0, y1 - y0
            sx = ((t * 300 + x0 + y0) % (w + 300)) - 150
            mask = Image.new("L", (w, h), 0)
            ImageDraw.Draw(mask).polygon(
                [(sx, 0), (sx + 40, 0), (sx + 10, h), (sx - 30, h)], fill=90
            )
            c.image.paste((255, 255, 230), (x0, y0), mask)
        c.text(key, label, ((x0 + x1) / 2, (y0 + y1) / 2), self.f[font_name], fg, anchor="mm")

    # ----- các cảnh -----
    def home(self, t: float) -> Canvas:
        c = self.background(t, (0.6, 0.8, 1.0))
        c.draw.rectangle([0, 0, W, 56], fill=(10, 12, 20, 200))
        c.text("home.bar", "Gems 1200", (1460, 16), self.f["bar"], (240, 240, 240))
        c.text("home.title", "DUEL PASS", (120, 80), self.f["title"], (255, 255, 255))
        c.text("home.b1", "Complete missions to earn", (120, 150), self.f["body"], (190, 190, 195))
        c.text(
            "home.b2", "Duel Pass points and rewards.", (120, 184), self.f["body"], (190, 190, 195)
        )
        for i, label in enumerate(("Normal Pass", "Gold Pass", "Mission List")):
            rect = (120, 260 + 80 * i, 480, 316 + 80 * i)
            hover = i == 1 and 5.0 <= t < 7.0  # rê chuột: nút đổi màu ngược
            colors = ((25, 25, 25), (240, 210, 70)) if hover else ((230, 200, 60), (20, 20, 20))
            self.button(c, f"home.btn{i}", label, rect, t, colors, shine=not hover)
        alpha = 0.7 + 0.3 * math.sin(2 * math.pi * t / 2.0)
        c.text(
            "home.tap",
            "Tap to continue",
            (120, 560),
            self.f["pulse"],
            (235, 235, 235),
            alpha,
            pulse=True,
        )
        self.button(
            c,
            "home.next",
            "NEXT",
            (1380, 800, 1520, 846),
            t,
            ((30, 30, 35), (200, 235, 60)),
            False,
            "small",
        )
        return c

    def solo(self, t: float) -> Canvas:
        c = self.background(t, (1.0, 0.7, 0.5))
        c.text("solo.title", "SOLO MODE", (120, 80), self.f["title"], (255, 255, 255))
        line = (
            "Learn the story of each archetype" if t < 48.0 else "Clear gates to earn more rewards"
        )
        c.text(
            "solo.b1" if t < 48.0 else "solo.b1x", line, (120, 150), self.f["body"], (190, 190, 195)
        )
        c.text(
            "solo.b2",
            "and earn rewards by clearing gates.",
            (120, 184),
            self.f["body"],
            (190, 190, 195),
        )
        for i, label in enumerate(("Gate Duel", "Story", "Rewards")):
            self.button(c, f"solo.btn{i}", label, (120, 260 + 80 * i, 480, 316 + 80 * i), t)
        self.button(
            c,
            "solo.start",
            "START",
            (1380, 800, 1520, 846),
            t,
            ((30, 30, 35), (200, 235, 60)),
            False,
            "small",
        )
        return c

    def deck(self, t: float) -> Canvas:
        c = self.background(t, (0.7, 1.0, 0.7))
        c.text("deck.title", "DECK", (120, 80), self.f["title"], (255, 255, 255))
        c.text("deck.b1", "Build your deck and duel.", (120, 150), self.f["body"], (190, 190, 195))
        rental = "Rental Deck" if t < 60.0 else "Structure Deck"
        for i, label in enumerate(("Create New Deck", "Recommended Decks", rental)):
            key = f"deck.btn{i}" + ("x" if i == 2 and t >= 60.0 else "")
            self.button(c, key, label, (120, 260 + 80 * i, 520, 316 + 80 * i), t)
        self.button(
            c,
            "deck.back",
            "BACK",
            (1380, 800, 1520, 846),
            t,
            ((30, 30, 35), (200, 235, 60)),
            False,
            "small",
        )
        return c

    # ----- lớp phủ -----
    def panel(self, c: Canvas, t: float, x: int) -> None:
        """Bảng phụ 'Mission List' ở cạnh phải (x: mép trái), danh sách cuộn lúc 16 s."""
        from PIL import Image

        pw, ph = 560, 600
        p = Image.new("RGB", (pw, ph), (25, 30, 45))
        pc = Canvas(p)
        pc.draw.rectangle([0, 0, pw - 1, ph - 1], outline=(200, 180, 90), width=3)
        pc.text("panel.title", "Mission List", (24, 24), self.f["panel_title"], (255, 230, 120))
        lw, lh = pw - 40, 290
        lst = Image.new("RGB", (lw, lh), (32, 38, 56))
        lc = Canvas(lst)
        scroll = 70 * _ease((t - 16.0) / 0.25)
        labels = (
            "Win 3 duels",
            "Use 10 Spell Cards",
            "Summon a Fusion Monster",
            "Play 5 ranked duels",
            "Clear the tutorial",
        )
        for i, label in enumerate(labels):
            lc.text(
                f"panel.item{i}", label, (16, 14 + 70 * i - scroll), self.f["item"], (230, 230, 230)
            )
        p.paste(lst, (20, 90))
        for it in lc.items:  # cắt theo khung danh sách
            top, bottom = max(0, it.y), min(lh, it.y + it.h)
            share = max(0, bottom - top) / max(1, it.h)
            it.vis *= 1.0 if share >= 0.999 else (0.5 if share >= 0.5 else 0.0)
            it.x += 20
            it.y += 90
        items = pc.items + lc.items
        y = 120
        c.cover((x, y, x + pw, y + ph))
        c.image.paste(p, (x, y))
        for it in items:
            it.x += x
            it.y += y
            share = max(0, min(W, it.x + it.w) - max(0, it.x)) / max(1, it.w)
            if share < 0.999:
                it.vis *= 0.5 if share >= 0.5 else 0.0
            c.items.append(it)

    def dialog(self, c: Canvas, a: float) -> None:
        """Hộp thoại xác nhận, nền tối đi; a: 0..1 lúc hiện/ẩn."""
        from PIL import Image

        arr = np.asarray(c.image).astype(np.uint16)
        dim = 1.0 - 0.65 * a
        c.image.paste(Image.fromarray((arr * round(256 * dim) >> 8).astype(np.uint8)))
        c.scale(dim)
        rect = (200, 300, 900, 620)
        x0, y0, x1, y1 = rect
        d = Image.new("RGB", (x1 - x0, y1 - y0), (45, 45, 52))
        dc = Canvas(d)
        dc.draw.rectangle([0, 0, x1 - x0 - 1, y1 - y0 - 1], outline=(220, 220, 220), width=2)
        dc.text(
            "dlg.title", "Confirm", (350, 40), self.f["dialog_title"], (255, 255, 255), anchor="mm"
        )
        dc.text(
            "dlg.msg",
            "Do you want to claim all rewards?",
            (350, 130),
            self.f["body"],
            (230, 230, 230),
            anchor="mm",
        )
        self.button(dc, "dlg.ok", "Claim", (90, 220, 320, 276), 0.0, shine=False)
        self.button(
            dc,
            "dlg.cancel",
            "Cancel",
            (380, 220, 610, 276),
            0.0,
            ((90, 90, 96), (240, 240, 240)),
            False,
        )
        region = c.image.crop(rect)
        c.image.paste(Image.blend(region, d, a), (x0, y0))
        c.cover(rect, a)
        for it in dc.items:
            it.x += x0
            it.y += y0
            it.vis *= a
            c.items.append(it)

    def toast(self, c: Canvas, y: int) -> None:
        from PIL import Image

        tw, th = 500, 90
        x = 550
        p = Image.new("RGB", (tw, th), (20, 50, 30))
        pc = Canvas(p)
        pc.draw.rectangle([0, 0, tw - 1, th - 1], outline=(200, 235, 60), width=2)
        pc.text(
            "toast.title",
            "Mission Complete!",
            (tw / 2, 30),
            self.f["toast"],
            (200, 235, 60),
            anchor="mm",
        )
        pc.text(
            "toast.sub",
            "Reward: 100 Gems",
            (tw / 2, 66),
            self.f["toast_small"],
            (240, 240, 240),
            anchor="mm",
        )
        c.cover((x, max(0, y), x + tw, y + th))
        c.image.paste(p, (x, y))
        for it in pc.items:
            it.x += x
            it.y += y
            if it.y < 0:
                it.vis *= 0.5 if it.y + it.h / 2 >= 0 else 0.0
            c.items.append(it)

    def missions(self, t: float, tab: str, alpha: float = 1.0) -> Canvas:
        """Bảng nhiệm vụ có hàng tab: chữ danh sách thay tại chỗ khi đổi tab."""
        c = self.background(t, (0.6, 0.8, 1.0))
        c.text("tabs.title", "MISSIONS", (120, 60), self.f["title"], (255, 255, 255))
        for i, name in enumerate(TABS):
            x0 = 120 + 220 * i
            on = name == tab
            c.draw.rounded_rectangle(
                [x0, 130, x0 + 200, 180], 8, fill=(230, 200, 60) if on else (40, 44, 60)
            )
            fg = (20, 20, 20) if on else (220, 220, 220)
            c.text(f"tabs.tab{i}", name, (x0 + 100, 155), self.f["button"], fg, anchor="mm")
        c.draw.rectangle([120, 200, 800, 560], fill=(28, 32, 46))
        for i, label in enumerate(TABS[tab]):
            y = 222 + 80 * i
            c.text(f"tabs.{tab}.{i}", label, (150, y), self.f["item"], (235, 235, 235), alpha)
            c.text(
                f"tabs.{tab}.{i}.n", f"{i + 1}/5", (720, y), self.f["item"], (180, 220, 120), alpha
            )
        return c

    def tabs_frame(self, t: float) -> Canvas:
        from PIL import Image

        if t < 10.0:
            c = self.missions(t, "Daily")
        elif t < 16.0:
            c = self.missions(t, "Weekly")
        elif t < 16.5:  # hoà mờ sang tab Event
            a = _ease((t - 16.0) / 0.5)
            w, e = self.missions(t, "Weekly"), self.missions(t, "Event")
            c = Canvas(Image.blend(w.image, e.image, a))
            for it in w.items:
                if not it.key.startswith("tabs.Weekly"):
                    continue  # phần chung hai tab (tiêu đề, hàng tab) lấy từ khung sau
                it.vis *= 1 - a
                c.items.append(it)
            for it in e.items:
                if it.key.startswith("tabs.Event"):
                    it.vis *= a
                c.items.append(it)
        else:
            c = self.missions(t, "Event")
        if 22.0 <= t < 32.0:  # hộp hội thoại, chữ hiện dần 20 ký tự/giây
            line = LINES[0] if t < 28.0 else LINES[1]
            start = 22.3 if t < 28.0 else 28.0
            shown = line[: max(0, min(len(line), int((t - start) * 20)))]
            c.draw.rounded_rectangle([200, 700, 1400, 820], 12, fill=(15, 15, 22))
            c.text("tabs.speaker", "Guide", (230, 712), self.f["small"], (200, 235, 60))
            if shown:
                key = "tabs.line0" if t < 28.0 else "tabs.line1"
                c.text(key, shown, (230, 750), self.f["body"], (240, 240, 240))
        if 32.0 <= t < 38.9:  # bảng lá bài trượt vào từ trái, đè lên danh sách
            p_in = _ease((t - 32.0) / 0.4)
            p_out = _ease((t - 38.5) / 0.4) if t >= 38.5 else 0.0
            x = round(-620 + 700 * p_in - 700 * p_out)
            if x > -600:
                self.card(c, x)
        return c

    def card(self, c: Canvas, x: int) -> None:
        from PIL import Image

        pw, ph, y = 600, 420, 170
        p = Image.new("RGB", (pw, ph), (40, 28, 60))
        pc = Canvas(p)
        pc.draw.rectangle([0, 0, pw - 1, ph - 1], outline=(220, 190, 255), width=3)
        pc.draw.rectangle([24, 80, 214, 360], fill=(90, 60, 140))  # tranh lá bài
        pc.text("card.name", CARD[0], (24, 24), self.f["panel_title"], (255, 255, 255))
        for i, line in enumerate(CARD[1:3]):
            pc.text(f"card.e{i}", line, (240, 100 + 36 * i), self.f["toast_small"], (230, 230, 230))
        pc.text("card.stats", CARD[3], (240, 320), self.f["toast_small"], (255, 220, 120))
        region = c.image.crop((x, y, x + pw, y + ph))
        c.image.paste(Image.blend(region, p, 0.9), (x, y))  # nền bảng hơi trong
        c.cover((max(0, x), y, x + pw, y + ph), 0.9)
        for it in pc.items:
            it.x += x
            it.y += y
            share = max(0, min(W, it.x + it.w) - max(0, it.x)) / max(1, it.w)
            if share < 0.999:
                it.vis *= 0.5 if share >= 0.5 else 0.0
            c.items.append(it)

    def world(self) -> np.ndarray:
        """Nền rộng nhiều chi tiết (đá, cây, vệt sáng) để máy quay lướt qua; không có chữ."""
        import cv2

        rng = np.random.default_rng(self.seed + 100)
        w, h = W * 3, H + 200
        img = np.zeros((h, w, 3), np.float32)
        for cell, amp in ((240, 70), (80, 45), (24, 35), (8, 22)):
            small = rng.normal(0, 1, (h // cell + 2, w // cell + 2, 1)).astype(np.float32)
            tint = small + 0.35 * rng.normal(0, 1, (*small.shape[:2], 3)).astype(np.float32)
            img += amp * cv2.resize(tint, (w, h), interpolation=cv2.INTER_CUBIC)
        img = np.clip(105 + img * 0.75, 0, 255).astype(np.uint8)
        for _ in range(260):  # thân cây, mép đá: nét thẳng dễ bị đọc nhầm thành chữ
            x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
            dx, dy = int(rng.normal(0, 40)), int(rng.normal(0, 90))
            color = tuple(int(v) for v in rng.integers(20, 235, 3))
            cv2.line(img, (x, y), (x + dx, y + dy), color, int(rng.integers(2, 9)), cv2.LINE_AA)
        return img

    def play(self, t: float) -> Canvas:
        from PIL import Image

        if self._world is None:
            self._world = self.world()
        walk = min(t, 16.0) + max(0.0, t - 24.0)  # đứng yên từ giây 16 tới 24
        x = round(walk * 70)
        shake = 24.0 <= t < 36.0
        y = 100 + (round(18 * math.sin(t * 9)) if shake else round(6 * math.sin(t * 1.1)))
        c = Canvas(Image.fromarray(self._world[y : y + H, x : x + W]))
        white, black = (255, 255, 255), (0, 0, 0)
        c.draw.rectangle([1180, 90, 1580, 220], fill=(*black, 120))  # bảng nhiệm vụ nền mờ
        c.text("play.quest", QUEST[0], (1200, 100), self.f["button"], (255, 215, 90))
        c.text("play.goal", QUEST[1], (1200, 142), self.f["body"], white)
        meters = 480 - round(walk * 9)
        c.text("play.meters", f"{meters} m", (1200, 180), self.f["small"], (200, 200, 200))
        c.text(
            "play.hp",
            f"HP {1500 - (round(t * 7) if shake else 0)}/1500",
            (60, 40),
            self.f["small"],
            white,
            outline=2,
        )
        alive = [(a, s) for a, s in PICKUPS if a <= t < a + 4.0]
        for i, (a, s) in enumerate(reversed(alive)):
            fade = min(1.0, (a + 4.0 - t) / 0.5)
            c.text(
                f"play.pick.{a}",
                s,
                (60, 640 - 40 * i),
                self.f["body"],
                (240, 240, 200),
                fade,
                outline=1,
            )
        if 17.5 <= t < 24.0:
            c.draw.rounded_rectangle([700, 560, 900, 610], 8, fill=(*black, 170))
            c.text("play.key", KEY, (800, 585), self.f["body"], white, anchor="mm")
        if shake:  # số sát thương bay lên
            for k in range(3):
                p = (t * 1.3 + k / 3) % 1.0
                px, py = 620 + 170 * k, 460 - 90 * p
                n = str(120 + (round(t * 1.3) * 37 + k * 91) % 800)
                c.text(f"play.dmg{k}", n, (px, py), self.f["title"], (255, 90, 60), outline=2)
        for a, b, lines in SUBS:
            if a <= t < b:
                for i, line in enumerate(lines):
                    yy = 820 + 36 * i - 18 * (len(lines) - 1)
                    c.text(
                        f"play.sub.{a}.{i}",
                        line,
                        (W / 2, yy),
                        self.f["button"],
                        white,
                        anchor="mm",
                        outline=2,
                    )
        return c

    def scroll(self, t: float) -> Canvas:
        from PIL import Image

        if self._world is None:
            self._world = self.world()
        pan = 45 * max(0.0, min(t, 20.0) - 8.0) + 25 * max(0.0, t - 26.0)
        x = round(pan)
        c = Canvas(Image.fromarray(self._world[100 : 100 + H, x : x + W]))
        white = (255, 255, 255)
        bx = 1500 - pan  # khung thoại đứng yên trong thế giới, máy quay lướt sang phải
        if bx > 760:
            c.draw.rounded_rectangle([bx - 330, 300, bx + 60, 380], 10, fill=(15, 15, 25))
            c.text("scroll.say", "Come closer, traveler.", (bx - 310, 322), self.f["body"], white)
            c.text(
                "scroll.name", "Old Blacksmith", (bx - 250, 470), self.f["body"], white, outline=2
            )
        steps = sum(192 * _ease((t - a) / 0.75) for a in (6.0, 10.0, 14.0, 18.0))
        scroll = steps + 40 * max(0.0, min(t, 36.0) - 26.0)
        lw, lh = 640, 640
        lc = Canvas(Image.new("RGB", (lw, lh), (32, 38, 56)))
        for i, label in enumerate(QUESTS):
            y = 18 + 64 * i - scroll
            if -40 < y < lh:
                lc.text(f"scroll.q{i}", label, (24, y), self.f["body"], (230, 230, 230))
        c.cover((60, 140, 60 + lw, 140 + lh))
        c.image.paste(lc.image, (60, 140))
        c.text(
            "scroll.title", "Quest Log", (60, 80), self.f["panel_title"], (255, 230, 120), outline=2
        )
        for it in lc.items:
            share = max(0, min(lh, it.y + it.h) - max(0, it.y)) / max(1, it.h)
            it.vis *= 1.0 if share >= 0.999 else (0.5 if share >= 0.5 else 0.0)
            it.x += 60
            it.y += 140
            c.items.append(it)
        return c

    def captions(self, t: float) -> Canvas:
        from PIL import Image

        if self._world is None:
            self._world = self.world()
        x = round(t * 25)
        c = Canvas(Image.fromarray(self._world[60 : 60 + H, x : x + W]))
        lines = caption_lines(t)[-2:]
        for i, (key, text) in enumerate(lines):
            y = 780 + 44 * (i + 2 - len(lines))
            w = round(c.draw.textlength(text, font=self.f["button"]))
            c.draw.rectangle([470, y - 6, 470 + w + 24, y + 38], fill=(12, 12, 12))
            c.text(key, text, (482, y), self.f["button"], (255, 255, 255))
        return c

    # ----- cả kịch bản -----
    def frame(self, t: float) -> Canvas:
        from PIL import Image

        if t < 40.3:
            c = self.home(t)
            if 12.0 <= t < 20.4:
                p_in = _ease((t - 12.0) / 0.4)
                p_out = _ease((t - 20.0) / 0.4) if t >= 20.0 else 0.0
                x = round(W - (W - 1000) * p_in + (W - 1000) * p_out)
                if x < W:
                    self.panel(c, t, x)
            if 24.0 <= t < 30.25:
                a = _ease((t - 24.0) / 0.25) if t < 30.0 else 1 - _ease((t - 30.0) / 0.25)
                if a > 0:
                    self.dialog(c, a)
            if 33.0 <= t < 37.0:
                down = _ease((t - 33.0) / 0.3)
                up = _ease((t - 36.7) / 0.3) if t >= 36.7 else 0.0
                y = round(-95 + 115 * down - 115 * up)
                if y > -90:
                    self.toast(c, y)
            if t >= 40.0:  # mờ dần về đen
                k = 1 - _ease((t - 40.0) / 0.3)
                c.image = Image.fromarray((np.asarray(c.image) * k).astype(np.uint8))
                c.scale(k)
            return c
        if t < 40.6:
            c = Canvas(Image.new("RGB", (W, H), (0, 0, 0)))
            return c
        if t < 52.0:
            c = self.solo(t)
            if t < 41.0:
                k = _ease((t - 40.6) / 0.4)
                c.image = Image.fromarray((np.asarray(c.image) * k).astype(np.uint8))
                c.scale(k)
            return c
        if t < 52.5:  # hoà cảnh
            a = _ease((t - 52.0) / 0.5)
            s, d = self.solo(t), self.deck(t)
            out = Canvas(Image.blend(s.image, d.image, a))
            s.scale(1 - a)
            d.scale(a)
            out.items = s.items + d.items
            return out
        return self.deck(t)


def caption_lines(t: float) -> list[tuple[str, str]]:
    """Các dòng phụ đề chạy chữ đã hiện tới lúc t (khoá, chữ); im lặng 3 giây thì tắt."""
    out: list[tuple[str, str]] = []
    for n, (start, speech) in enumerate(SPEECH):
        words = speech.split()
        shown = int((t - start) * SPEECH_WPS)
        if t < start or t > start + len(words) / SPEECH_WPS + 3.0:
            continue
        lines: list[str] = []
        for word in words[: shown + 1]:
            if lines and len(lines[-1]) + 1 + len(word) <= CAPTION_CHARS:
                lines[-1] += " " + word
            else:
                lines.append(word)
        out = [(f"cap.{n}.{i}", line) for i, line in enumerate(lines)]
    return out


def make(args: argparse.Namespace) -> int:
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    scenes = Scenes(args.seed)
    duration, phases = SCENES[args.scene]
    draw = {
        "menu": scenes.frame,
        "tabs": scenes.tabs_frame,
        "play": scenes.play,
        "captions": scenes.captions,
        "scroll": scenes.scroll,
    }[args.scene]
    n = round(duration * FPS)
    events = [{"t": T0, "ev": "start", "pid": 0}]
    frames = []
    for k in range(n):
        t = k / FPS
        c = draw(t)
        name = f"f{k + 1:06d}.jpg"
        c.image.save(out / name, quality=90)
        events.append(
            {
                "t": round(T0 + t, 3),
                "ev": "scan",
                "origin": list(ORIGIN),
                "frame": name,
                "areas": [],
                "seg": [],
                "rm": [],
                "regions": [],
                "ms": {},
                "moved": False,
            }
        )
        frames.append(
            [
                [it.key, it.text, it.x, it.y, it.w, it.h, round(it.vis, 3), it.pulse]
                for it in c.items
                if it.vis > 0.01
            ]
        )
    with (out / "trace.jsonl").open("w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e) + "\n")
    truth = {"size": [W, H], "fps": FPS, "scene": args.scene, "phases": phases, "frames": frames}
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False), encoding="utf-8")
    print(f"Đã vẽ {n} khung hình vào {out}")
    return 0


# ----------------------------------------------------------------- chạy lại và đo


def present(vis: float, pulse: bool) -> bool:
    """Chữ còn trên màn hình (chữ nhấp nháy lúc mờ nhất vẫn là còn)."""
    return vis >= (PRESENT * PULSE_LOW if pulse else PRESENT)


def _words(text: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 2)


@dataclass
class Truth:
    key: str
    text: str
    rect: tuple[int, int, int, int]  # toạ độ màn hình
    vis: float
    pulse: bool
    words: frozenset[str]
    need: bool


@dataclass
class Stint:
    """Một lần chữ gốc hiện liên tục (để đo độ trễ, chớp, mất hẳn)."""

    start: float
    covered: bool = False
    gap_start: float | None = None
    rect: tuple[int, int, int, int] | None = None
    moved_at: float = -math.inf


@dataclass
class Stats:
    follow: dict[str, list[int]] = field(default_factory=dict)  # pha -> [đúng chỗ, số lần xét]
    stale_runs: list[tuple[float, float, str, str]] = field(default_factory=list)
    latency: list[tuple[str, float, str]] = field(default_factory=list)
    never: list[tuple[str, float, str]] = field(default_factory=list)
    blinks: list[tuple[str, float, float, str]] = field(default_factory=list)
    lost: list[tuple[str, float, float, str]] = field(default_factory=list)
    moves: int = 0
    text_changes: list[tuple[float, str, str]] = field(default_factory=list)
    overlap_frames: int = 0
    sent: int = 0
    junk: list[tuple[float, str]] = field(default_factory=list)


def _inter(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0, ix) * max(0, iy)


def phase(t: float) -> str:
    return next((name for name, a, b in PHASES if a <= t < b), PHASES[-1][0])


class FakeMain:
    model_id = "sim-main"

    def __init__(self, sim: GameSim) -> None:
        self.sim = sim

    def translate(self, segments, ctx) -> dict[int, str]:  # noqa: ANN001, ARG002
        chars = sum(len(s.text) for s in segments)
        self.sim.calls += 1
        self.sim.note_sent([s.text for s in segments])
        self.sim.step_until(self.sim.now + self.sim.args.latency + chars / 400)
        return {s.region_id: f"[vi] {s.text}" for s in segments}


class GameSim:
    def __init__(self, folder: Path, engine, args: argparse.Namespace) -> None:  # noqa: ANN001
        from replay_trace import _Api as ReplayApi
        from replay_trace import load_frames

        from dichtat.app.window_mode import AdaptiveOcr, WindowScanner, worth_translating
        from dichtat.core import service as core_service
        from dichtat.core.pipeline import ScreenPipeline
        from dichtat.storage.db import Database

        # Phép đo nhận bản dịch nhờ dạng "[vi] <chữ gốc>" của FakeMain; nút "NEXT", "Confirm" dịch
        # bằng bảng (context/ui_words.py) thì mất dạng đó và bị tính là kẹt. Cảnh giả đo việc theo
        # dõi chữ, không đo cách dịch: tắt bảng.
        core_service.ui_word_translation = lambda *args, **kwargs: None  # noqa: ARG005

        self.args = args
        self.frames = load_frames(folder)
        truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
        global PHASES  # noqa: PLW0603 - pha của cảnh đang đo, dùng cho phase()
        PHASES = [tuple(ph) for ph in truth.get("phases", PHASES_MENU)]
        ox, oy = self.frames[0].origin.x, self.frames[0].origin.y
        self.truth = [
            [
                Truth(k, s, (x + ox, y + oy, w, h), v, p, _words(s), worth_translating(s))
                for k, s, x, y, w, h, v, p in fr
            ]
            for fr in truth["frames"]
        ]
        self.i = 0
        self.now = self.frames[0].t
        self.cur = None
        self.calls = 0
        self.draft_job = None
        self.draft_done = 0.0
        self.drafts = 0
        self.scanner = WindowScanner(
            ocr_factory=lambda lang: engine,  # noqa: ARG005
            translator_factory=lambda name: FakeMain(self),  # noqa: ARG005
            db_factory=lambda: Database(":memory:"),
            window_api=ReplayApi(),
            interval_ms=500,
            min_call_s=args.gate,
            clock=lambda: self.now,
        )
        self.pipeline = ScreenPipeline(
            AdaptiveOcr(engine), tracker=self.scanner._tracker, ocr_lang="en"
        )
        self.pipeline.clock = lambda: self.now
        self.wake = threading.Event()
        self.last_rect = None
        self.last_full = -1e9
        self.busy_until = -1e9
        self.stats = Stats()
        self.stints: dict[str, Stint] = {}
        self.stale_since: dict[int, tuple[float, str]] = {}
        self.prev_view: dict[int, tuple[tuple[int, int, int, int], str]] = {}
        self.prev_truth: dict[str, Truth] = {}
        self.prev_under: dict[int, str] = {}

    # ----- khung hình -----
    def grab(self, rect):  # noqa: ANN001, ANN201
        return self.cur, rect

    def close(self) -> None:
        pass

    def step_until(self, t_end: float) -> None:
        from replay_trace import load_bgra

        sc = self.scanner
        while self.i < len(self.frames) and self.frames[self.i].t <= t_end:
            fr = self.frames[self.i]
            self.now = fr.t
            self.cur = load_bgra(fr.path)
            self._draft_step()
            if self.now >= self.busy_until:
                full = fr.origin != self.last_rect or self.now - self.last_full >= 0.49
                if not full and sc._quick_once(self.pipeline, self, 0, fr.origin, self.wake):
                    full = True
                if full:
                    sc._scan_once(self.pipeline, self, 0, fr.origin, self.last_rect, self.wake)
                    self.last_full = self.now
                    self.busy_until = self.now + self.args.ocr_s
                self.last_rect = fr.origin
            self.measure(self.i)
            self.i += 1

    def run(self) -> None:
        from dichtat.context.profiles import default_profile
        from dichtat.core.service import TranslationService
        from dichtat.storage.db import Database

        ctx = default_profile().context("en")
        self.scanner.ctx = ctx
        service = TranslationService(FakeMain(self), Database(":memory:"), batch_size=40)
        stop = threading.Event()
        while self.i < len(self.frames):
            self.step_until(self.now)
            self.scanner._translate_step(service, ctx, stop)
            if self.i < len(self.frames):
                self.now = max(self.now, self.frames[self.i].t)
        self.finish()

    def _draft_step(self) -> None:
        """Luồng nháp của app chạy song song với lượt gọi model chính."""
        if not self.args.draft:
            return
        sc = self.scanner
        if self.draft_job is not None and self.now >= self.draft_done:
            job, self.draft_job = self.draft_job, None
            found = [Translation(s.region_id, s.version, f"[vi] {s.text}") for s in job.batch]
            self.drafts += len(sc.draft_apply(job, found, 0.0))
            sc._drafting = True
        if self.draft_job is None and (job := sc.draft_pick()) is not None:
            chars = sum(len(s.text) for s in job.batch)
            self.draft_job = job
            self.draft_done = self.now + 0.1 + chars * self.args.draft_cpc

    # ----- đo -----
    def note_sent(self, texts: list[str]) -> None:
        """Đoạn gửi model mà phần lớn chữ không có trong vài khung gần nhất: OCR đọc nhầm nền."""
        near = self.truth[max(0, self.i - 6) : self.i + 1]
        real = frozenset().union(*(tr.words for fr in near for tr in fr))
        for s in texts:
            words = _words(s)
            self.stats.sent += 1
            if not words or len(words & real) < 0.6 * len(words):
                self.stats.junk.append((self.now - T0, s))

    def measure(self, i: int) -> None:  # noqa: C901, PLR0912
        t = self.now - T0
        truth = self.truth[i]
        st = self.stats
        views = []
        for v in self.scanner.snapshot():
            src = v.text.replace("[vi] ", "")
            views.append((v.region_id, (v.rect.x, v.rect.y, v.rect.w, v.rect.h), src, _words(src)))

        # Khung chữ dịch kẹt: chữ của nó không khớp chữ gốc nào còn hiện bên dưới nó.
        bad = set()
        for rid, rect, src, words in views:
            if not words:
                continue
            under = [tr for tr in truth if present(tr.vis, tr.pulse) and _inter(rect, tr.rect) > 0]
            union = frozenset().union(*(tr.words for tr in under)) if under else frozenset()
            if len(words & union) < 0.6 * len(words):
                bad.add(rid)
                if rid not in self.stale_since:
                    self.stale_since[rid] = (t, src)
        for rid in list(self.stale_since):
            if rid not in bad:
                start, src = self.stale_since.pop(rid)
                st.stale_runs.append((start, t - start, phase(start), src))

        # Chữ gốc nào đang có bản dịch che đúng.
        def covered_by(tr: Truth) -> int | None:
            for rid, rect, _src, words in views:
                if rid in bad or not tr.words:
                    continue
                need = 0.5 * min(tr.rect[2] * tr.rect[3], rect[2] * rect[3])
                if _inter(rect, tr.rect) >= need and len(tr.words & words) >= 0.6 * len(tr.words):
                    return rid
            return None

        seen = set()
        for tr in truth:
            if not tr.need or not tr.words:
                continue
            seen.add(tr.key)
            clear = tr.vis >= (CLEAR * PULSE_LOW if tr.pulse else CLEAR)
            prev = self.prev_truth.get(tr.key)
            still = prev is not None and all(
                abs(a - b) <= 2 for a, b in zip(prev.rect, tr.rect, strict=True)
            )
            s = self.stints.get(tr.key)
            if not clear:
                if s is not None:
                    self._end_stint(tr, s, t)
                continue
            if s is None:
                s = self.stints[tr.key] = Stint(t)
            rid = covered_by(tr)
            if prev is not None and not still:
                s.moved_at = t
            if s.covered and t - s.moved_at <= FOLLOW_S:
                ok = st.follow.setdefault(phase(t), [0, 0])
                ok[0] += rid is not None
                ok[1] += 1
            if rid is not None:
                if not s.covered:
                    s.covered = True
                    st.latency.append((phase(s.start), t - s.start, tr.text))
                elif s.gap_start is not None and still:
                    st.blinks.append((phase(s.gap_start), s.gap_start, t - s.gap_start, tr.text))
                s.gap_start = None
                old = self.prev_view.get(rid)
                rect = next(r for vid, r, _, _ in views if vid == rid)
                if (
                    old is not None
                    and still
                    and any(abs(a - b) > 2 for a, b in zip(old[0], rect, strict=True))
                ):
                    st.moves += 1
            elif s.covered and s.gap_start is None and still:
                s.gap_start = t
            elif not still:
                s.gap_start = None
        for key in list(self.stints):
            if key not in seen:
                self._end_stint(self.prev_truth.get(key), self.stints[key], t)

        # Đổi chữ tại chỗ: cùng vùng, chữ dịch đổi trong khi chữ gốc bên dưới không đổi.
        under_text = {}
        for rid, rect, src, _ in views:
            under = sorted(
                tr.text for tr in truth if present(tr.vis, tr.pulse) and _inter(rect, tr.rect) > 0
            )
            under_text[rid] = "|".join(under)
            old = self.prev_view.get(rid)
            if old is not None and old[1] != src and self.prev_under.get(rid) == under_text[rid]:
                st.text_changes.append((t, old[1], src))
        self.prev_under = under_text
        rects = [r for _, r, _, _ in views]
        if any(
            _inter(a, b) > 0.2 * min(a[2] * a[3], b[2] * b[3])
            for n, a in enumerate(rects)
            for b in rects[n + 1 :]
        ):
            st.overlap_frames += 1
        self.prev_view = {rid: (rect, src) for rid, rect, src, _ in views}
        self.prev_truth = {tr.key: tr for tr in truth}
        if self.args.debug and bad:
            for rid, rect, src, _ in views:
                if rid in bad and self.stale_since[rid][0] == t:
                    print(f"~~ {t:6.2f} s kẹt? vùng {rid} {rect} {src!r}")

    def _end_stint(self, tr: Truth | None, s: Stint, t: float) -> None:
        text = tr.text if tr is not None else "?"
        if not s.covered and t - s.start >= 2.0:
            self.stats.never.append((phase(s.start), t - s.start, text))
        if s.gap_start is not None and t - s.gap_start >= 1.0:
            self.stats.lost.append((phase(s.gap_start), s.gap_start, t - s.gap_start, text))
        key = tr.key if tr is not None else None
        if key is not None:
            self.stints.pop(key, None)
        else:
            for k, v in list(self.stints.items()):
                if v is s:
                    self.stints.pop(k)

    def finish(self) -> None:
        t = self.now - T0
        for key, s in list(self.stints.items()):
            self._end_stint(self.prev_truth.get(key), s, t)
        for rid, (start, src) in list(self.stale_since.items()):
            self.stats.stale_runs.append((start, t - start, phase(start), src))
            self.stale_since.pop(rid)

    def report(self) -> dict:
        st = self.stats

        def dist(xs: list[float]) -> dict:
            if not xs:
                return {"n": 0}
            xs = sorted(xs)
            return {
                "n": len(xs),
                "p50": round(statistics.median(xs), 2),
                "p90": round(xs[int(0.9 * (len(xs) - 1))], 2),
                "max": round(xs[-1], 2),
            }

        runs = [r for r in st.stale_runs if r[1] >= STALE_MIN_S]
        by_phase: dict[str, dict] = {}
        for name, _, _ in PHASES:
            pr = [r for r in runs if r[2] == name]
            bl = [b for b in st.blinks if b[0] == name]
            lo = [b for b in st.lost if b[0] == name]
            row = {}
            if pr:
                row["kẹt"] = f"{len(pr)} lần, {sum(r[1] for r in pr):.2f} s"
            if bl:
                row["chớp"] = len(bl)
            if lo:
                row["mất hẳn"] = len(lo)
            lat = [d for ph, d, _ in st.latency if ph == name]
            if lat:
                row["trễ p50"] = round(statistics.median(lat), 2)
            if row:
                by_phase[name] = row
        return {
            "kẹt >= 0,5 s": {
                "lần": len(runs),
                "tổng s": round(sum(r[1] for r in runs), 2),
                "lâu nhất": [
                    f"{r[1]:.2f} s lúc {r[0]:.2f} s ({r[2]}): {r[3][:40]!r}"
                    for r in sorted(runs, key=lambda r: -r[1])[:6]
                ],
            },
            "chớp": {
                "lần": len(st.blinks),
                "chi tiết": [
                    f"{b[1]:.2f} s ({b[0]}) mất {b[2]:.2f} s: {b[3][:40]!r}" for b in st.blinks[:10]
                ],
            },
            "mất hẳn khi chữ còn": [
                f"{b[1]:.2f} s ({b[0]}) {b[2]:.2f} s: {b[3][:40]!r}" for b in st.lost
            ],
            "bám theo chữ di chuyển": {ph: f"{a}/{n}" for ph, (a, n) in st.follow.items()},
            "độ trễ có bản dịch": dist([d for _, d, _ in st.latency]),
            "không có bản dịch (>= 2 s)": [
                f"{d:.2f} s ({ph}): {s[:40]!r}" for ph, d, s in st.never
            ],
            "xê dịch": st.moves,
            "đổi chữ tại chỗ": [
                f"{t:.2f} s {a[:30]!r} -> {b[:30]!r}" for t, a, b in st.text_changes
            ],
            "chồng (khung)": st.overlap_frames,
            "theo pha": by_phase,
            "lượt model": self.calls,
            "bản nháp": self.drafts,
            "đoạn gửi model": st.sent,
            "đoạn đọc nhầm": [f"{t:.2f} s {s[:40]!r}" for t, s in st.junk],
            "khung": len(self.frames),
        }


def run(args: argparse.Namespace) -> int:
    from replay_trace import make_engine

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if args.ocr is None:
        args.ocr = "windows" if sys.platform == "win32" else "rapid"
    t0 = time.perf_counter()
    sim = GameSim(args.folder, make_engine(args.ocr, "en"), args)
    sim.run()
    rep = sim.report()
    rep["giây chạy"] = round(time.perf_counter() - t0)
    text = json.dumps(rep, ensure_ascii=False, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--seed", type=int, default=3)
    m.add_argument("--scene", choices=tuple(SCENES), default="menu")
    r = sub.add_parser("run")
    r.add_argument("folder", type=Path)
    r.add_argument("--ocr", choices=("windows", "rapid"), default=None)
    r.add_argument("--draft", action="store_true", help="bật bản nháp trong game")
    r.add_argument("--draft-cpc", type=float, default=0.0005, help="giây mỗi ký tự bản nháp")
    r.add_argument("--ocr-s", type=float, default=0.2, help="thời gian một lần quét đầy đủ")
    r.add_argument("--latency", type=float, default=1.5, help="độ trễ cố định của model")
    r.add_argument(
        "--gate", type=float, default=4.0, help="khoảng cách tối thiểu giữa hai lượt gọi"
    )
    r.add_argument("--json", default="")
    r.add_argument("--debug", action="store_true", help="in từng lần chữ dịch bắt đầu kẹt")
    args = ap.parse_args(argv)
    return make(args) if args.cmd == "make" else run(args)


if __name__ == "__main__":
    sys.exit(main())
