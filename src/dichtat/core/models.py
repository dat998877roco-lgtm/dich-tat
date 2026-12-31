"""Kiểu dữ liệu lõi dùng chung giữa capture, OCR, dịch và render.

Quy ước: mọi toạ độ là pixel vật lý của màn hình (không phải đơn vị logic của Qt).
Chỉ lớp render mới đổi sang đơn vị logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np


@dataclass(frozen=True, slots=True)
class Rect:
    """Hình chữ nhật theo pixel vật lý. (x, y) là góc trên trái."""

    x: int
    y: int
    w: int
    h: int

    def __post_init__(self) -> None:
        if self.w < 0 or self.h < 0:
            raise ValueError(f"Rect có kích thước âm: {self}")

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def bottom(self) -> int:
        return self.y + self.h

    @property
    def area(self) -> int:
        return self.w * self.h

    @property
    def center_y(self) -> float:
        return self.y + self.h / 2

    def intersection(self, other: Rect) -> Rect | None:
        left = max(self.x, other.x)
        top = max(self.y, other.y)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return None
        return Rect(left, top, right - left, bottom - top)

    def union(self, other: Rect) -> Rect:
        left = min(self.x, other.x)
        top = min(self.y, other.y)
        right = max(self.right, other.right)
        bottom = max(self.bottom, other.bottom)
        return Rect(left, top, right - left, bottom - top)

    def iou(self, other: Rect) -> float:
        """Tỉ lệ giao trên hợp, 0.0 khi không chồng nhau."""
        inter = self.intersection(other)
        if inter is None:
            return 0.0
        union_area = self.area + other.area - inter.area
        return inter.area / union_area if union_area > 0 else 0.0

    def offset(self, dx: int, dy: int) -> Rect:
        return Rect(self.x + dx, self.y + dy, self.w, self.h)


class ContentKind(StrEnum):
    """Loại nội dung, dùng cho ngữ cảnh dịch và hàng ưu tiên."""

    DIALOGUE = "dialogue"
    QUEST = "quest"
    NOTIFICATION = "notification"
    ITEM = "item"
    MENU = "menu"
    HUD = "hud"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True, eq=False)
class InlineIcon:
    """Hình phím nằm giữa câu: `place` tính từ góc trên trái vùng chữ, `picture` RGBA."""

    place: Rect
    picture: np.ndarray


@dataclass(frozen=True, slots=True)
class Tilt:
    """Chữ nghiêng: góc (độ, dương là cuối dòng thấp hơn đầu dòng) và cỡ thật của khung chữ. Tâm
    khung là tâm của `rect` đi kèm (core/tilt.py)."""

    angle: float
    w: float
    h: float


@dataclass(frozen=True, slots=True)
class OcrLine:
    """Một dòng chữ do OCR engine trả về."""

    text: str
    rect: Rect
    confidence: float = 1.0
    lang: str | None = None
    tilt: Tilt | None = None  # None: chữ nằm ngang, hoặc bộ đọc không cho biết
    # Khung các hình phím, biểu tượng nằm trong dòng, theo thứ tự ký tự ICON trong `text`
    # (core/inline_icons.py).
    icons: tuple[Rect, ...] = ()


@dataclass(frozen=True, slots=True)
class TextBlock:
    """Nhiều dòng OCR đã gom thành một khối có thứ tự đọc."""

    lines: tuple[OcrLine, ...]
    rect: Rect
    text: str
    lang: str | None = None
    tilt: Tilt | None = None
    # Phụ đề hai thứ tiếng: `lines` là cả hai nửa, còn đây là các dòng đem dịch.
    read: tuple[OcrLine, ...] = ()


@dataclass(slots=True)
class TextRegion:
    """Vùng chữ được theo dõi qua các khung hình.

    `version` tăng mỗi khi nội dung vùng đổi. Kết quả dịch chỉ được vẽ
    khi version của nó vẫn là version mới nhất (stale guard).
    """

    region_id: int
    rect: Rect
    source_text: str
    version: int = 1
    lang: str | None = None
    kind: ContentKind = ContentKind.UNKNOWN
    translated_text: str | None = None
    translated_version: int = 0
    missed_frames: int = 0
    # Chữ OCR khác chữ đang có một chút (thường là đọc lệch vì nền động): phải thấy lại ở
    # lần quét sau mới tính là chữ đổi. Lưu chữ đang chờ và số lần đã thấy liên tiếp.
    pending_text: str | None = None
    pending_count: int = 0
    # Lần đọc hỏng hơn chữ đang có (ảnh vẫn y cũ) và số lần liền đọc ra y như vậy.
    worse_text: str | None = None
    worse_count: int = 0
    # Khung của khối mang pending_text (đoạn văn đang lộ dần thì lớn hơn khung cũ): lần đọc xác
    # nhận phải đọc cả khung này, không chỉ khung cũ.
    pending_rect: Rect | None = None
    # Bản dịch của version trước, vẫn hiện trong lúc chờ bản dịch mới khi chữ chỉ đổi chút ít
    # (không để chữ gốc lộ ra rồi bản dịch hiện lại, nhìn như chớp).
    stale_text: str | None = None
    # Chữ mới đọc lần đầu (hoặc vừa dời chỗ): lần quét sau đọc lại một lần nữa. Chữ đọc giữa
    # lúc màn hình đang chuyển (menu trượt, mờ dần) thường sai; màn hình đứng yên ngay sau đó
    # thì không có gì đổi để quét lại, chữ sai và bản dịch của nó nằm lại mãi.
    fresh: bool = True
    # Vừa dời chỗ (menu đang trượt): lần đọc lại đó khớp khung với sai số nhỏ.
    sliding: bool = False
    # Bản dịch đang hiện là bản nháp của bộ dịch nhanh (đọc web): vẫn cần bản dịch có ngữ cảnh.
    draft: bool = False
    # Chữ vùng này từng có (khóa lỏng) và bản dịch của nó, mới nhất ở cuối (tracker giữ tối đa
    # vài mục): OCR đọc lật qua lại giữa hai cách đọc thì bản dịch hiện ngay, không chớp.
    known: dict[str, str] = field(default_factory=dict)
    # Nét chữ chìm hẳn so với lúc rõ nhất (bảng trong mờ trượt đè lên, màn mờ dần): chữ coi như
    # bị che, không vẽ bản dịch (vẽ thì đè lên bảng đang mở), giữ vùng và bản dịch để hiện lại ngay
    # khi chữ rõ trở lại.
    faded: bool = False
    # Hộp phụ đề chạy chữ (core/rolling.py): khung và chữ do ScreenPipeline đặt theo từng câu, không
    # ghép với khối OCR. `partial`: câu còn đang nói tiếp. `shown_version`: bản dịch đang hiện là
    # của version nào (câu trước vẫn hiện tới khi có bản dịch câu sau).
    rolling: bool = False
    partial: bool = False
    shown_version: int = 0
    # Chữ gốc căn trái, giữa hay phải (core/alignment.py); None: một dòng, chữ dọc, chưa biết.
    align: str | None = None
    # Số hàng chữ gốc (0: chưa biết hoặc chữ dọc). Nhãn một hàng thì đo được cỡ chữ gốc.
    rows: int = 0
    # Khung từng hàng so với góc trên trái của `rect` (hai hàng trở lên): khung nền ôm theo hàng.
    row_rects: tuple[Rect, ...] = ()
    # Các hình nằm giữa câu, theo thứ tự [K1], [K2] trong chữ (core/inline_icons.py).
    icons: tuple[InlineIcon, ...] = ()
    # Chữ nghiêng: vẽ bản dịch nghiêng theo. `rect` vẫn là khung ngang ôm trọn khung nghiêng.
    tilt: Tilt | None = None

    @property
    def needs_translation(self) -> bool:
        return self.translated_version != self.version

    @property
    def needs_final(self) -> bool:
        """Chưa có bản dịch của model chính cho chữ hiện tại (chưa dịch, hoặc mới có bản nháp)."""
        return self.needs_translation or self.draft

    @property
    def display_text(self) -> str | None:
        """Chữ dịch nên hiện lúc này: bản dịch đúng version, không có thì bản dịch cũ giữ chỗ."""
        if not self.needs_translation and self.translated_text:
            return self.translated_text
        return self.stale_text


@dataclass(frozen=True, slots=True)
class Address:
    """Cách nói của một người với người kia (nghe giọng, context/address.py)."""

    me: str  # tự xưng
    you: str  # gọi người nghe

    def note(self) -> str:
        """Lời dặn gửi kèm câu cần dịch (Segment.speaker)."""
        return f'tự xưng "{self.me}", gọi người nghe là "{self.you}"'


@dataclass(frozen=True, slots=True)
class Segment:
    """Một đoạn gửi đi dịch, gắn với vùng chữ và version tại thời điểm gửi."""

    region_id: int
    version: int
    text: str
    kind: ContentKind = ContentKind.UNKNOWN
    speaker: Address | None = None  # cách xưng hô của người nói câu này, None = không biết
    before: tuple[str, str] | None = None  # (câu nói ngay trước, bản dịch): để hiểu câu đáp cụt


@dataclass(frozen=True, slots=True)
class Translation:
    region_id: int
    version: int
    text: str
    from_cache: bool = False


@dataclass(slots=True)
class TranslationContext:
    """Ngữ cảnh gửi kèm mỗi lần dịch."""

    target_lang: str = "vi"
    source_lang: str | None = None  # None = tự nhận diện
    profile_name: str = "default"  # hồ sơ game/dự án
    content_hint: str = ""  # ví dụ: "game nhập vai, bối cảnh kiếm hiệp"
    address: str = ""  # cách xưng hô giữa nhân vật, ví dụ "ta - ngươi, huynh - đệ"
    glossary: dict[str, str] = field(default_factory=dict)
    recent_lines: list[str] = field(default_factory=list)  # ngữ cảnh ngắn hạn
    # chữ ngắn khác đang hiện gần đoạn cần dịch (tên người nói, tiêu đề), dạng "gốc => dịch"
    screen_lines: list[str] = field(default_factory=list)
    glossary_version: int = 0
    # Tự nhớ tên riêng: model ghi tên mới gặp vào "names", app nhớ theo hồ sơ.
    learn_names: bool = False
    # Tên đã nhớ có mặt trong các đoạn đang dịch, dạng "tên gốc => tên đã dịch"
    known_names: list[str] = field(default_factory=list)
    # Lời nhắc thêm cho một lần dịch lại (bản trước còn sót chữ gốc); rỗng = không gửi
    retry_note: str = ""
    # Đang đọc truyện tranh (dò bong bóng thoại): chữ tượng thanh tiếng Nhật tra bảng
    comic: bool = False
