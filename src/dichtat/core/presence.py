"""Chữ ở một chỗ trên màn hình còn đó không, dù nền sau lưng đang chuyển động.

So NÉT CHỮ thay vì độ sáng trung bình: bỏ phần sáng tối chậm của nền, chỉ giữ chỗ có nét, rồi tính
tương quan với ảnh lúc chữ được đọc. Màn hình tối đi khi mở hộp thoại, vệt sáng quét qua nút hay nền
trôi phía sau không bị coi là chữ biến mất; chữ mất hoặc bị thay bằng chữ khác thì biết ngay.

Thread nghiên cứu đo 24/12/2026 trên cảnh giả (nền trôi, hạt sáng, vệt sáng qua nút): màn tối 65%
lúc mở hộp thoại, chữ vẫn còn mà bị coi là mất 500/500 (so độ sáng) -> 3/598; chữ đổi thành chữ
khác nhận ra ngay 134/500 -> 563/598. Khoảng 0,3 ms mỗi vùng. Mã viết trong dự án (thread nghiên
cứu, text_presence.py); ý tưởng so nét chữ từ nhmelo/danteTL (Apache-2.0).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from dichtat.core.models import Rect

HEIGHT = 32  # thu nhỏ vùng chữ về tối đa chiều cao này trước khi so
SAME_INK = 0.75  # từ mức này trở lên: chữ vẫn y nguyên
GONE_INK = 0.5  # dưới mức này: chữ đã mất hoặc đã thành chữ khác
CLEAR_INK = 30.0  # nét nổi hơn nền ít hơn mức này: chữ quá chìm, không tự kết luận là đã mất


@dataclass(frozen=True, slots=True)
class InkSignature:
    detail: np.ndarray  # nét chữ, float32
    mask: np.ndarray  # chỗ có nét, 0/1
    norm: float
    clear: bool
    rms: float = 0.0  # độ đậm nét trung bình trong mask (so độ chìm giữa các lần)


def _gray(frame: np.ndarray, rect: Rect) -> np.ndarray | None:
    fh, fw = frame.shape[:2]
    x0, y0 = max(0, rect.x), max(0, rect.y)
    x1, y1 = min(fw, rect.right), min(fh, rect.bottom)
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    patch = frame[y0:y1, x0:x1]
    scale = min(1.0, HEIGHT / (y1 - y0))
    if scale < 1.0:
        size = (max(6, round((x1 - x0) * scale)), max(6, round((y1 - y0) * scale)))
        patch = cv2.resize(patch, size, interpolation=cv2.INTER_AREA)
    if patch.ndim == 3:
        patch = cv2.cvtColor(np.ascontiguousarray(patch[:, :, :3]), cv2.COLOR_BGR2GRAY)
    return patch.astype(np.float32)


def _detail(gray: np.ndarray) -> np.ndarray:
    return gray - cv2.GaussianBlur(gray, (0, 0), 3)


def ink_signature(frame: np.ndarray, rect: Rect) -> InkSignature | None:
    """Gọi khi OCR vừa thấy chữ. `frame` BGR/BGRA/xám uint8, `rect` theo toạ độ khung hình."""
    gray = _gray(frame, rect)
    if gray is None:
        return None
    detail = _detail(gray)
    strength = np.abs(detail)
    core = strength > np.percentile(strength, 70)
    if not core.any():
        return None
    mask = cv2.dilate(core.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    norm = float(np.sqrt((detail * detail * mask).sum()))
    if norm < 1e-3:
        return None
    rms = norm / float(np.sqrt(mask.sum()))
    return InkSignature(detail, mask, norm, float(strength[core].mean()) >= CLEAR_INK, rms)


def ink_rms(sig: InkSignature, frame: np.ndarray, rect: Rect) -> float | None:
    """Độ đậm nét bây giờ ở đúng chỗ có nét của `sig` (cùng thang với sig.rms). Chữ còn mà bị
    bảng trong mờ 90% đè lên: nét vẫn giống hệt (ink_similarity ~0,94) nhưng rms chỉ còn ~0,1."""
    gray = _gray(frame, rect)
    if gray is None or gray.shape != sig.detail.shape:
        return None
    detail = _detail(gray)
    return float(np.sqrt((detail * detail * sig.mask).sum() / max(1.0, float(sig.mask.sum()))))


def ink_light(frame: np.ndarray, rect: Rect) -> float | None:
    """Độ sáng nền của vùng chữ (trung vị mức xám: nét chữ chiếm ít hơn nửa khung nên trung vị là
    nền). Cả màn tối đi (hộp thoại) thì nó tụt theo đúng tỉ lệ nét; chữ mờ dần hay bị bảng màu
    trong mờ đè lên thì nét tụt còn nền gần như giữ nguyên."""
    gray = _gray(frame, rect)
    return None if gray is None else float(np.median(gray))


def ink_similarity(sig: InkSignature, frame: np.ndarray, rect: Rect) -> float | None:
    """0 (không còn nét nào giống) đến 1 (y nguyên). Dò lệch tối đa 1 điểm ảnh, chịu được đảo màu
    (nút được chọn). None khi vùng không so được (đổi cỡ, ra ngoài khung)."""
    gray = _gray(frame, rect)
    if gray is None or gray.shape != sig.detail.shape:
        return None
    rows, cols = gray.shape
    big = cv2.copyMakeBorder(_detail(gray), 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    weighted = sig.detail * sig.mask
    best = 0.0
    for dy in range(3):
        for dx in range(3):
            part = big[dy : dy + rows, dx : dx + cols]
            energy = float((part * part * sig.mask).sum())
            if energy > 1e-6:
                best = max(best, abs(float((part * weighted).sum())) / (sig.norm * energy**0.5))
    return best


def ink_verdict(sig: InkSignature | None, frame: np.ndarray, rect: Rect) -> str:
    """'same', 'changed', 'gone' hoặc 'unsure' (cùng nghĩa với Presence của tracker)."""
    score = None if sig is None else ink_similarity(sig, frame, rect)
    if sig is None or score is None:
        return "unsure"
    if score >= SAME_INK:
        return "same"
    return "gone" if score < GONE_INK and sig.clear else "changed"


# Bộ đếm khung hình ở góc màn hình: "14.4 FPS", "136 FPS", "FPS: 60", OCR đọc lệch "FPs", "u3 FPS",
# "141 FPS>", "uS FPS", "Iao FPs". Laptop 25/12, Master Duel: luôn hiện, số đổi mỗi giây nên vùng
# chữ đổi tại chỗ và bị dịch đi dịch lại (phát lại vết B: 6 trong 7 lần đổi tại chỗ mới; sau hai bản
# đầu còn '141 FPS>' 54, 'uS FPS' 47, 'Iao FPs' 20 lần quét). Mẩu ngắn trước "FPS" là số đọc lệch,
# trừ khi là từ của nhãn cài đặt ("Max FPS", "Limit FPS"): những dòng đó vẫn được dịch.
_FPS_COUNTER = re.compile(
    r"[^\w\s]{0,2}(?:([\w.,]{1,5})\s*)?fps(?:\s*[:：]?\s*\d+(?:[.,]\d+)?)?[^\w\s]{0,2}",
    re.IGNORECASE,
)
_FPS_LABEL_WORDS = frozenset(
    "max min avg limit cap show target high low best mode lock unlock auto set".split()
)


def _is_fps_counter(text: str) -> bool:
    m = _FPS_COUNTER.fullmatch(text.strip())
    return m is not None and (m.group(1) or "").lower() not in _FPS_LABEL_WORDS


def worth_tracking(text: str, lang: str | None) -> bool:
    """Mẩu OCR có đáng theo dõi không: bỏ hạt sáng đọc thành '●', '中', 'N', số trơ trước khi đưa
    vào tracker (mỗi mẩu thành một vùng, tan sau 0,25 giây và lại kích hoạt quét đầy đủ; cảnh giả
    của thread nghiên cứu: số đoạn báo mới/đổi 2.273 -> 228). Trung, Nhật: giữ từ 1 chữ Hán/Kana;
    Hàn: giữ từ 1 âm tiết; tiếng khác cần từ 2 chữ cái."""
    if _is_fps_counter(text):
        return False
    cjk = sum("\u3040" <= ch <= "\u30ff" or "\u3400" <= ch <= "\u9fff" for ch in text)
    letters = sum(ch.isalpha() for ch in text)
    base = (lang or "").split("-")[0].lower()
    if not base or base in ("zh", "ja"):
        return cjk >= 1 or letters >= 2
    if base == "ko" and any("\uac00" <= ch <= "\ud7a3" for ch in text):
        return True  # "네", "왜" là câu trọn nghĩa
    return letters - cjk >= 2
