"""Cài đặt của app, lưu ở ~/.dichtat/settings.json.

Tệp hỏng hoặc sai kiểu dữ liệu không làm app dừng: trường sai dùng giá trị mặc định.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from dichtat.config import data_dir
from dichtat.core.models import Rect

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Settings:
    ocr_lang: str = "en"
    hotkey_select: str = "Ctrl+Alt+D"
    hotkey_repeat: str = "Ctrl+Alt+R"
    hotkey_overlay: str = "Ctrl+Alt+H"  # ẩn/hiện bản dịch đè lên chữ
    hotkey_watch: str = "Ctrl+Alt+W"  # bật/tắt tự đọc lại khi chữ đổi
    hotkey_window: str = "Ctrl+Alt+G"  # bật/tắt dịch cả cửa sổ game đang mở
    hotkey_voice: str = "Ctrl+Alt+V"  # bật/tắt dịch giọng nói (tiếng máy đang phát)
    hotkey_clipboard: str = "Ctrl+Alt+C"  # bật/tắt dịch chữ được chép (công cụ móc chữ)
    # Cổng dịch nội bộ cho mod XUnity.AutoTranslator (app/xunity_server.py), chỉ nghe trên máy.
    xunity_server: bool = False
    xunity_port: int = 17860
    show_overlay: bool = True
    overlay_mode: str = "replace"  # "replace" (che chữ gốc) | "bilingual" (dưới chữ gốc)
    overlay_opacity_pct: int = 92  # độ đậm của nền bản dịch
    overlay_font_max_px: int = 48  # chữ tự co cho vừa khung, không lớn hơn cỡ này
    overlay_font_min_px: int = 12  # và không nhỏ hơn cỡ này (nhỏ hơn thì dấu chồng dính nhau)
    overlay_font: str = "Segoe UI"  # phông chữ bản dịch và phụ đề (cần đủ dấu tiếng Việt)
    overlay_bold: bool = False  # in đậm bản dịch đè lên chữ
    overlay_bg: str = "blend"  # nền khi che chữ gốc: "blend" (hoà theo ảnh gốc) | "solid"
    text_style: str = "box"  # chữ song ngữ và phụ đề: "box" (nền tối) | "outline" (chữ viền)
    show_result_window: bool = False
    watch_interval_ms: int = 700
    window_interval_ms: int = 500  # nhịp quét cửa sổ game (quét đầy đủ, có OCR)
    window_min_call_ms: int = 4000  # khoảng cách tối thiểu giữa hai lượt gọi model
    pin_result: bool = True
    translator: str = "gemini"  # "gemini" | "mock"
    gemini_model: str = "gemini-3.5-flash-lite"
    # dùng khi model chính báo bận, hoặc hết lượt miễn phí trong ngày (hạn mức tính riêng model)
    gemini_fallback_model: str = "gemini-3.1-flash-lite"
    local_fallback: bool = True  # Gemini hết lượt/mất mạng: dịch bằng model trên máy (Ollama)
    ollama_model: str = "gemma4:e2b"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_threads: int = 2  # số luồng CPU cho Ollama; -1: để Ollama tự chọn (tốn CPU gấp đôi)
    auto_translate: bool = True
    # cách nghe: "whisper" (thu tiếng loa, Whisper trên máy) | "livecaptions" (Live Captions Win 11)
    voice_source: str = "whisper"
    # bộ nhận giọng: "sensevoice", "cohere-nano" hoặc model Whisper: tiny | base | small | medium |
    # large-v3-turbo
    # SenseVoice mặc định: trên laptop nhận mỗi câu ~0,1 s (Whisper small 3-4 s), CPU 2-12%.
    voice_model: str = "sensevoice"
    voice_lang: str = "auto"  # ngôn ngữ nói: "auto" (tự nhận) hoặc mã Whisper: en, ja, zh, ko...
    # Lọc nhạc nền trước khi tìm chỗ có lời thoại (model GTCRN 535 KB, tải lần đầu): nhạc game,
    # video to hơn giọng thì câu không bị bỏ. Âm đem đi nhận chữ vẫn là âm gốc.
    voice_denoise: bool = True
    # Nhận ra ai đang nói (model CAM++ 28 MB, tải lần đầu) để xưng hô đúng vai khi hai người nói
    # chuyện. Chỉ dùng khi dịch bằng model trên máy (Ollama).
    voice_speakers: bool = True
    # Phụ đề giọng nói hiện bản nháp của bộ dịch nhanh ngay khi nghe xong câu, bản dịch của bộ dịch
    # chính thay vào sau. Dùng chung model với fast_draft.
    voice_draft: bool = True
    # Dịch nháp dần trong lúc người ta còn đang nói, không đợi hết câu. Cần voice_draft; máy nhận
    # giọng chậm thì tự thôi.
    voice_live: bool = True
    # tự nhớ tên riêng (người, nơi, chiêu thức) model đã dịch, giữ cách viết thống nhất
    learn_names: bool = True
    # Đọc web: hiện ngay bản nháp của model dịch Firefox (chạy trên máy, tải ~32 MB lần đầu; Trung
    # giản thể, Nhật, Hàn qua tiếng Anh, thêm ~44 MB mỗi tiếng), bản dịch của bộ dịch chính thay
    # vào khi trang đứng yên.
    fast_draft: bool = True
    # Game, video: câu dài (lời thoại, phụ đề, nhiệm vụ) cũng hiện bản nháp đó trước. Công tắc
    # riêng, dùng chung model với fast_draft. Mặc định tắt: chữ trong game đổi thêm một lần (nháp
    # rồi bản chính) dễ thành cảm giác nhảy chữ; người dùng tự bật khi muốn thử.
    game_draft: bool = False
    # Truyện tranh (đọc web, vùng chọn): dò từng bong bóng thoại rồi mới đọc chữ, khi trang đứng
    # yên. Tải model 11 MB lần đầu bật.
    comic_mode: bool = False
    # Dịch cả cửa sổ (game, video): chỉ dịch phụ đề, tự tìm vùng phụ đề ở nửa dưới cửa sổ; chữ
    # menu, HUD ở chỗ khác bị bỏ qua. Cửa sổ trình duyệt cũng quét như game (không theo cuộn).
    subtitle_only: bool = False
    voice_show_original: bool = True  # phụ đề hiện cả câu gốc (nhỏ, mờ) phía trên bản dịch
    voice_font_px: int = 26
    subtitle_position: str = "bottom"  # "bottom" | "top"
    subtitle_opacity_pct: int = 62  # độ đậm nền phụ đề (kiểu nền tối)
    profile: str = "auto"  # hồ sơ game: "auto" (theo file .exe), "none", hoặc tên hồ sơ
    # Hồ sơ chưa có mô tả: gửi tên cửa sổ đang dịch làm ngữ cảnh (tên game giúp dịch sát hơn)
    hint_from_title: bool = True
    # Chọn vùng xong thì tự theo dõi vùng đó: chuyển cảnh, chữ đổi là đọc và dịch lại, chữ mất
    # thì bản dịch cũng mất (thử thật 24/12: chọn vùng một lần, chuyển cảnh chữ cũ vẫn nằm lại).
    watch_after_select: bool = True
    last_region: Rect | None = field(default=None)
    # Câu dịch một dòng dài hơn chữ gốc được dùng chỗ trống cùng khung thoại, nút để khỏi co nhỏ.
    # Mặc định tắt: chữ dịch khi đó dài hơn khung chữ gốc.
    use_spare_room: bool = False


def settings_path() -> Path:
    return data_dir() / "settings.json"


OLD_WINDOW_INTERVAL_MS = 800


def load_settings(path: Path | None = None) -> Settings:
    path = path or settings_path()
    s = Settings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return s
    except (OSError, ValueError) as e:
        log.warning("Không đọc được %s (%s), dùng cài đặt mặc định", path, e)
        return s
    if not isinstance(raw, dict):
        log.warning("%s không phải object JSON, dùng cài đặt mặc định", path)
        return s
    for f in fields(Settings):
        if f.name not in raw or f.name == "last_region":
            continue
        value = raw[f.name]
        default = getattr(s, f.name)
        if isinstance(value, type(default)) and (value or isinstance(value, bool)):
            setattr(s, f.name, value)
    s.last_region = _parse_rect(raw.get("last_region"))
    # 800 ms là mặc định cũ (không có ô chỉnh trong Cài đặt), lưu vào file theo mọi trường:
    # đổi sang mặc định mới để chuyển cảnh được đọc lại nhanh hơn.
    if raw.get("window_interval_ms") == OLD_WINDOW_INTERVAL_MS:
        s.window_interval_ms = Settings().window_interval_ms
    return s


def _parse_rect(value: object) -> Rect | None:
    if not isinstance(value, dict):
        return None
    try:
        nums = [value[k] for k in ("x", "y", "w", "h")]
    except KeyError:
        return None
    if not all(isinstance(n, int) and not isinstance(n, bool) for n in nums):
        return None
    if nums[2] <= 0 or nums[3] <= 0:
        return None
    return Rect(*nums)


def save_settings(s: Settings, path: Path | None = None) -> None:
    path = path or settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = asdict(s)
    data["last_region"] = asdict(s.last_region) if s.last_region else None
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)
