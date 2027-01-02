"""Dịch Tất - bản chạy thử S1: phím tắt chọn vùng, chụp, OCR, cửa sổ kết quả.

Chạy:
    python -m dichtat.app.snip_app               # mở app
    python -m dichtat.app.snip_app --self-test   # tự kiểm tra rồi thoát (in báo cáo)

Phím tắt mặc định (đổi trong ~/.dichtat/settings.json):
    Ctrl+Alt+D  chọn vùng mới để đọc chữ
    Ctrl+Alt+R  đọc lại vùng gần nhất (hữu ích khi hội thoại trong game đổi câu)
    Ctrl+Alt+H  ẩn/hiện bản dịch đè lên chữ
    Ctrl+Alt+W  bật/tắt tự đọc lại vùng khi chữ đổi
    Ctrl+Alt+G  bật/tắt dịch cả cửa sổ game đang mở (không cần khoanh vùng)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from functools import partial
from logging.handlers import RotatingFileHandler

import numpy as np
from PySide6.QtCore import QObject, QRect, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from dichtat.app import game_mod, mod_games, renpy_mod
from dichtat.app.card_polish import CardPolisher
from dichtat.app.clipboard_mode import ClipboardWatcher
from dichtat.app.history_dialog import HistoryDialog
from dichtat.app.key_dialog import KeyDialog, key_status
from dichtat.app.mod_games import ModGames
from dichtat.app.ocr_worker import (
    OcrResult,
    OcrWorker,
    TranslateQueue,
    TranslateResult,
    WorkerThread,
)
from dichtat.app.overlay_items import (
    build_overlay_items,
    items_for_regions,
)
from dichtat.app.profile_dialog import ProfileDialog
from dichtat.app.renpy_mod import RenpyGame
from dichtat.app.result_window import ResultWindow, exclude_widget_from_capture
from dichtat.app.settings import Settings, load_settings, save_settings
from dichtat.app.settings_dialog import SettingsDialog
from dichtat.app.single_instance import SingleInstance
from dichtat.app.trace import compose_overlay
from dichtat.app.tray import TrayIcon, app_icon
from dichtat.app.unity_games import UnityGame
from dichtat.app.voice_mode import SOURCE_TEXT, VoiceTranslator
from dichtat.app.window_mode import (
    BROWSER_EXES,
    FrameGrabber,
    MssGrabber,
    RegionTargetApi,
    WindowApi,
    WindowScanner,
    warm_up,
)
from dichtat.app.xunity_server import XUnityServer
from dichtat.config import data_dir
from dichtat.context.profiles import (
    DEFAULT_PROFILE_NAME,
    PROFILE_AUTO,
    PROFILE_NONE,
    GameProfile,
    ProfileStore,
    hint_from_window,
    resolve_profile,
)
from dichtat.context.window_topic import CHECK_S, TopicWatcher
from dichtat.core.models import ContentKind, Rect, Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.core.spot_language import AUTO
from dichtat.core.word_links import Links
from dichtat.engines.audio.speaker import SpeakerId
from dichtat.engines.ocr.base import OcrEngine
from dichtat.engines.ocr.spotter import LanguageSpotter
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.engines.translate.sentence_marks import EnglishMarks
from dichtat.platform.hotkey import GlobalHotkeys, format_hotkey, hotkey_label
from dichtat.render.overlay import DisplayMode, OverlayItem, OverlayWindow
from dichtat.render.screens import (
    QtScreen,
    ScreenMap,
    build_screen_maps,
    crop,
    physical_rect_to_logical,
    place_near,
    screen_containing,
)
from dichtat.render.selector import RegionSelector
from dichtat.render.subtitle import SubtitleWindow
from dichtat.render.text_style import usable_font
from dichtat.storage.db import Database
from dichtat.version import __version__, version_text

log = logging.getLogger("dichtat.snip")

# Tên hiển thị cho các thẻ ngôn ngữ OCR thường gặp
LANG_NAMES = {
    AUTO: "Tự nhận",
    "en": "Tiếng Anh",
    "ja": "Tiếng Nhật",
    "zh": "Tiếng Trung giản thể",
    "zh-tw": "Tiếng Trung phồn thể",
    "ko": "Tiếng Hàn",
    "vi": "Tiếng Việt",
}


# ----------------------------------------------------------------- nền tảng


class ScreenGrabber:
    """Chụp màn hình bằng mss. Chỉ dùng từ luồng giao diện (mss gắn với luồng tạo ra nó)."""

    def __init__(self) -> None:
        import mss

        self._sct = mss.MSS()

    def virtual_rect(self) -> Rect:
        m = self._sct.monitors[0]
        return Rect(m["left"], m["top"], m["width"], m["height"])

    def grab_all(self) -> tuple[np.ndarray, Rect]:
        rect = self.virtual_rect()
        return self.grab(rect), rect

    def grab(self, rect: Rect) -> np.ndarray:
        clip = self.virtual_rect().intersection(rect)
        if clip is None:
            raise ValueError("Vùng đã chọn nằm ngoài màn hình (màn hình có thể đã bị rút ra)")
        shot = self._sct.grab({"left": clip.x, "top": clip.y, "width": clip.w, "height": clip.h})
        return np.array(shot, dtype=np.uint8)

    def close(self) -> None:
        self._sct.close()


def current_screen_maps(app: QApplication) -> list[ScreenMap]:
    qt = []
    for s in app.screens():
        g = s.geometry()
        qt.append(
            QtScreen(s.name(), Rect(g.x(), g.y(), g.width(), g.height()), s.devicePixelRatio())
        )
    monitors: list[tuple[str, Rect]] = []
    if sys.platform == "win32":
        from dichtat.platform.win32 import list_monitors

        try:
            monitors = [(m.name, m.rect) for m in list_monitors()]
        except OSError:
            log.exception("Không liệt kê được màn hình qua Win32")
    return build_screen_maps(qt, monitors)


# Chữ Nhật, Trung, Hàn đọc bằng RapidOCR (chạy trên máy, không cần cài gói ngôn ngữ
# Windows bằng quyền admin, đọc chữ CJK tốt). Tiếng Anh và các tiếng khác dùng Windows OCR.
# Mở app xong chừng này mới nạp sẵn bộ dịch nháp, để cửa sổ hiện ra trước.
DRAFT_PRELOAD_MS = 1500
POLISH_IDLE_S = 120.0  # dịch lại lá bài khi không ai dùng máy chừng này
CJK_LANGS = ("ja", "zh", "zh-tw", "ko")


def default_ocr_factory(lang: str) -> OcrEngine:
    if (lang or "").lower() in CJK_LANGS:
        from dichtat.engines.ocr.rapid_ocr import RapidOcr, is_available

        if is_available():
            return RapidOcr(lang)
        log.warning("Chưa cài RapidOCR, thử Windows OCR cho %s", lang)
    from dichtat.engines.ocr.windows_ocr import WindowsOcr

    return WindowsOcr(lang)


def available_ocr_langs() -> list[str]:
    """Mã ngôn ngữ app (en, ja, zh...) đọc được: gói Windows OCR đã cài + RapidOCR."""
    langs: list[str] = []
    if sys.platform == "win32":
        from dichtat.engines.ocr.windows_ocr import WindowsOcr, app_lang_from_tag

        try:
            langs = [app_lang_from_tag(t) for t in WindowsOcr.available_languages()]
        except Exception:  # noqa: BLE001
            log.exception("Không đọc được danh sách ngôn ngữ OCR")
    else:
        langs = ["en"]
    from dichtat.engines.ocr.rapid_ocr import is_available

    if is_available():
        langs += [*CJK_LANGS, AUTO]
    return list(dict.fromkeys(langs)) or ["en"]


def scan_min_call_s(s: Settings) -> float:
    """Khoảng cách tối thiểu giữa hai lượt dịch khi quét (cả cửa sổ, vùng chọn): theo Cài đặt
    với Gemini (giới hạn lượt miễn phí); bộ dịch trên máy thì 0,5 s để đọc truyện không phải
    chờ 4 s mỗi đợt."""
    if s.translator == "ollama":
        return min(s.window_min_call_ms / 1000, 0.5)
    return s.window_min_call_ms / 1000


def live_min_call_s(s: Settings) -> float:
    """Khoảng cách tối thiểu giữa hai lượt dịch của phụ đề (giọng nói, clipboard).

    Người nghe hội thoại hay bấm qua từng câu thoại: chờ 4 s như chế độ cả cửa sổ thì phụ đề
    trễ thấy rõ. 2 s/lượt vẫn dưới giới hạn mỗi phút của bản miễn phí; vượt thì RateGate tự
    lùi theo retryDelay của Gemini. Ai đặt thấp hơn trong Cài đặt thì theo Cài đặt. Bộ dịch
    trên máy (Ollama) không có giới hạn lượt: chỉ giãn 0,3 s để gom câu đến sát nhau.
    """
    if s.translator == "ollama":
        return min(s.window_min_call_ms / 1000, 0.3)
    return min(s.window_min_call_ms / 1000, 2.0)


def build_translator(name: str, settings: Settings) -> Translator:
    if name == "mock":
        from dichtat.engines.translate.mock import MockTranslator

        return MockTranslator()
    from dichtat.engines.translate.ollama import FallbackTranslator, OllamaTranslator

    def local() -> OllamaTranslator:
        return OllamaTranslator(
            model=settings.ollama_model,
            base_url=settings.ollama_url,
            num_thread=settings.ollama_threads,
        )

    if name == "ollama":
        return local()
    if name == "gemini":
        from dichtat.engines.translate.gemini import GeminiTranslator

        try:
            gemini = GeminiTranslator(
                model=settings.gemini_model, fallback_model=settings.gemini_fallback_model
            )
        except TranslationError:
            if not settings.local_fallback:
                raise
            log.warning("Chưa dùng được Gemini (thiếu key?), dịch bằng model trên máy")
            return local()
        return FallbackTranslator(gemini, local()) if settings.local_fallback else gemini
    raise TranslationError(f"Bộ dịch không hỗ trợ: {name}")


def default_db() -> Database:
    data_dir().mkdir(parents=True, exist_ok=True)
    return Database(data_dir() / "dichtat.sqlite3")


def prune_database(db: Database, keep_history: int = 20_000) -> None:
    """Gọi lúc mở app: lịch sử dịch chỉ giữ các dòng mới nhất, tránh file dữ liệu phình mãi."""
    try:
        removed = db.history_prune(keep_history)
        if removed:
            log.info("Đã dọn %d dòng lịch sử dịch cũ", removed)
    except Exception:  # noqa: BLE001 - dọn dẹp lỗi không được chặn việc mở app
        log.exception("Không dọn được lịch sử dịch")


# ----------------------------------------------------------------- điều khiển


def default_audio_source():  # noqa: ANN201
    from dichtat.engines.audio.capture import LoopbackSource

    return LoopbackSource()


class SnipController(QObject):
    """Nối phím tắt, màn chọn vùng, luồng OCR và cửa sổ kết quả."""

    status = Signal(str)
    overlay_toggled = Signal(bool)
    watch_toggled = Signal(bool)
    window_toggled = Signal(bool)
    voice_toggled = Signal(bool)
    clip_toggled = Signal(bool)
    xunity_toggled = Signal(bool)
    mod_changed = Signal(bool, str)  # mod trong Master Duel: đã cài hay chưa, câu báo kết quả
    _mod_done = Signal(str, str)
    _ocr_requested = Signal(int, object, str)

    def __init__(
        self,
        app: QApplication,
        settings: Settings,
        grabber: ScreenGrabber,
        ocr_factory: Callable[[str], OcrEngine] = default_ocr_factory,
        screen_maps: Callable[[], list[ScreenMap]] | None = None,
        save: Callable[[Settings], None] = save_settings,
        translator_factory: Callable[[str], Translator] | None = None,
        db_factory: Callable[[], Database] = default_db,
        window_api: WindowApi | None = None,
        window_grab_factory: Callable[[], FrameGrabber] = MssGrabber,
        window_countdown_ms: int = 300,
        window_wait_s: float = 60.0,
        profile_store: ProfileStore | None = None,
        voice: VoiceTranslator | None = None,
        clip: VoiceTranslator | None = None,
        draft_factory: Callable[[str], Translator | None] | None = None,
        spotter: Callable[[np.ndarray], str | None] | None = None,
    ) -> None:
        super().__init__()
        self._app = app
        self._spotter = spotter or LanguageSpotter()
        self._spotted = ""  # tiếng màn hình nhận ra lần gần nhất khi để "Tự nhận"
        self.settings = settings
        self.profiles = profile_store or ProfileStore(data_dir() / "profiles")
        self._source_hwnd = 0  # cửa sổ game lúc bấm phím chọn vùng (để chọn hồ sơ)
        self._last_profile = ""
        self._grabber = grabber
        self._screen_maps = screen_maps or (lambda: current_screen_maps(app))
        self._save = save
        self._req_id = 0
        self._tr_id = 0
        self._region: Rect | None = settings.last_region
        self._pending_shot: tuple[np.ndarray, Rect] | None = None
        self._shown_region: Rect = settings.last_region or Rect(0, 0, 0, 0)
        self._last_ocr: OcrResult | None = None
        self._tr_source: tuple[OcrResult, Rect] | None = None
        self._inflight_since: float | None = None  # đang đọc/dịch: chế độ theo dõi chờ

        self.overlay = OverlayWindow(mode=DisplayMode.REPLACE)
        self._apply_view(settings)
        self._flash_token = 0
        # Vùng chọn đang được quét liên tục (dùng chung bộ quét với dịch cả cửa sổ)
        self._region_on = False

        self.selector = RegionSelector(self)
        self.selector.selected.connect(self._on_selected)
        self.selector.cancelled.connect(lambda: self.status.emit("Đã huỷ chọn vùng"))

        tr_factory = translator_factory or (lambda name: build_translator(name, self.settings))
        self._workers = WorkerThread(OcrWorker(ocr_factory, tr_factory, db_factory, self._spotter))
        w = self._workers.worker
        self._ocr_requested.connect(w.recognize)
        self._translations = TranslateQueue(w)
        self._translations.warmup(settings.translator)
        w.ocr_done.connect(self._on_ocr_done)
        w.ocr_failed.connect(self._on_ocr_failed)
        w.translate_done.connect(self._on_translate_done)
        w.translate_failed.connect(self._on_translate_failed)

        self.window_scanner = WindowScanner(
            ocr_factory,
            tr_factory,
            db_factory,
            grab_factory=window_grab_factory,
            window_api=window_api,
            interval_ms=settings.window_interval_ms,
            min_call_s=settings.window_min_call_ms / 1000,
            draft_factory=draft_factory or self._draft_translator,
            comic_provider=self._comic_detector,
            box_reader_provider=self._manga_reader,
            spotter_factory=lambda: self._spotter,
        )
        ws = self.window_scanner
        if draft_factory is None:  # bản thật; model chỉ tải khi gặp phụ đề tiếng Anh chạy chữ
            ws.caption_marks = EnglishMarks()
            ws.links_provider = self._ready_links
        ws.regions_changed.connect(self._render_window)
        ws.active_changed.connect(self._on_window_active)
        ws.notice.connect(self._on_window_notice)
        ws.finished.connect(self._on_window_finished)
        ws.language_spotted.connect(self._on_language_spotted)
        ws.topic_changed.connect(self._on_topic_changed)
        # Dịch giọng nói không gắn với cửa sổ nào: xem tên cửa sổ đang mở để biết đã đổi video.
        self._voice_topics: dict[int, TopicWatcher] = {}
        self._voice_topic_timer = QTimer(self)
        self._voice_topic_timer.setInterval(int(CHECK_S * 1000))
        self._voice_topic_timer.timeout.connect(self._look_voice_topic)
        self._window_on = False
        self._window_browser = False  # cửa sổ đang dịch là trình duyệt (đọc web: theo cuộn)
        self._window_active = False  # đích đang quét (game hoặc vùng chọn) đang hiện
        self._window_notice: tuple[str, bool, float] | None = None
        self._window_countdown_ms = window_countdown_ms  # đợi trước lần xem cửa sổ đầu tiên
        self._window_wait_s = window_wait_s  # đợi người dùng chuyển sang game tối đa bấy lâu
        self._countdown_token = 0

        self._db_factory = db_factory
        self._history_db: Database | None = None
        self._stt = None  # bộ nhận giọng, giữ lại giữa các lần bật để khỏi nạp model lại
        self._denoise_failed = False  # đã thử tải model lọc nhạc mà không được (mất mạng...)
        # bộ dịch nháp khi đọc web theo tiếng nguồn (nạp model một lần mỗi tiếng)
        self._drafts: dict[str, Translator] = {}
        self._drafts_lock = threading.Lock()  # luồng quét màn hình và luồng nghe dùng chung
        self._comic = None  # bộ cấp model dò bong bóng thoại (tạo khi bật lần đầu)
        self._manga = None  # bộ cấp model đọc chữ truyện Nhật (tạo khi đọc truyện Nhật lần đầu)
        self.voice = voice or VoiceTranslator(
            source_factory=default_audio_source,
            engine_factory=self._voice_engine,
            translator_factory=tr_factory,
            db_factory=db_factory,
            segmenter_factory=self._voice_segmenter,
            min_call_s=self._clip_min_call_s(settings),
            speaker_id=SpeakerId(),
            draft_factory=lambda lang: self._load_draft(lang, spoken=True),
        )
        if draft_factory is None:
            QTimer.singleShot(DRAFT_PRELOAD_MS, self._preload_draft)
        self.voice.line_drafted.connect(self._on_voice_drafted)
        self.voice.line_heard.connect(self._on_voice_heard)
        self.voice.line_live.connect(self._on_voice_live)
        self.voice.line_joined.connect(self._on_voice_joined)
        self.voice.line_translated.connect(self._on_voice_translated)
        self.voice.notice.connect(self._on_voice_notice)
        self.voice.state_changed.connect(self._on_voice_state)
        self.voice.finished.connect(self._on_voice_finished)
        self._voice_on = False
        self.subtitles = SubtitleWindow(settings.voice_font_px, settings.voice_show_original)
        self._apply_subtitle_style(settings)

        # Dịch clipboard: cùng hàng dịch và khung phụ đề với giọng nói, nguồn là chữ được chép.
        self.clip = clip or VoiceTranslator(
            source_factory=default_audio_source,
            engine_factory=self._voice_engine,
            translator_factory=tr_factory,
            db_factory=db_factory,
            min_call_s=self._clip_min_call_s(settings),
            label="Clipboard",
        )
        self.clip.line_heard.connect(self._on_clip_heard)
        self.clip.line_translated.connect(self._on_clip_translated)
        self.clip.notice.connect(self._on_clip_notice)
        self.clip.finished.connect(self._on_clip_finished)
        self.clip_watcher = ClipboardWatcher(app.clipboard(), parent=self)
        self.clip_watcher.text_copied.connect(self._on_clip_text)
        self.clip_watcher.skipped.connect(self.status.emit)
        self._clip_on = False

        self._tr_factory = tr_factory
        self._xunity: XUnityServer | None = None
        self._polisher: CardPolisher | None = None
        self._xunity_ctx: TranslationContext | None = None
        self._mod_busy = False
        self._mod_done.connect(self._on_mod_done)
        if settings.xunity_server:
            self._start_xunity()

        self.result = ResultWindow(
            pinned=settings.pin_result,
            translator=settings.translator,
            auto_translate=settings.auto_translate,
        )
        self.result.reread_requested.connect(self.repeat_region)
        self.result.translate_requested.connect(self._translate)
        self.result.pin_changed.connect(self._on_pin_changed)
        self.result.translator_changed.connect(self._on_translator_changed)
        self.result.auto_changed.connect(self._on_auto_changed)

    # ----- hành động -----
    def select_region(self) -> None:
        if self.selector.active:
            return
        self.stop_window()
        # Lớp chữ của vùng cũ không được nằm đè lên màn chọn vùng; chọn xong vùng mới tự quét.
        self.stop_region_scan()
        self._ensure_visible_output()
        self._remember_game_window()
        try:
            shot, origin = self._grabber.grab_all()
            maps = self._screen_maps()
        except Exception as e:  # noqa: BLE001
            log.exception("Chụp màn hình lỗi")
            self.status.emit(f"Không chụp được màn hình: {e}")
            return
        self._pending_shot = (shot, origin)
        self.selector.start(shot, origin, maps)
        self.status.emit("Kéo chuột để chọn vùng chữ")

    def repeat_region(self) -> None:
        if self._region is None:
            self.status.emit("Chưa có vùng nào. Bấm chọn vùng trước.")
            return
        self.stop_window()
        self._ensure_visible_output()
        self._remember_game_window()
        if self._region_on:
            self.start_region_scan(self._region)  # đọc lại cả vùng từ đầu
            return
        try:
            image = self._grabber.grab(self._region)
        except Exception as e:  # noqa: BLE001
            log.exception("Chụp vùng lỗi")
            self.status.emit(f"Không chụp được vùng cũ: {e}")
            return
        self._run_ocr(self._region, image)

    # ----- hồ sơ game -----
    def _remember_game_window(self) -> None:
        """Ghi lại cửa sổ đang được chọn (game) để chọn hồ sơ. Bỏ qua cửa sổ của chính app."""
        try:
            api = self.window_scanner.api
            hwnd = api.foreground_window()
            if hwnd and not api.is_own(hwnd):
                self._source_hwnd = hwnd
        except Exception as e:  # noqa: BLE001 - không phải Windows, cửa sổ vừa đóng...
            log.debug("Không đọc được cửa sổ đang chọn: %s", e)

    def game_exe(self, hwnd: int | None = None) -> str:
        """Tên file .exe của game gần nhất (cửa sổ lúc chọn vùng / đang dịch cả cửa sổ)."""
        if hwnd is None:
            hwnd = self.window_scanner.hwnd if self._window_on else self._source_hwnd
        if not hwnd:
            return ""
        try:
            return self.window_scanner.api.exe_name(hwnd)
        except Exception as e:  # noqa: BLE001 - cửa sổ đã đóng, không phải Windows
            log.debug("Không đọc được tên file game: %s", e)
            return ""

    def current_profile(self, hwnd: int | None = None) -> GameProfile:
        hwnd = self._source_hwnd if hwnd is None else hwnd
        exe = self.game_exe(hwnd) if hwnd and self.settings.profile == PROFILE_AUTO else ""
        profile = resolve_profile(self.profiles, self.settings.profile, exe)
        if profile.name != self._last_profile:
            self._last_profile = profile.name
            log.info("Dùng hồ sơ %r (game: %s)", profile.name, exe or "?")
        return profile

    def profile_context(self, lang: str | None, hwnd: int | None = None) -> TranslationContext:
        """Ngữ cảnh dịch theo hồ sơ đang dùng, kèm các tùy chọn dịch trong Cài đặt."""
        ctx = self.current_profile(hwnd).context(lang)
        return replace(ctx, learn_names=self.settings.learn_names)

    def window_context(self, hwnd: int | None, lang: str | None) -> TranslationContext:
        """Ngữ cảnh dịch cho chữ trong cửa sổ hwnd: hồ sơ game, thêm tên cửa sổ nếu hồ sơ trống."""
        ctx = self.profile_context(lang, hwnd)
        if ctx.content_hint or not hwnd or not self.settings.hint_from_title:
            return ctx
        try:
            title = self.window_scanner.api.title(hwnd)
        except Exception as e:  # noqa: BLE001 - cửa sổ đã đóng, không phải Windows
            log.debug("Không đọc được tên cửa sổ: %s", e)
            title = ""
        hint = hint_from_window(title, self.game_exe(hwnd))
        return replace(ctx, content_hint=hint) if hint else ctx

    def _on_topic_changed(self) -> None:
        """Cửa sổ đang dịch đã sang video, trang khác: tên cửa sổ gửi kèm cũng phải là tên mới."""
        if self._window_on or self._region_on:
            ws = self.window_scanner
            ws.set_context(self.window_context(ws.hwnd or self._source_hwnd, self._scan_lang()))

    def set_profile(self, choice: str) -> None:
        """choice: "auto", "none" hoặc tên hồ sơ."""
        if not choice or choice == self.settings.profile:
            return
        self.settings.profile = choice
        self._persist()
        self.profiles_changed()

    def profiles_changed(self) -> None:
        """Sau khi sửa hồ sơ hoặc đổi lựa chọn: luồng dịch cả cửa sổ dùng hồ sơ mới ngay."""
        if self._window_on or self._region_on:
            self._restart_window()
        if self._voice_on:
            self.voice.set_context(self._voice_context())
        if self._clip_on:
            self.clip.set_context(self.profile_context(None))
        if self._xunity is not None:
            self._xunity_ctx = self._mod_context()

    def _restart_window(self) -> None:
        if self._region_on and self._region is not None:
            self.start_region_scan(self._region)
            return
        hwnd = self.window_scanner.hwnd
        lang = self._scan_lang()
        ctx = self.window_context(hwnd, lang)
        self.window_scanner.gate.min_interval_s = scan_min_call_s(self.settings)
        subs_only = self.settings.subtitle_only
        self.window_scanner.game_draft = self.settings.game_draft
        self.window_scanner.use_spare_room = self.settings.use_spare_room
        self.window_scanner.start(
            hwnd,
            lang,
            self.settings.translator,
            ctx,
            follow_scroll=self._window_browser and not subs_only,
            subtitles=subs_only,
            spot=self._auto_lang,
        )

    def set_lang(self, lang: str) -> None:
        if lang and lang != self.settings.ocr_lang:
            self.settings.ocr_lang = lang
            self._persist()
            if self._window_on or self._region_on:
                self._restart_window()  # đang quét thì đọc theo tiếng mới ngay

    @property
    def _auto_lang(self) -> bool:
        return self.settings.ocr_lang == AUTO

    def _scan_lang(self) -> str:
        """Tiếng để quét: tiếng đã chọn, hoặc tiếng vừa nhận ra khi để "Tự nhận" ("": chưa biết)."""
        return self._spotted if self._auto_lang else self.settings.ocr_lang

    def _on_language_spotted(self, lang: str) -> None:
        if not self._auto_lang or not (self._window_on or self._region_on):
            return
        self._spotted = lang
        self._clear_overlay()
        self._restart_window()
        self.status.emit(
            f"Màn hình là {LANG_NAMES.get(lang, lang).lower()}, đang đọc theo tiếng này"
        )

    def _apply_view(self, s: Settings) -> None:
        try:
            self.overlay.mode = DisplayMode(s.overlay_mode)
        except ValueError:
            self.overlay.mode = DisplayMode.REPLACE
        self.overlay.opacity = max(0.3, min(1.0, s.overlay_opacity_pct / 100))
        self.overlay.max_font_px = float(max(10, min(72, s.overlay_font_max_px)))
        self.overlay.min_font_px = float(max(9, min(24, s.overlay_font_min_px)))
        self.overlay.text_style = s.text_style
        self.overlay.bg_mode = s.overlay_bg
        self.overlay.set_font(usable_font(s.overlay_font), s.overlay_bold)
        if hasattr(self, "subtitles"):
            self._apply_subtitle_style(s)

    def _apply_subtitle_style(self, s: Settings) -> None:
        self.subtitles.apply_style(
            s.voice_font_px,
            s.voice_show_original,
            family=usable_font(s.overlay_font),
            bold=True,
            text_style=s.text_style,
            bg_opacity_pct=s.subtitle_opacity_pct,
            position=s.subtitle_position,
        )

    def apply_settings(self, new: Settings) -> None:
        """Áp dụng cài đặt mới ngay (từ cửa sổ Cài đặt). Phím tắt do cửa sổ chính đăng ký lại."""
        old = self.settings
        tr_fields = (
            "translator",
            "gemini_model",
            "gemini_fallback_model",
            "local_fallback",
            "ollama_model",
            "ollama_url",
        )
        tr_changed = any(getattr(old, f) != getattr(new, f) for f in tr_fields)
        self.settings = new
        self._apply_view(new)
        self.window_scanner.gate.min_interval_s = scan_min_call_s(new)
        self.voice.gate.min_interval_s = self._clip_min_call_s(new)
        self.clip.gate.min_interval_s = self._clip_min_call_s(new)
        self._persist()
        if tr_changed:
            self.result.set_translator(new.translator)
            self.reset_translators()
            if self._window_on or self._region_on:  # luồng dịch giữ bộ dịch cũ: khởi động lại
                self._restart_window()
        elif old.subtitle_only != new.subtitle_only and self._window_on and not self._region_on:
            self._restart_window()
        voice_changed = tr_changed or any(
            getattr(old, f) != getattr(new, f)
            for f in ("voice_model", "voice_lang", "voice_source", "voice_speakers")
        )
        if self._voice_on and voice_changed:
            self.stop_voice()
            self.start_voice()
        if self._clip_on and tr_changed:
            self.stop_clipboard()
            self.start_clipboard()
        if self._xunity is not None and tr_changed:
            self._stop_xunity()
            self._start_xunity()
        ctx_fields = ("learn_names", "hint_from_title")
        if not tr_changed and any(getattr(old, f) != getattr(new, f) for f in ctx_fields):
            self.profiles_changed()  # các chế độ đang chạy dùng ngữ cảnh mới
        self.status.emit("Đã lưu và áp dụng cài đặt")

    def reset_translators(self) -> None:
        """Sau khi nhập key mới hoặc đổi model."""
        if self._xunity is not None:
            self._stop_xunity()
            self._start_xunity()
        self._translations.reset()
        self._translations.warmup(self.settings.translator)

    @property
    def watching(self) -> bool:
        return self._region_on

    def set_watch(self, on: bool) -> None:
        if on == self.watching:
            return
        if on:
            if self._region is None:
                self.status.emit("Chọn vùng trước rồi mới bật tự đọc lại.")
                self.watch_toggled.emit(False)
                return
            self.start_region_scan(self._region)
        else:
            self.stop_region_scan()

    def start_region_scan(self, region: Rect) -> bool:
        """Quét liên tục vùng đã chọn bằng bộ quét cả cửa sổ: chữ đổi, trang cuộn, sang
        chương mới đều tự đọc và dịch lại; chữ biến mất thì bản dịch của nó xoá ngay."""
        self.stop_window()
        self._ensure_visible_output()
        self._countdown_token += 1
        owner = self._window_under(region)
        api = self.window_scanner.api
        target = RegionTargetApi(api, region, owner)
        lang = self._scan_lang()
        ctx = self.window_context(owner or self._source_hwnd, lang)
        try:
            exe = api.exe_name(owner) if owner else ""
        except OSError:
            exe = ""
        self._clear_overlay()
        self._window_notice = None
        self._region_on = True
        self._window_active = False
        self.window_scanner.gate.min_interval_s = scan_min_call_s(self.settings)
        self.window_scanner.start(
            owner,
            lang,
            self.settings.translator,
            ctx,
            target=target,
            follow_scroll=True,
            spot=self._auto_lang,
        )
        log.info(
            "Bật quét vùng %dx%d tại (%d, %d) trên %s",
            region.w,
            region.h,
            region.x,
            region.y,
            exe or "màn hình",
        )
        self.status.emit("Đang quét vùng: trang cuộn, đổi chữ là tự đọc và dịch lại")
        self.watch_toggled.emit(True)
        return True

    def stop_region_scan(self, reason: str = "") -> None:
        if not self._region_on:
            return
        self._region_on = False
        self._window_active = False
        self.window_scanner.stop()
        self._clear_overlay()
        log.info("Tắt quét vùng%s", f": {reason}" if reason else "")
        self.status.emit(reason or "Đã tắt tự đọc lại vùng")
        self.watch_toggled.emit(False)

    def _window_under(self, region: Rect) -> int:
        """Cửa sổ (không phải của app) nằm dưới giữa vùng chọn; không có thì cửa sổ lúc bấm
        phím chọn vùng. 0 nếu không biết (không phải Windows)."""
        hwnd = 0
        try:
            from dichtat.platform import win32

            hwnd = win32.window_at(region.x + region.w // 2, region.y + region.h // 2)
            if hwnd and self.window_scanner.api.is_own(hwnd):
                hwnd = 0
        except Exception as e:  # noqa: BLE001 - không phải Windows
            log.debug("Không tìm được cửa sổ dưới vùng chọn: %s", e)
            hwnd = 0
        return hwnd or self._source_hwnd

    def toggle_watch(self) -> None:
        self.set_watch(not self.watching)

    def set_overlay(self, on: bool) -> None:
        if on == self.settings.show_overlay:
            return
        self.settings.show_overlay = on
        self._persist()
        scanning = self._window_on or self._region_on
        if on and self.overlay._items and (not scanning or self._window_active):
            self.overlay.show()
        elif not on:
            self.overlay.hide()
        self.status.emit("Hiện bản dịch đè lên chữ" if on else "Đã ẩn bản dịch đè lên chữ")
        self.overlay_toggled.emit(on)

    def toggle_overlay(self) -> None:
        self.set_overlay(not self.settings.show_overlay)

    def _ensure_visible_output(self) -> None:
        """Bật một chế độ dịch mà bản dịch đè và cửa sổ kết quả đều tắt thì dịch xong cũng không
        hiện gì: người dùng từng lỡ ẩn bản dịch (phím ẩn/hiện) rồi tưởng app không dịch.
        Khi đó hiện lại bản dịch đè và báo rõ."""
        if self.settings.show_overlay or self.settings.show_result_window:
            return
        log.info("Bản dịch đè và cửa sổ kết quả đều đang tắt: hiện lại bản dịch đè")
        self.set_overlay(True)
        self.status.emit(
            f"Bản dịch đang bị ẩn ({hotkey_label(self.settings.hotkey_overlay)}) nên đã hiện lại"
        )

    def set_show_result_window(self, on: bool) -> None:
        self.settings.show_result_window = on
        self._persist()
        if on:
            self._show_result_window(self._shown_region)
        else:
            self.result.hide()

    # ----- dịch cả cửa sổ -----
    @property
    def window_mode(self) -> bool:
        return self._window_on

    def start_window(self, hwnd: int | None = None) -> bool:
        """Bắt đầu dịch cả cửa sổ.

        hwnd=None: lấy cửa sổ đang được chọn (game), trừ cửa sổ của chính app.
        hwnd cho sẵn (bài thử e2e): dùng đúng cửa sổ đó.
        """
        self._countdown_token += 1
        api = self.window_scanner.api
        try:
            picked = hwnd is None
            hwnd = hwnd or api.foreground_window()
            own = picked and bool(hwnd) and api.is_own(hwnd)
            title = api.title(hwnd) if hwnd else ""
        except OSError as e:
            log.exception("Không đọc được cửa sổ đang chọn")
            self.status.emit(f"Không đọc được cửa sổ game: {e}")
            self.window_toggled.emit(False)
            return False
        if not hwnd or own:
            log.info("Không bật dịch cả cửa sổ: cửa sổ đang chọn %s", "của app" if own else "trống")
            self.status.emit(
                f"Chuyển vào cửa sổ game rồi bấm {format_hotkey(self.settings.hotkey_window)}."
            )
            self.window_toggled.emit(False)
            return False
        self.set_watch(False)
        self.selector.cancel()
        self._clear_overlay()
        self._ensure_visible_output()
        self._window_notice = None
        self._window_on = True
        self._window_active = False
        lang = self._scan_lang()
        profile = self.current_profile(hwnd)
        ctx = self.window_context(hwnd, lang)
        try:
            exe = api.exe_name(hwnd).lower()
        except OSError:
            exe = ""
        self.window_scanner.gate.min_interval_s = scan_min_call_s(self.settings)
        # Chỉ dịch phụ đề: trình duyệt đang chiếu video cũng quét như game, không theo cuộn trang.
        subs_only = self.settings.subtitle_only
        self._window_browser = exe in BROWSER_EXES
        self.window_scanner.game_draft = self.settings.game_draft
        self.window_scanner.use_spare_room = self.settings.use_spare_room
        self.window_scanner.start(
            hwnd,
            lang,
            self.settings.translator,
            ctx,
            follow_scroll=exe in BROWSER_EXES and not subs_only,
            subtitles=subs_only,
            spot=self._auto_lang,
        )
        log.info("Bật dịch cả cửa sổ: %r (%s, hwnd=%s, hồ sơ %r)", title, exe, hwnd, profile.name)
        note = "" if profile.builtin else f" (hồ sơ {profile.name})"
        self.status.emit(f"Đang dịch cả cửa sổ: {title or hwnd}{note}")
        self.window_toggled.emit(True)
        return True

    def stop_window(self, reason: str = "") -> None:
        self._countdown_token += 1
        if not self._window_on:
            return
        self._window_on = False
        self._window_active = False
        self.window_scanner.stop()
        self._clear_overlay()
        log.info("Tắt dịch cả cửa sổ%s", f": {reason}" if reason else "")
        self.status.emit(reason or "Đã tắt dịch cả cửa sổ")
        self.window_toggled.emit(False)

    def run_window_test(self, exe: str, seconds: float, on_done: Callable[[], None]) -> bool:
        """Bài thử không cần ai bấm: dịch cả cửa sổ của chương trình `exe` (vd. masterduel.exe)
        trong `seconds` giây kể cả khi nó không được chọn, rồi tắt và gọi `on_done`.
        Dùng kèm DICHTAT_TRACE để ghi vết màn hình game đang mở."""
        from dichtat.platform import win32

        exe = exe.lower()
        try:
            hwnd = next(
                (w.hwnd for w in win32.list_windows() if win32.window_exe_name(w.hwnd) == exe), 0
            )
        except OSError as e:
            log.warning("Thử dịch cả cửa sổ: không liệt kê được cửa sổ: %s", e)
            hwnd = 0
        if not hwnd:
            log.warning("Thử dịch cả cửa sổ: không thấy cửa sổ của %s", exe)
            on_done()
            return False
        self.window_scanner.follow_focus = False
        if not self.start_window(hwnd):
            self.window_scanner.follow_focus = True
            on_done()
            return False
        log.info("Thử dịch cả cửa sổ %s trong %.0f s", exe, seconds)

        def finish() -> None:
            self.stop_window("Hết giờ thử dịch cả cửa sổ")
            self.window_scanner.follow_focus = True
            on_done()

        QTimer.singleShot(int(seconds * 1000), finish)
        return True

    def toggle_window(self) -> None:
        if self._window_on:
            self.stop_window()
        else:
            self.start_window()

    def _game_candidate(self) -> int:
        """Cửa sổ đang được chọn nếu có thể là game: không phải của app, thanh tác vụ, nền."""
        api = self.window_scanner.api
        try:
            hwnd = api.foreground_window()
            if not hwnd or api.is_own(hwnd):
                return 0
            is_shell = getattr(api, "is_shell", None)
            return 0 if is_shell is not None and is_shell(hwnd) else hwnd
        except OSError:
            return 0

    def set_window(self, on: bool) -> None:
        """Từ ô đánh dấu trong cửa sổ app: đợi người dùng chuyển sang game rồi mới bắt đầu.

        Bấm ô đánh dấu thì cửa sổ app đang được chọn; trước đây app chỉ đợi 3 giây rồi lấy cửa
        sổ đang chọn, chưa kịp chuyển là bị từ chối (thử thật 24/12). Giờ đợi tới khi một cửa
        sổ khác (không phải thanh tác vụ, màn hình nền) được chọn, tối đa window_wait_s giây.
        """
        if not on:
            self.stop_window()
            return
        if self._window_on:
            return
        self._countdown_token += 1
        token = self._countdown_token
        deadline = time.monotonic() + self._window_wait_s
        self.status.emit("Bấm vào cửa sổ game: app bắt đầu dịch ngay khi game được chọn...")

        def poll() -> None:
            if token != self._countdown_token or self._window_on:
                return
            if self._game_candidate():
                self.start_window()
                return
            if time.monotonic() >= deadline:
                self._countdown_token += 1
                self.status.emit(
                    "Chưa thấy cửa sổ game nào được chọn, đã thôi chờ. Vào game rồi bấm "
                    f"{format_hotkey(self.settings.hotkey_window)}."
                )
                self.window_toggled.emit(False)
                return
            QTimer.singleShot(250, poll)

        QTimer.singleShot(self._window_countdown_ms, poll)

    def history_db(self) -> Database:
        """CSDL cho cửa sổ lịch sử (luồng giao diện)."""
        if self._history_db is None:
            self._history_db = self._db_factory()
        return self._history_db

    # ----- dịch giọng nói -----
    def voice_mode(self) -> bool:
        return self._voice_on

    def _draft_translator(self, lang: str) -> Translator | None:
        """Bộ dịch nháp khi đọc trang, chơi game (gọi từ luồng dịch nháp của bộ quét). None khi tắt
        trong Cài đặt (đọc trang: fast_draft, game: game_draft), tiếng chưa có model, hoặc bộ dịch
        giả."""
        s = self.settings
        wanted = s.fast_draft if self.window_scanner.follow_scroll else s.game_draft
        if not wanted or s.translator == "mock":
            return None
        return self._load_draft(lang)

    def _ready_links(self, lang: str) -> Links | None:
        """Hàm nối từ gốc với từ dịch của bộ dịch nháp, chỉ khi model đã nằm sẵn trong bộ nhớ: gọi
        lúc vẽ nên không được nạp hay tải gì."""
        draft = self._drafts.get(lang.lower().split("-")[0])
        return getattr(draft, "links", None) if getattr(draft, "is_loaded", False) else None

    def _preload_draft(self) -> None:
        """Nạp sẵn bộ dịch nháp của tiếng đang chọn ở luồng riêng, một lúc sau khi mở app.

        Nạp lúc bật quét thì trùng với lần đọc màn hình đầu và lượt gọi Ollama đầu: laptop 31/12,
        mở YouTube, lần quét thứ hai mất 5,2 s. Chưa tải model thì thôi, lúc cần mới tải."""
        s = self.settings
        if not (s.fast_draft or s.game_draft) or s.translator == "mock":
            return
        lang = "en" if s.ocr_lang == AUTO else s.ocr_lang

        def load() -> None:
            t0 = time.perf_counter()
            try:
                drafter = self._load_draft(lang)
                if drafter is None or not warm_up(drafter, TranslationContext(), lang):
                    return
            except Exception:  # noqa: BLE001 - lúc quét sẽ nạp lại và báo lỗi
                log.warning("Chưa nạp sẵn được bộ dịch nháp", exc_info=True)
                return
            ms = (time.perf_counter() - t0) * 1000
            log.info("Đã nạp sẵn bộ dịch nháp %s trong %.0f ms", drafter.model_id, ms)

        threading.Thread(target=load, name="preload-draft", daemon=True).start()

    def _load_draft(self, lang: str, spoken: bool = False) -> Translator | None:
        """Bộ dịch nháp của một tiếng, dùng chung cho quét màn hình và phụ đề giọng nói. None khi
        tiếng đó chưa có model.

        Tiếng Trung (giản thể và phồn thể, đổi sang giản thể trước): HachimiMT dịch thẳng sang
        tiếng Việt, ít sai nghĩa hơn hẳn đường Firefox qua tiếng Anh (thread nghiên cứu 25/12: 5 so
        với 21 trên 60 lời thoại truyện); tải lỗi thì giản thể lùi về Firefox. Lời nói (`spoken`)
        thì ngược lại: HachimiMT xưng "ta - ngươi" kiểu truyện cổ cả khi người ta rủ nhau đi xem
        phim, Firefox xưng "tôi - anh"."""
        from dichtat.engines.translate.firefox_mt import SOURCE_LANGS, FirefoxDraftTranslator
        from dichtat.engines.translate.hachimi_mt import (
            FallbackDraftTranslator,
            HachimiDraftTranslator,
        )

        code = (lang or "").lower()
        source = code.split("-")[0]
        key = "zh-tw" if code == "zh-tw" else source
        if spoken and source == "zh":
            key = "zh-spoken"
        with self._drafts_lock:
            draft = self._drafts.get(key)
            if draft is not None:
                return draft
            if key == "zh-spoken":
                draft = FallbackDraftTranslator(
                    FirefoxDraftTranslator(source="zh"), HachimiDraftTranslator
                )
            elif source == "zh":
                # Phồn thể: model Firefox Trung-Anh đọc sai nghĩa, không dùng làm đường lùi.
                fallback = None if key == "zh-tw" else lambda: FirefoxDraftTranslator(source="zh")
                draft = FallbackDraftTranslator(HachimiDraftTranslator(), fallback)
            elif source in SOURCE_LANGS:
                draft = FirefoxDraftTranslator(source=source)
            else:
                return None
            self._drafts[key] = draft
            return draft

    def _comic_detector(self):  # noqa: ANN202 - gọi từ luồng quét
        """Bộ dò bong bóng thoại khi bật Đọc truyện tranh; None khi tắt hoặc model đang tải (tải
        ở luồng riêng, trong lúc đó đọc như trang thường)."""
        if not self.settings.comic_mode:
            return None
        if self._comic is None:
            from dichtat.engines.detect.comic import ComicDetectorProvider

            self._comic = ComicDetectorProvider(
                on_status=lambda text, _serious: self.status.emit(text)
            )
        return self._comic.get()

    def _manga_reader(self, lang: str | None):  # noqa: ANN202 - gọi từ luồng quét
        """Bộ đọc cả lời thoại truyện Nhật (manga-ocr-charspot) khi đang dò bong bóng và nguồn là
        tiếng Nhật; nguồn tự nhận thì không (chưa thử với chữ Hàn, Trung). None khi model đang tải
        (tải ở luồng riêng, trong lúc đó đọc bằng OCR thường)."""
        if not self.settings.comic_mode or (lang or "").lower() != "ja":
            return None
        from dichtat.engines.ocr import manga_ocr

        if self._manga is None:
            self._manga = manga_ocr.MangaOcrProvider(
                on_status=lambda text, _serious: self.status.emit(text)
            )
        ocr = self._manga.get()
        return None if ocr is None else partial(manga_ocr.read_box, ocr)

    def _voice_engine(self):  # noqa: ANN202 - gọi từ luồng nhận giọng
        from dichtat.engines.stt.factory import make_stt_engine

        model = self.settings.voice_model
        if self._stt is None or getattr(self._stt, "model_name", None) != model:
            self._stt = make_stt_engine(model)
        return self._stt

    def _voice_segmenter(self):  # noqa: ANN202 - gọi từ luồng nghe lúc bật
        """Bộ cắt câu cho nghe giọng: lọc nhạc nền trước VAD nếu bật trong Cài đặt (tải model
        535 KB lần đầu; không tải được thì nghe như cũ, lần bật sau trong phiên không thử lại)."""
        from dichtat.engines.audio.vad import UtteranceSegmenter, default_vad

        model = None
        if self.settings.voice_denoise and not self._denoise_failed:
            from dichtat.engines.audio.denoise import ensure_model

            model = ensure_model()
            self._denoise_failed = model is None
        return UtteranceSegmenter(vad=default_vad(denoise=model))

    def voice_engine_preview(self):  # noqa: ANN201
        """Bộ nhận giọng sẽ dùng (chưa nạp model), để biết đã tải model chưa."""
        try:
            return self._voice_engine()
        except Exception:  # noqa: BLE001 - model lạ trong settings.json: luồng sẽ báo lỗi
            return None

    def _voice_lang(self) -> str | None:
        lang = self.settings.voice_lang
        return None if lang in ("", "auto") else lang

    def _voice_context(self):  # noqa: ANN202
        return self.profile_context(self._voice_lang())

    def _subtitle_area(self) -> QRect:
        """Cửa sổ game (nếu biết và đủ lớn), không thì cả màn hình chứa nó / màn hình chính."""
        maps = self._screen_maps()
        rect = None
        if self._source_hwnd:
            try:
                api = self.window_scanner.api
                if api.alive(self._source_hwnd):
                    rect = api.rect(self._source_hwnd)
            except Exception as e:  # noqa: BLE001 - cửa sổ vừa đóng, không phải Windows
                log.debug("Không đọc được vị trí cửa sổ game: %s", e)
        screen = screen_containing(maps, rect) if rect is not None else None
        if screen is None:
            primary = self._app.primaryScreen()
            g = primary.geometry() if primary is not None else QRect(0, 0, 1280, 720)
            return QRect(g)
        lg = screen.logical
        x1, y1 = screen.to_logical(rect.x, rect.y)
        x2, y2 = screen.to_logical(rect.x + rect.w, rect.y + rect.h)
        if x2 - x1 < 480 or y2 - y1 < 270:  # cửa sổ nhỏ: phụ đề theo cả màn hình
            return QRect(lg.x, lg.y, lg.w, lg.h)
        return QRect(int(x1), int(y1), int(x2 - x1), int(y2 - y1))

    def start_voice(self) -> bool:
        if self._voice_on:
            return True
        if self._clip_on:  # dùng chung khung phụ đề: chỉ bật một trong hai
            self.stop_clipboard("Đã tắt dịch clipboard để dịch giọng nói")
        self._remember_game_window()
        self._voice_on = True
        self._apply_subtitle_style(self.settings)
        self.subtitles.clear()
        self.subtitles.set_area(self._subtitle_area())
        self.subtitles.show()
        self.voice.speakers_on = self.settings.voice_speakers
        self.voice.live_on = self.settings.voice_live
        self.voice.drafts_on = self.settings.voice_draft and self.settings.translator != "mock"
        self.voice.start(
            self.settings.translator,
            self._voice_context(),
            self._voice_lang(),
            source=self.settings.voice_source,
        )
        log.info(
            "Bật dịch giọng nói (model %s, ngôn ngữ %s)",
            self.settings.voice_model,
            self.settings.voice_lang,
        )
        self._voice_topics.clear()
        self._voice_topic_timer.start()
        self.voice_toggled.emit(True)
        return True

    def _look_voice_topic(self) -> None:
        """Cửa sổ đang mở vừa đổi sang video khác thì câu của video trước không còn là ngữ cảnh."""
        api = self.window_scanner.api
        try:
            hwnd = api.foreground_window()
            if not hwnd or api.is_own(hwnd):
                return
            title = api.title(hwnd)
        except Exception as e:  # noqa: BLE001 - cửa sổ vừa đóng, không phải Windows
            log.debug("Không đọc được tên cửa sổ: %s", e)
            return
        if self._voice_topics.setdefault(hwnd, TopicWatcher()).look(title, time.monotonic()):
            log.info("Đã sang video khác: bỏ câu cũ khỏi ngữ cảnh giọng nói")
            self.voice.new_topic()

    def stop_voice(self, reason: str = "") -> None:
        if not self._voice_on:
            return
        self._voice_on = False
        self._voice_topic_timer.stop()
        self.voice.stop(join_s=0.5)
        self.subtitles.clear()
        self.subtitles.hide()
        self.status.emit(reason or "Đã tắt dịch giọng nói")
        self.voice_toggled.emit(False)

    def toggle_voice(self) -> None:
        if self._voice_on:
            self.stop_voice()
        else:
            self.start_voice()

    def set_voice(self, on: bool) -> None:
        if on:
            self.start_voice()
        else:
            self.stop_voice()

    def _on_voice_heard(self, line_id: int, text: str) -> None:
        if self._voice_on:
            self.subtitles.on_heard(line_id, text)

    def _on_voice_live(self, text: str, translation: str) -> None:
        if self._voice_on:
            self.subtitles.on_live(text, translation)

    def _on_voice_joined(self, line_id: int, before_id: int, whole: str) -> None:
        if self._voice_on:
            self.subtitles.on_joined(line_id, before_id, whole)

    def _on_voice_translated(self, line_id: int, text: str) -> None:
        if self._voice_on:
            self.subtitles.on_translated(line_id, text)

    def _on_voice_drafted(self, line_id: int, text: str) -> None:
        if self._voice_on:
            self.subtitles.on_drafted(line_id, text)

    def _on_voice_notice(self, text: str, serious: bool) -> None:
        if self._voice_on:
            self.status.emit(f"Dịch giọng nói: {text}" if serious else text)

    def _on_voice_state(self, state: str) -> None:
        if not self._voice_on:
            return
        key = hotkey_label(self.settings.hotkey_voice)
        if state == "loading" and self.settings.voice_source == "livecaptions":
            self.status.emit("Đang mở Live Captions của Windows...")
        elif state == "loading":
            # Phát ngay trong start() ở luồng giao diện, trước khi luồng nhận giọng chạy.
            check = getattr(self.voice_engine_preview(), "is_downloaded", None)
            first = check is not None and not check()
            self.status.emit(
                f"Đang tải model nghe giọng '{self.settings.voice_model}' lần đầu, "
                "có thể mất vài phút..."
                if first
                else "Đang nạp model nghe giọng..."
            )
        elif state == "listening":
            note = ""
            if (
                self.settings.voice_source != "livecaptions"
                and self.settings.voice_model == "sensevoice"
            ):
                # Tiếng khác bị SenseVoice đoán thành một trong 5 thứ tiếng, ra chữ vô nghĩa.
                note = ". SenseVoice chỉ nghe Anh, Trung, Nhật, Hàn; tiếng khác chọn Whisper"
            self.status.emit(f"Đang nghe tiếng máy và hiện phụ đề tiếng Việt ({key} để tắt){note}")

    def _on_voice_finished(self, reason: str) -> None:
        self.stop_voice(reason)

    # ----- dịch chữ chép vào clipboard (công cụ móc chữ, Ctrl+C) -----
    @staticmethod
    def _clip_min_call_s(s: Settings) -> float:
        return live_min_call_s(s)

    def clipboard_mode(self) -> bool:
        return self._clip_on

    def start_clipboard(self) -> bool:
        if self._clip_on:
            return True
        if self._voice_on:
            self.stop_voice("Đã tắt dịch giọng nói để dịch clipboard")
        self._remember_game_window()
        self._clip_on = True
        self._apply_subtitle_style(self.settings)
        self.subtitles.clear()
        self.subtitles.set_area(self._subtitle_area())
        self.subtitles.show()
        self.clip.start(self.settings.translator, self.profile_context(None), None, SOURCE_TEXT)
        self.clip_watcher.start()
        key = hotkey_label(self.settings.hotkey_clipboard)
        self.status.emit(
            "Đang dịch chữ được chép vào clipboard (Ctrl+C, Textractor, LunaHook...) "
            f"thành phụ đề ({key} để tắt)"
        )
        log.info("Bật dịch clipboard")
        self.clip_toggled.emit(True)
        return True

    def stop_clipboard(self, reason: str = "") -> None:
        if not self._clip_on:
            return
        self._clip_on = False
        self.clip_watcher.stop()
        self.clip.stop(join_s=0.5)
        self.subtitles.clear()
        self.subtitles.hide()
        self.status.emit(reason or "Đã tắt dịch clipboard")
        self.clip_toggled.emit(False)

    # ----- cổng dịch cho XUnity -----
    @property
    def xunity_mode(self) -> bool:
        return self._xunity is not None

    def set_xunity(self, on: bool) -> None:
        if on == (self._xunity is not None):
            return
        self.settings.xunity_server = on
        if on:
            self._start_xunity()
        else:
            self._stop_xunity()
            self.status.emit("Đã tắt cổng dịch cho XUnity")
        self._persist()
        self.xunity_toggled.emit(self.xunity_mode)

    def _mod_context(self) -> TranslationContext:
        """Hồ sơ người dùng chọn; chưa chọn mà mod nằm trong Master Duel thì dùng từ điển bài."""
        if self.current_profile(None).builtin and game_mod.is_installed():
            return game_mod.CARD_PROFILE.context("en")
        return self.profile_context(None)

    def _mod_speaks_english(self) -> bool:
        ctx = self._xunity_ctx
        return ctx is not None and ctx.source_lang in (None, "en")

    def _fast_service(self) -> TranslationService | None:
        """Model nhanh cho chữ mod gửi tới. Chỉ có ích khi game tiếng Anh."""
        if self.settings.translator == "mock" or not self._mod_speaks_english():
            return None
        draft = self._load_draft("en")
        return None if draft is None else TranslationService(draft, self._db_factory())

    def _start_xunity(self) -> None:
        name = self.settings.translator
        for key in game_mod.installed_mods():
            if game_mod.refresh(key):
                log.info("Đã cập nhật mod %s theo cách dịch mới", key)
        self._xunity_ctx = self._mod_context()
        # Gemini cũng lùi về Ollama khi hết lượt, nếu người dùng bật dự phòng.
        local = name == "ollama" or (name == "gemini" and self.settings.local_fallback)

        def main() -> TranslationService:
            return TranslationService(self._tr_factory(name), self._db_factory(), batch_size=1)

        others = ModGames(
            lambda lang: None if name == "mock" else self._load_draft(lang),
            lambda draft: TranslationService(draft, self._db_factory()),
            None if local else main,
            self.profiles.match_exe,
        )
        server = XUnityServer(
            main,
            lambda: self._xunity_ctx,
            self.settings.xunity_port,
            make_fast=self._fast_service,
            light_only=lambda: local and self._mod_speaks_english(),
            other_game=others.translate,
        )
        try:
            server.start()
        except (OSError, OverflowError) as e:  # cổng bận, hoặc số cổng sai trong settings.json
            log.warning("Không mở được cổng dịch cho XUnity: %s", e)
            self.settings.xunity_server = False
            self.status.emit(f"Không mở được cổng {self.settings.xunity_port} cho XUnity")
            return
        self._xunity = server
        if name == "ollama" and sys.platform == "win32":
            self._polisher = self._make_polisher()
            self._polisher.start()
        self.status.emit(f"XUnity gửi chữ tới http://127.0.0.1:{server.port}/translate")

    # ----- mod dịch chữ trong Master Duel -----
    def _make_polisher(self) -> CardPolisher:
        """Dịch lại lá bài đã xem bằng Ollama khi game đóng và máy rảnh."""
        from dichtat.platform import gpu, win32

        def may_run() -> bool:
            busy = self._window_on or self._region_on or self._voice_on or self._clip_on
            return not busy and win32.idle_seconds() >= POLISH_IDLE_S and not win32.fullscreen_app()

        def make_model() -> Callable[[str], str]:
            translator = self._tr_factory("ollama")
            # Người dùng chạm máy hay mở game giữa một lá: cắt ngay, không đợi dịch xong.
            translator.cancelled = lambda: game_mod.is_open() or not may_run()
            service = TranslationService(translator, self._db_factory(), batch_size=1)
            ctx = self._mod_context()

            def model(line: str) -> str:
                found = service.translate([Segment(0, 1, line, ContentKind.DIALOGUE)], ctx)
                return found[0].text if found else ""

            return model

        def unload() -> None:
            busy = self._window_on or self._region_on or self._voice_on or self._clip_on
            if busy:
                return
            try:
                self._tr_factory("ollama").unload()
            except TranslationError as e:
                log.info("Không trả được bộ nhớ của Ollama: %s", e)

        return CardPolisher(
            game_mod.text_dir, game_mod.is_open, may_run, make_model, unload, gpu.is_free
        )

    def install_mod(self) -> None:
        """Gọi sau khi người dùng đã đồng ý rủi ro về tài khoản (tray hỏi)."""
        port = self.settings.xunity_port

        def work() -> str:
            game = game_mod.find_game(game_mod.steam_dir())
            if game is None:
                raise game_mod.ModError("Không tìm thấy Master Duel trong Steam")
            packages = game_mod.fetch_packages(data_dir() / "mods")
            try:
                [cards] = game_mod.fetch_packages(data_dir() / "mods", [game_mod.CARD_LIST])
            except game_mod.ModError as e:  # thiếu danh sách thì tên bài bị dịch, mod vẫn chạy
                log.warning("Không có danh sách tên bài: %s", e)
                cards = None
            game_mod.install(game, packages, port, cards)
            return "Đã cài mod. Mở Master Duel để dùng, lần đầu game mở lâu hơn"

        self._run_mod("Đang tải và cài mod cho Master Duel...", work)

    def remove_mod(self) -> None:
        def work() -> str:
            game_mod.uninstall()
            return "Đã gỡ mod khỏi Master Duel"

        self._run_mod("Đang gỡ mod...", work)

    def install_game(self, game: UnityGame | RenpyGame, lang: str) -> None:
        """Game Unity hay Ren'Py. Gọi sau khi người dùng đã đồng ý ở hộp thoại."""
        port = self.settings.xunity_port

        def work() -> str:
            mod_games.prepare(self._load_draft(lang), lang)
            if isinstance(game, RenpyGame):
                renpy_mod.install(game, port, lang)
            else:
                wanted = game_mod.packages_for(game)
                packages = game_mod.fetch_packages(data_dir() / "mods", wanted)
                game_mod.install_unity(game, packages, port, lang)
            return f"Đã cài mod. Mở {game.name} để dùng, lần đầu game mở lâu hơn"

        self._run_mod(f"Đang tải và cài mod cho {game.name}...", work)

    def remove_game(self, key: str) -> None:
        def work() -> str:
            game_mod.uninstall(key)
            return "Đã gỡ mod"

        self._run_mod("Đang gỡ mod...", work)

    def _run_mod(self, note: str, work: Callable[[], str]) -> None:
        if self._mod_busy:
            self.status.emit("Đang cài hoặc gỡ mod, chờ một chút")
            return
        self._mod_busy = True
        self.status.emit(note)

        def run() -> None:
            try:
                self._mod_done.emit(work(), "")
            except game_mod.ModError as e:
                self._mod_done.emit("", str(e))
            except Exception as e:  # noqa: BLE001 - lỗi lạ: báo ra, app vẫn chạy
                log.exception("Cài hoặc gỡ mod lỗi")
                self._mod_done.emit("", f"Cài hoặc gỡ mod lỗi: {e}")

        threading.Thread(target=run, daemon=True).start()

    def _on_mod_done(self, done: str, error: str) -> None:
        self._mod_busy = False
        installed = game_mod.is_installed()
        if done:
            needed = bool(game_mod.installed_mods())
            self.set_xunity(needed)  # mod cần cổng dịch; gỡ hết rồi thì cổng thừa
            self._xunity_ctx = self._mod_context()  # cổng có thể đã bật từ trước
            if needed and not self.xunity_mode:
                done += f". Cổng {self.settings.xunity_port} đang bận nên chưa dịch được"
        self.status.emit(error or done)
        self.mod_changed.emit(installed, error or done)

    def _stop_xunity(self) -> None:
        if self._polisher is not None:
            self._polisher.stop()
            self._polisher = None
        if self._xunity is not None:
            self._xunity.stop()
            self._xunity = None

    def toggle_clipboard(self) -> None:
        if self._clip_on:
            self.stop_clipboard()
        else:
            self.start_clipboard()

    def set_clipboard(self, on: bool) -> None:
        if on:
            self.start_clipboard()
        else:
            self.stop_clipboard()

    def _on_clip_text(self, text: str) -> None:
        if self._clip_on and not self.clip.add_text(text):
            log.warning("Hàng dịch clipboard đã dừng, bỏ câu %r", text)

    def _on_clip_heard(self, line_id: int, text: str) -> None:
        if self._clip_on:
            self.subtitles.on_heard(line_id, text)

    def _on_clip_translated(self, line_id: int, text: str) -> None:
        if self._clip_on:
            self.subtitles.on_translated(line_id, text)

    def _on_clip_notice(self, text: str, serious: bool) -> None:
        if self._clip_on:
            self.status.emit(f"Dịch clipboard: {text}" if serious else text)

    def _on_clip_finished(self, reason: str) -> None:
        self.stop_clipboard(reason)

    def _on_window_active(self, active: bool) -> None:
        if not (self._window_on or self._region_on):
            return
        self._window_active = active
        if active:
            self._render_window()
        else:
            self.overlay.hide()  # đang ở cửa sổ khác: không che lên nó

    def window_notice_text(self) -> str | None:
        notice = self._window_notice
        return notice[0] if notice is not None else None

    def _on_window_notice(self, text: str, show_on_game: bool) -> None:
        if not (self._window_on or self._region_on):
            return
        self.status.emit(text)
        if not show_on_game:
            return
        self._window_notice = (text, True, time.monotonic() + 5.0)
        self._render_window()
        QTimer.singleShot(5100, self._render_window)

    def _on_window_finished(self, reason: str) -> None:
        if self._region_on:
            self.stop_region_scan(reason)
        else:
            self.stop_window(reason)

    def _render_window(self) -> None:
        if not (self._window_on or self._region_on):
            return
        rect = self.window_scanner.window_rect()
        if rect is None:
            return
        screen = screen_containing(self._screen_maps(), rect)
        if screen is None:
            return
        views = self.window_scanner.snapshot()
        items = items_for_regions(views, screen)
        notice = self._window_notice
        if notice is not None and time.monotonic() < notice[2]:
            x, y = screen.to_logical(rect.x, rect.y)
            bg = (150, 30, 30) if notice[1] else (30, 30, 30)
            items.append(
                OverlayItem(
                    x - screen.logical.x + 8,
                    y - screen.logical.y + 8,
                    420,
                    44,
                    notice[0],
                    bg=bg,
                    fg=(255, 255, 255),
                )
            )
        elif notice is not None:
            self._window_notice = None
        if not self._window_active:
            self.overlay.set_items(items)
            self.overlay.hide()
            return
        self._set_overlay_items(items, screen)
        if self.window_scanner.trace is not None:
            self._trace_paint(views, screen)

    def _trace_paint(self, views: list, screen: ScreenMap) -> None:  # noqa: ANN001
        """Ghi vết lần vẽ: khung chữ dịch và ảnh ghép đúng thứ người chơi đang thấy."""
        trace = self.window_scanner.trace
        frame, origin = self.window_scanner.latest_frame()
        if trace is None or frame is None or origin is None:
            return
        items = [
            [v.rect.x - origin.x, v.rect.y - origin.y, v.rect.w, v.rect.h, v.text] for v in views
        ]
        if not trace.paint_changed(items):
            return
        composite = None
        if trace.image_due() and self.overlay.isVisible():
            try:
                composite = compose_overlay(
                    frame, origin, self.overlay.grab().toImage(), screen, self.overlay.width()
                )
            except Exception:  # noqa: BLE001 - ghi vết không được làm hỏng app
                log.exception("Ghép ảnh ghi vết lỗi")
        trace.paint(items, composite)

    def stop(self) -> None:
        self._countdown_token += 1
        self.window_scanner.stop(join_s=0.5)
        self.voice.stop(join_s=0.5)
        self.clip_watcher.stop()
        self.clip.stop(join_s=0.5)
        self._stop_xunity()
        self.subtitles.close()
        self._region_on = False
        self.selector.cancel()
        self._translations.stop()
        self._workers.stop()
        self.result.close()
        self.overlay.close()

    # ----- xử lý kết quả -----
    def _on_selected(self, region: Rect) -> None:
        shot, origin = self._pending_shot or (None, None)
        self._pending_shot = None
        image = crop(shot, origin, region) if shot is not None else None
        if image is None:
            self.status.emit("Vùng chọn không hợp lệ")
            return
        self._region = region
        self.settings.last_region = region
        self._persist()
        self._clear_overlay()
        if self.settings.watch_after_select:
            # Quét liên tục ngay (lần quét đầu đọc cả vùng). Cửa sổ kết quả, nếu bật, vẫn nhận
            # chữ của lần đọc này; lớp chữ trên màn hình chỉ do bộ quét vẽ.
            self.start_region_scan(region)
            if self.settings.show_result_window:
                self._run_ocr(region, np.ascontiguousarray(image))
            return
        self.stop_region_scan()
        self._run_ocr(region, np.ascontiguousarray(image))

    def _run_ocr(self, region: Rect, image: np.ndarray, quiet: bool = False) -> None:
        """Đọc một lần (Ctrl+Alt+R, hoặc chọn vùng khi tắt tự đọc lại)."""
        self._req_id += 1
        self._inflight_since = time.monotonic()
        self._shown_region = region
        if not quiet:
            self.result.show_pending(region)
            if self.settings.show_result_window:
                self._show_result_window(region)
            self.status.emit("Đang đọc chữ...")
        self._ocr_requested.emit(self._req_id, image, self.settings.ocr_lang)

    def _on_ocr_done(self, req_id: int, result: OcrResult) -> None:
        if req_id != self._req_id:
            return  # kết quả cũ, đã có yêu cầu mới hơn
        self._last_ocr = result
        self.result.show_result(self._shown_region, result)
        self.status.emit(f"Đọc xong {result.line_count} dòng trong {result.ms:.0f} ms")
        if not result.text.strip():
            self._inflight_since = None
            self._clear_overlay()
            self._flash("Không thấy chữ trong vùng này")
            return
        if self.settings.auto_translate:
            self._translate(result.text, source=(result, self._shown_region))
        else:
            self._inflight_since = None

    def _on_ocr_failed(self, req_id: int, message: str) -> None:
        if req_id != self._req_id:
            return
        self._inflight_since = None
        self.result.show_error(message)
        self.status.emit(f"OCR lỗi: {message}")
        self._flash(f"Lỗi đọc chữ: {message}", error=True)

    def _translate(self, text: str, source: tuple[OcrResult, Rect] | None = None) -> None:
        if not text.strip():
            self.result.show_translation_error("Không có chữ để dịch")
            return
        if source is None and self._last_ocr is not None:
            source = (self._last_ocr, self._shown_region)  # dịch lại chữ đã sửa trong cửa sổ
        self._tr_source = source
        self._tr_id += 1
        self.result.show_translating()
        lang = (source[0].lang if source is not None else "") or self._scan_lang()
        ctx = self.window_context(self._source_hwnd, lang)
        self._translations.submit(self._tr_id, text, lang, self.settings.translator, ctx)

    def _on_translate_done(self, tr_id: int, result: TranslateResult) -> None:
        if tr_id != self._tr_id:
            return
        self._inflight_since = None
        self.result.show_translation(result)
        cached = f", {result.from_cache} từ bộ nhớ" if result.from_cache else ""
        self.status.emit(f"Đã dịch {result.paragraphs} đoạn trong {result.ms:.0f} ms{cached}")
        if self._tr_source is not None:
            ocr, region = self._tr_source
            self._show_overlay_for(ocr, result.parts, region)

    def _on_translate_failed(self, tr_id: int, message: str) -> None:
        if tr_id != self._tr_id:
            return
        self._inflight_since = None
        self.result.show_translation_error(message)
        self.status.emit(f"Dịch lỗi: {message}")
        self._flash(f"Lỗi dịch: {message}", error=True)

    # ----- lớp phủ -----
    def _show_overlay_for(self, ocr: OcrResult, parts, region: Rect) -> None:  # noqa: ANN001
        if self._region_on or self._window_on:
            return  # bộ quét đang vẽ lớp chữ: một lớp thôi, không chồng hai bản dịch
        maps = self._screen_maps()
        screen = screen_containing(maps, region)
        if screen is None:
            return
        self._set_overlay_items(build_overlay_items(ocr, parts, region, screen), screen)

    def _set_overlay_items(self, items: list[OverlayItem], screen: ScreenMap) -> None:
        self._flash_token += 1
        lg = screen.logical
        if self.overlay.geometry().getRect() != (lg.x, lg.y, lg.w, lg.h):
            self.overlay.setGeometry(lg.x, lg.y, lg.w, lg.h)
        self.overlay.set_items(items)
        if items and self.settings.show_overlay:
            self.overlay.show()
        elif not items:
            self.overlay.hide()

    def _clear_overlay(self) -> None:
        self._flash_token += 1
        self.overlay.clear()
        self.overlay.hide()

    def _flash(self, text: str, error: bool = False, ms: int = 3000) -> None:
        """Thông báo ngắn ngay trên vùng chọn khi không mở cửa sổ kết quả."""
        if self.settings.show_result_window or not self.settings.show_overlay:
            return
        if self._region_on or self._window_on:
            self.status.emit(text)
            return
        maps = self._screen_maps()
        screen = screen_containing(maps, self._shown_region)
        logical = physical_rect_to_logical(maps, self._shown_region)
        if screen is None or logical is None:
            return
        bg = (150, 30, 30) if error else (30, 30, 30)
        item = OverlayItem(
            logical.x - screen.logical.x,
            logical.y - screen.logical.y,
            max(240, logical.w),
            28,
            text,
            bg=bg,
            fg=(255, 255, 255),
        )
        self._set_overlay_items([item], screen)
        token = self._flash_token
        QTimer.singleShot(ms, lambda: token == self._flash_token and self._clear_overlay())

    def _on_translator_changed(self, name: str) -> None:
        if name and name != self.settings.translator:
            self.settings.translator = name
            self._persist()
            self._translations.warmup(name)

    def _on_auto_changed(self, on: bool) -> None:
        self.settings.auto_translate = on
        self._persist()

    def _on_pin_changed(self, pinned: bool) -> None:
        self.settings.pin_result = pinned
        self._persist()

    def _show_result_window(self, region: Rect) -> None:
        win = self.result
        if not win.isVisible():
            maps = self._screen_maps()
            logical = physical_rect_to_logical(maps, region)
            target = screen_containing(maps, region)
            qscreen = next(
                (s for s in self._app.screens() if target and s.name() == target.name),
                self._app.primaryScreen(),
            )
            if logical is not None and qscreen is not None:
                a = qscreen.availableGeometry()
                avail = Rect(a.x(), a.y(), a.width(), a.height())
                x, y = place_near(logical, (win.width(), win.height()), avail)
                win.move(x, y)
        win.show()
        win.raise_()

    def _persist(self) -> None:
        try:
            self._save(self.settings)
        except OSError:
            log.exception("Không lưu được cài đặt")


# ----------------------------------------------------------------- cửa sổ chính


HOTKEY_FIELDS = (
    "hotkey_select",
    "hotkey_repeat",
    "hotkey_overlay",
    "hotkey_watch",
    "hotkey_window",
    "hotkey_voice",
    "hotkey_clipboard",
)


class MainWindow(QWidget):
    def __init__(
        self,
        controller: SnipController,
        hotkey_errors: list[str],
        langs: list[str],
        hotkeys: GlobalHotkeys | None = None,
    ):
        super().__init__()
        self.setWindowTitle(f"Dịch Tất {__version__}")
        self.setWindowIcon(app_icon())
        s = controller.settings
        self._controller = controller
        self._hotkeys = hotkeys
        self.tray: TrayIcon | None = None
        self._quitting = False
        self._tray_hint_shown = False
        self._settings_dlg: SettingsDialog | None = None
        self._history_dlg: HistoryDialog | None = None

        self.overlay_box = QCheckBox()
        self.overlay_box.setChecked(s.show_overlay)
        self.overlay_box.toggled.connect(controller.set_overlay)
        controller.overlay_toggled.connect(self._sync(self.overlay_box))
        self.watch_box = QCheckBox()
        self.watch_box.toggled.connect(controller.set_watch)
        controller.watch_toggled.connect(self._sync(self.watch_box))
        self.game_box = QCheckBox()
        self.game_box.setToolTip(
            "Bấm phím tắt khi đang ở trong game. Bấm ô này thì app đợi 3 giây "
            "để anh chuyển sang cửa sổ game."
        )
        self.game_box.toggled.connect(controller.set_window)
        controller.window_toggled.connect(self._sync(self.game_box))
        self.voice_box = QCheckBox()
        self.voice_box.setToolTip(
            "Nghe tiếng game/video đang phát trên máy, chuyển thành chữ và hiện phụ đề "
            "tiếng Việt ở dưới màn hình"
        )
        self.voice_box.toggled.connect(controller.set_voice)
        controller.voice_toggled.connect(self._sync(self.voice_box))
        self.clip_box = QCheckBox()
        self.clip_box.setToolTip(
            "Câu nào được chép vào clipboard (Ctrl+C, hoặc công cụ móc chữ như Textractor, "
            "LunaHook tự chép câu thoại của game) thì dịch và hiện phụ đề tiếng Việt"
        )
        self.clip_box.toggled.connect(controller.set_clipboard)
        controller.clip_toggled.connect(self._sync(self.clip_box))
        self.window_box = QCheckBox("Hiện cửa sổ kết quả (chữ gốc, sao chép)")
        self.window_box.setChecked(s.show_result_window)
        self.window_box.toggled.connect(controller.set_show_result_window)

        self.sel_btn = QPushButton()
        self.rep_btn = QPushButton()
        self.sel_btn.clicked.connect(controller.select_region)
        self.rep_btn.clicked.connect(controller.repeat_region)

        self.lang_box = QComboBox()
        if s.ocr_lang not in langs:
            langs = [*langs, s.ocr_lang]
        for code in langs:
            self.lang_box.addItem(f"{LANG_NAMES.get(code, code)} ({code})", code)
        self.lang_box.setCurrentIndex(langs.index(s.ocr_lang))
        self.lang_box.currentIndexChanged.connect(
            lambda i: controller.set_lang(self.lang_box.itemData(i))
        )

        self.key_label = QLabel(key_status("gemini"))
        key_btn = QPushButton("Nhập key Gemini...")
        key_btn.clicked.connect(self._enter_key)
        key_row = QHBoxLayout()
        key_row.addWidget(self.key_label, 1)
        key_row.addWidget(key_btn)
        settings_btn = QPushButton("Cài đặt...")
        settings_btn.setToolTip("Bộ dịch, model, phím tắt, cỡ chữ, độ trong của bản dịch")
        settings_btn.clicked.connect(self.open_settings)
        history_btn = QPushButton("Lịch sử dịch...")
        history_btn.setToolTip("Tìm, sao chép, sửa các câu đã dịch")
        history_btn.clicked.connect(self.open_history)
        tools_row = QHBoxLayout()
        tools_row.addWidget(settings_btn)
        tools_row.addWidget(history_btn)

        lang_row = QHBoxLayout()
        lang_row.addWidget(QLabel("Ngôn ngữ chữ cần đọc:"))
        lang_row.addWidget(self.lang_box, 1)

        self.profile_box = QComboBox()
        self.profile_box.setToolTip(
            "Hồ sơ game: từ điển, tên riêng, cách xưng hô riêng cho từng game"
        )
        self.profile_box.activated.connect(
            lambda i: controller.set_profile(self.profile_box.itemData(i))
        )
        profile_btn = QPushButton("Hồ sơ game...")
        profile_btn.clicked.connect(self.open_profiles)
        profile_row = QHBoxLayout()
        profile_row.addWidget(QLabel("Hồ sơ:"))
        profile_row.addWidget(self.profile_box, 1)
        profile_row.addWidget(profile_btn)
        self.fill_profiles()

        self.status = QLabel("Sẵn sàng. Mở game hoặc trang cần đọc rồi bấm phím tắt.")
        self.status.setWordWrap(True)
        controller.status.connect(self.status.setText)

        layout = QVBoxLayout(self)
        layout.addWidget(self.sel_btn)
        layout.addWidget(self.rep_btn)
        layout.addWidget(self.overlay_box)
        layout.addWidget(self.watch_box)
        layout.addWidget(self.game_box)
        layout.addWidget(self.voice_box)
        layout.addWidget(self.clip_box)
        layout.addWidget(self.window_box)
        layout.addLayout(lang_row)
        layout.addLayout(profile_row)
        layout.addLayout(key_row)
        layout.addLayout(tools_row)
        self.hotkey_warn = QLabel()
        self.hotkey_warn.setWordWrap(True)
        self.hotkey_warn.setStyleSheet("color: #c0392b")
        layout.addWidget(self.hotkey_warn)
        self._show_hotkey_errors(hotkey_errors)
        hint = QLabel(
            "Game cần chạy ở chế độ cửa sổ hoặc cửa sổ không viền. "
            "Chế độ toàn màn hình độc quyền sẽ che màn chọn vùng."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: gray")
        layout.addWidget(hint)
        layout.addWidget(self.status)
        self.refresh_labels()
        self.resize(380, 0)

    # ----- nhãn có phím tắt -----
    def refresh_labels(self) -> None:
        s = self._controller.settings
        self.sel_btn.setText(f"Chọn vùng  ({hotkey_label(s.hotkey_select)})")
        self.rep_btn.setText(f"Đọc lại vùng cũ  ({hotkey_label(s.hotkey_repeat)})")
        self.overlay_box.setText(f"Hiện bản dịch đè lên chữ  ({hotkey_label(s.hotkey_overlay)})")
        self.watch_box.setText(f"Tự đọc lại khi chữ đổi  ({hotkey_label(s.hotkey_watch)})")
        self.game_box.setText(
            f"Tự dịch cả cửa sổ game, không cần khoanh vùng  ({hotkey_label(s.hotkey_window)})"
        )
        self.voice_box.setText(
            f"Dịch giọng nói thành phụ đề tiếng Việt  ({hotkey_label(s.hotkey_voice)})"
        )
        self.clip_box.setText(
            f"Dịch chữ được chép (Ctrl+C, công cụ móc chữ)  ({hotkey_label(s.hotkey_clipboard)})"
        )
        if self.tray is not None:
            self.tray.refresh_labels()

    def _show_hotkey_errors(self, errors: list[str]) -> None:
        self.hotkey_warn.setText("\n".join(errors))
        self.hotkey_warn.setVisible(bool(errors))

    # ----- hồ sơ game -----
    def fill_profiles(self) -> None:
        c = self._controller
        box = self.profile_box
        box.blockSignals(True)
        box.clear()
        box.addItem("Tự chọn theo game", PROFILE_AUTO)
        box.addItem(f"Không dùng ({DEFAULT_PROFILE_NAME})", PROFILE_NONE)
        for p in c.profiles.load_all():
            box.addItem(p.name, p.name)
        i = box.findData(c.settings.profile)
        if i < 0:  # hồ sơ đã chọn bị xoá hoặc đổi tên
            i = 0
            c.set_profile(PROFILE_AUTO)
        box.setCurrentIndex(i)
        box.blockSignals(False)

    def open_profiles(self) -> None:
        c = self._controller
        dlg = ProfileDialog(c.profiles, self, current_exe=c.game_exe())
        try:
            if dlg.exec() and dlg.saved:
                self.fill_profiles()
                self._controller.profiles_changed()
                self._controller.status.emit("Đã lưu hồ sơ game")
        finally:
            dlg.deleteLater()

    # ----- lịch sử dịch -----
    def open_history(self) -> None:
        if self._history_dlg is not None:
            self._history_dlg.raise_()
            self._history_dlg.activateWindow()
            return
        try:
            db = self._controller.history_db()
        except Exception as e:  # noqa: BLE001
            log.exception("Mở CSDL lịch sử lỗi")
            self._controller.status.emit(f"Không mở được lịch sử: {e}")
            return
        dlg = HistoryDialog(db, self)
        self._history_dlg = dlg
        try:
            dlg.exec()
        finally:
            self._history_dlg = None
            dlg.deleteLater()

    # ----- cài đặt -----
    def open_settings(self) -> None:
        if self._settings_dlg is not None:  # đang mở (vd bấm từ khay lần nữa): đưa lên trước
            self._settings_dlg.raise_()
            self._settings_dlg.activateWindow()
            return
        s = self._controller.settings

        def list_local_models() -> list[str]:
            from dichtat.engines.translate.ollama import OllamaTranslator

            return OllamaTranslator(model=s.ollama_model, base_url=s.ollama_url).available_models()

        dlg = SettingsDialog(s, self, list_local_models=list_local_models)
        self._settings_dlg = dlg
        try:
            accepted = dlg.exec()
        finally:
            self._settings_dlg = None
        new = dlg.result_settings()
        if accepted and new is not None:
            self.apply_settings(new)

    def apply_settings(self, new: Settings) -> list[str]:
        """Áp dụng cài đặt; đăng ký lại phím tắt nếu đổi. Trả về lỗi phím tắt (nếu có)."""
        old = self._controller.settings
        self._controller.apply_settings(new)
        errors: list[str] = []
        if self._hotkeys is not None and any(
            getattr(old, f) != getattr(new, f) for f in HOTKEY_FIELDS
        ):
            self._hotkeys.unregister_all()
            errors = register_hotkeys(self._hotkeys, new)
            for e in errors:
                log.warning(e)
            self._show_hotkey_errors(errors)
        self.refresh_labels()
        return errors

    # ----- khay hệ thống -----
    def attach_tray(self, tray: TrayIcon) -> None:
        self.tray = tray
        tray.refresh_labels()

    def show_main(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def quit_app(self) -> None:
        self._quitting = True
        QApplication.instance().quit()

    @staticmethod
    def _sync(box: QCheckBox):  # noqa: ANN205
        def apply(on: bool) -> None:
            if box.isChecked() != on:
                box.blockSignals(True)
                box.setChecked(on)
                box.blockSignals(False)

        return apply

    def _enter_key(self) -> None:
        dlg = KeyDialog("gemini", self)
        if dlg.exec():
            self.key_label.setText(key_status("gemini"))
            self._controller.reset_translators()

    def showEvent(self, event) -> None:  # noqa: ANN001, N802
        super().showEvent(event)
        exclude_widget_from_capture(self)

    def closeEvent(self, event) -> None:  # noqa: ANN001, N802
        if self.tray is not None and not self._quitting:
            # Có khay: đóng cửa sổ chỉ thu xuống khay, phím tắt vẫn chạy.
            event.ignore()
            self.hide()
            if not self._tray_hint_shown:
                self._tray_hint_shown = True
                self.tray.notify(
                    "Dịch Tất vẫn chạy ở khay hệ thống, phím tắt vẫn dùng được. "
                    "Bấm chuột phải vào biểu tượng để thoát."
                )
            return
        QApplication.instance().quit()
        super().closeEvent(event)


# ----------------------------------------------------------------- khởi động


def _ensure_std_streams() -> None:
    """Bản đóng gói không có cửa sổ dòng lệnh: sys.stdout/stderr là None, print() sẽ lỗi."""
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115
            continue
        # Bản đóng gói bỏ qua PYTHONIOENCODING: khi chuyển hướng ra file/ống, Windows dùng cp1252
        # và print chữ có dấu sẽ lỗi UnicodeEncodeError. Ép UTF-8, ký tự lạ thì thay thế.
        encoding = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        reconfigure = getattr(stream, "reconfigure", None)
        if encoding != "utf8" and callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


LOG_FILE = "dichtat.log"
TEST_LOG_FILE = "dichtat-test.log"


def _setup_logging(test_run: bool = False) -> None:
    """test_run: các lệnh --*-test ghi ra tệp riêng, để dichtat.log chỉ phản ánh lúc người dùng
    thật sự dùng app (trình cài xem nó để biết app có đang được dùng không)."""
    log_dir = data_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    # Xoay vòng: chơi game nhiều giờ ở chế độ dịch cả cửa sổ thì log không phình mãi.
    handlers: list[logging.Handler] = [
        RotatingFileHandler(
            log_dir / (TEST_LOG_FILE if test_run else LOG_FILE),
            maxBytes=2_000_000,
            backupCount=3,
            encoding="utf-8",
        )
    ]
    if sys.stderr is not None and getattr(sys.stderr, "name", "") != os.devnull:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=handlers,
    )
    frozen = " (bản đóng gói)" if getattr(sys, "frozen", False) else ""
    log.info("Dịch Tất %s%s", version_text(), frozen)


def register_hotkeys(hotkeys: GlobalHotkeys, s: Settings) -> list[str]:
    errors = []
    for name, text in (
        ("select", s.hotkey_select),
        ("repeat", s.hotkey_repeat),
        ("overlay", s.hotkey_overlay),
        ("watch", s.hotkey_watch),
        ("window", s.hotkey_window),
        ("voice", s.hotkey_voice),
        ("clipboard", s.hotkey_clipboard),
    ):
        err = hotkeys.register(name, text)
        if err:
            errors.append(err)
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Dịch Tất - chọn vùng, đọc chữ")
    ap.add_argument("--self-test", action="store_true", help="tự kiểm tra rồi thoát")
    ap.add_argument(
        "--e2e",
        action="store_true",
        help="thử trọn luồng: giả lập phím tắt và kéo chuột trên chữ mẫu (không chạm chuột)",
    )
    ap.add_argument(
        "--voice-test",
        action="store_true",
        help="thử dịch giọng nói: Windows đọc câu mẫu qua loa, app nghe và dịch",
    )
    ap.add_argument(
        "--voice-dialogue-test",
        action="store_true",
        help="thử nghe hội thoại dài từ tệp (không phát ra loa), so kiểu cũ và kiểu mới",
    )
    ap.add_argument(
        "--light",
        action="store_true",
        help="với --voice-dialogue-test: chỉ kiểu mới, 2 luồng, bản dịch giả, không dùng GPU",
    )
    ap.add_argument(
        "--stt",
        metavar="MODEL[,MODEL]",
        help="với --voice-dialogue-test: các bộ nhận giọng cần so, vd. small,sensevoice",
    )
    ap.add_argument(
        "--denoise",
        metavar="off|on|off,on",
        help="với --voice-dialogue-test: lọc nhạc nền trước VAD (so cả hai: off,on)",
    )
    ap.add_argument(
        "--music-db",
        type=float,
        metavar="DB",
        help="với --voice-dialogue-test: trộn nhạc nền tổng hợp to hơn giọng DB dB (vd. 3)",
    )
    ap.add_argument(
        "--clip-test",
        action="store_true",
        help="thử dịch clipboard: một tiến trình khác chép câu mẫu vào clipboard, app dịch",
    )
    ap.add_argument(
        "--render-test",
        action="store_true",
        help="soi lỗi phông: thiếu chữ, ô vuông, dấu bị cắt, phụ đề tràn; lưu ảnh mẫu",
    )
    ap.add_argument(
        "--voice-source",
        choices=("whisper", "livecaptions"),
        help="cách nghe dùng cho --voice-test (mặc định theo Cài đặt)",
    )
    ap.add_argument("--version", action="version", version=f"Dịch Tất {version_text()}")
    ap.add_argument(
        "--tray",
        action="store_true",
        help="mở thẳng xuống khay hệ thống (dùng khi tự mở cùng Windows)",
    )
    ap.add_argument(
        "--window-test",
        metavar="EXE",
        help="thử dịch cả cửa sổ của chương trình EXE (vd. masterduel.exe) kể cả khi không được"
        " chọn, trong --seconds giây rồi thoát; dùng kèm DICHTAT_TRACE",
    )
    ap.add_argument("--seconds", type=float, default=180.0, help="thời gian cho --window-test")
    _ensure_std_streams()
    args = ap.parse_args(argv)
    test_run = any(
        (
            args.self_test,
            args.e2e,
            args.voice_test,
            args.voice_dialogue_test,
            args.clip_test,
            args.render_test,
            args.window_test,
        )
    )
    _setup_logging(test_run)

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("Dịch Tất")
    settings = load_settings()

    if args.e2e:
        from dichtat.app.self_test import run_e2e

        return run_e2e(app, settings)
    if args.voice_test:
        from dichtat.app.self_test import run_voice_test

        if args.voice_source:
            settings = replace(settings, voice_source=args.voice_source)
        return run_voice_test(app, settings)
    if args.voice_dialogue_test:
        from dichtat.app.dialogue_test import run_dialogue_test

        models = [m.strip() for m in (args.stt or "").split(",") if m.strip()] or None
        modes = [m.strip().lower() for m in (args.denoise or "").split(",") if m.strip()]
        bad = [m for m in modes if m not in ("on", "off")]
        if bad:
            print(f"--denoise chỉ nhận on/off, không hiểu: {', '.join(bad)}", file=sys.stderr)
            return 2
        return run_dialogue_test(
            app,
            settings,
            light=args.light,
            models=models,
            denoise=[m == "on" for m in modes] or None,
            music_db=args.music_db,
        )
    if args.render_test:
        from dichtat.app.self_test import run_render_test

        return run_render_test(app, settings)
    if args.clip_test:
        from dichtat.app.self_test import run_clip_test

        return run_clip_test(app, settings)
    if args.self_test:
        from dichtat.app.self_test import run_self_test

        return run_self_test(app, settings)

    win_ref: list[MainWindow] = []
    single = SingleInstance(lambda: win_ref and win_ref[0].show_main())
    if not single.acquire():
        return 0  # bản đang chạy đã được báo hiện cửa sổ

    threading.Thread(
        target=lambda: prune_database(default_db()), name="prune-db", daemon=True
    ).start()
    grabber = ScreenGrabber()
    controller = SnipController(app, settings, grabber)
    hotkeys = GlobalHotkeys()
    errors = register_hotkeys(hotkeys, settings)
    actions = {
        "select": controller.select_region,
        "repeat": controller.repeat_region,
        "overlay": controller.toggle_overlay,
        "watch": controller.toggle_watch,
        "window": controller.toggle_window,
        "voice": controller.toggle_voice,
        "clipboard": controller.toggle_clipboard,
    }
    hotkeys.activated.connect(lambda name: actions[name]())
    for e in errors:
        log.warning(e)

    app.setWindowIcon(app_icon())
    win = MainWindow(controller, errors, available_ocr_langs(), hotkeys)
    win_ref.append(win)
    has_tray = QSystemTrayIcon.isSystemTrayAvailable()
    if has_tray:
        tray = TrayIcon(
            controller,
            show_main=win.show_main,
            open_settings=win.open_settings,
            open_history=win.open_history,
            quit_app=win.quit_app,
        )
        win.attach_tray(tray)
        tray.show()
        app.setQuitOnLastWindowClosed(False)
    else:
        log.info("Không có khay hệ thống: đóng cửa sổ chính là thoát app")
    if not (args.tray and has_tray):
        win.show()

    def _cleanup() -> None:
        single.release()
        hotkeys.unregister_all()
        controller.stop()
        grabber.close()

    app.aboutToQuit.connect(_cleanup)
    QTimer.singleShot(
        0,
        lambda: log.info(
            "Dịch Tất đã mở, phím tắt: %s",
            ", ".join(getattr(settings, f) for f in HOTKEY_FIELDS),
        ),
    )
    if args.window_test:
        QTimer.singleShot(
            1500,
            lambda: controller.run_window_test(args.window_test, args.seconds, app.quit),
        )
    t0 = time.perf_counter()
    code = app.exec()
    log.info("Thoát sau %.0f s", time.perf_counter() - t0)
    return code


if __name__ == "__main__":
    sys.exit(main())
