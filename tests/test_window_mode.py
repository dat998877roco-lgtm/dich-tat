import math
import os
import threading
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dichtat.app.settings import Settings  # noqa: E402
from dichtat.app.window_mode import (  # noqa: E402
    READING_BUSY_IDLE_S,
    READING_IDLE_S,
    AdaptiveOcr,
    RateGate,
    WindowScanner,
    take_batch,
    worth_translating,
)
from dichtat.core.chunks import split_chunks  # noqa: E402
from dichtat.core.models import OcrLine, Rect, Segment, TranslationContext  # noqa: E402
from dichtat.core.service import TranslationService  # noqa: E402
from dichtat.engines.translate.base import TranslationError  # noqa: E402
from dichtat.engines.translate.gemini import map_api_error, parse_retry_after  # noqa: E402
from dichtat.engines.translate.mock import MockTranslator  # noqa: E402
from dichtat.storage.db import Database  # noqa: E402

ORIGIN = Rect(100, 50, 480, 320)  # vị trí vùng nội dung cửa sổ game trên màn hình


# ----------------------------------------------------------------- giả lập game


class Scene:
    """Màn hình game giả: mỗi đoạn chữ là một ô đặc có giá trị điểm ảnh riêng.

    OCR giả nhận ra chữ bằng giá trị điểm ảnh, nên pipeline thật (so khung, cắt vùng đổi,
    gom dòng, tracker) chạy đúng như với ảnh thật.
    """

    def __init__(self):
        self.lock = threading.Lock()
        self.items: dict[str, Rect] = {}  # text -> rect theo toạ độ trong cửa sổ
        self.values: dict[int, str] = {}

    def set(self, items: dict[str, Rect]) -> None:
        with self.lock:
            self.items = dict(items)

    def render(self) -> np.ndarray:
        frame = np.zeros((ORIGIN.h, ORIGIN.w, 4), dtype=np.uint8)
        frame[:, :, 3] = 255
        with self.lock:
            for text, r in self.items.items():
                value = 40 + (sum(map(ord, text)) * 7) % 200
                while value in self.values and self.values[value] != text:
                    value = 40 + (value + 13 - 40) % 200
                self.values[value] = text
                frame[r.y : r.bottom, r.x : r.right, :3] = value
        return frame


class SceneOcr:
    def __init__(self, scene: Scene):
        self.scene = scene
        self.calls = 0
        self.closed = False

    def recognize(self, image, lang=None):
        self.calls += 1
        out = []
        channel = image[:, :, 0]
        for value in np.unique(channel):
            text = self.scene.values.get(int(value))
            if text is None:
                continue
            ys, xs = np.nonzero(channel == value)
            out.append(
                OcrLine(
                    text,
                    Rect(int(xs.min()), int(ys.min()), int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1),
                )
            )
        return out

    def close(self):
        self.closed = True


class SceneGrabber:
    def __init__(self, scene: Scene):
        self.scene = scene
        self.closed = False

    def grab(self, rect):
        assert rect == ORIGIN
        return self.scene.render(), rect

    def close(self):
        self.closed = True


class FakeApi:
    def __init__(self, hwnd=42, own=7):
        self.hwnd = hwnd
        self.own = own
        self.alive_flag = True
        self.fg = hwnd

    def foreground_window(self):
        return self.fg

    def is_own(self, hwnd):
        return hwnd == self.own

    def alive(self, hwnd):
        return self.alive_flag

    def is_foreground(self, hwnd):
        return self.fg == hwnd

    def rect(self, hwnd):
        return ORIGIN

    def title(self, hwnd):
        return "Game giả"

    def exe_name(self, hwnd):
        return "game_gia.exe"


class FlakyTranslator(MockTranslator):
    """Lần gọi đầu báo 429 kèm số giây cần đợi, sau đó dịch bình thường."""

    def __init__(self):
        super().__init__()
        self.failures = 1

    def translate(self, segments, ctx):
        if self.failures:
            self.failures -= 1
            self.calls.append(list(segments))
            raise TranslationError("quá nhanh", retryable=True, retry_after_s=0.2)
        return super().translate(segments, ctx)


def wait(qapp, cond, timeout=4.0):
    end = time.perf_counter() + timeout
    while time.perf_counter() < end:
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    qapp.processEvents()
    return cond()


DIALOG = "The blacksmith says your sword needs repair."
QUEST = "Quest: find the lost key"
HUD = "100/100"


def make_scanner(scene, translator, api=None, min_call_s=0.0, **kw):
    db = Database(":memory:")
    scanner = WindowScanner(
        ocr_factory=lambda lang: SceneOcr(scene),
        translator_factory=lambda name: translator,
        db_factory=lambda: db,
        grab_factory=lambda: SceneGrabber(scene),
        window_api=api or FakeApi(),
        interval_ms=200,
        min_call_s=min_call_s,
        settle_s=0.1,
        **kw,
    )
    return scanner, db


def texts(scanner):
    return {v.text for v in scanner.snapshot()}


# ----------------------------------------------------------------- phần thuần


def test_rate_gate_spacing_backoff_and_block():
    g = RateGate(min_interval_s=4.0, backoff_start_s=15.0, backoff_max_s=60.0)
    assert g.wait_time(0.0) == 0.0
    g.on_call(10.0)
    assert g.wait_time(11.0) == pytest.approx(3.0)
    assert g.wait_time(14.0) == 0.0

    # 429 có số giây máy chủ đề nghị: đợi đúng chừng đó (+1 s dự phòng)
    assert g.on_error(14.0, TranslationError("x", retryable=True, retry_after_s=20)) == 21.0
    assert g.wait_time(20.0) == pytest.approx(15.0)
    # Không có số giây: lùi dần 15, 30, 60 (chặn trên 60)
    g2 = RateGate(min_interval_s=0, backoff_start_s=15.0, backoff_max_s=60.0)
    delays = [g2.on_error(0.0, TranslationError("x", retryable=True)) for _ in range(4)]
    assert delays == [15.0, 30.0, 60.0, 60.0]
    # Máy chủ bận (503): lùi ngắn 3, 6, 12
    g4 = RateGate(min_interval_s=0)
    busy = TranslationError("bận", retryable=True, server_busy=True)
    assert [g4.on_error(0.0, busy) for _ in range(3)] == [3.0, 6.0, 12.0]
    assert g4.failures == 3
    g2.on_success()
    assert g2.on_error(0.0, TranslationError("x", retryable=True)) == 15.0

    # Hết lượt trong ngày: đợi 1 giờ rồi thử lại, không khóa hẳn
    g5 = RateGate()
    daily = TranslationError("hết ngày", retryable=True, daily_quota=True)
    assert g5.on_error(0.0, daily) == 3600.0
    assert g5.wait_time(10.0) == pytest.approx(3590.0) and g5.blocked_reason is None
    assert g5.wait_time(3600.0) == 0.0
    # Lỗi cài đặt (sai key): dừng hẳn tới khi reset
    g3 = RateGate()
    assert g3.on_error(0.0, TranslationError("sai key", fatal=True)) == math.inf
    assert g3.wait_time(1e9) == math.inf and g3.blocked_reason == "sai key"
    g3.reset()
    assert g3.wait_time(0.0) == 0.0
    # Một lượt hỏng (bị chặn nội dung, JSON hỏng): đợi ngắn rồi dịch tiếp, không khóa.
    # Trước đây lỗi này khóa luôn: giọng nói chỉ dịch được 2-3 câu đầu.
    g6 = RateGate(min_interval_s=0)
    bad = TranslationError("Phản hồi JSON không hợp lệ.")
    assert [g6.on_error(0.0, bad) for _ in range(3)] == [2.0, 4.0, 6.0]
    assert g6.blocked_reason is None and g6.wait_time(6.0) == 0.0
    with pytest.raises(ValueError):
        RateGate(min_interval_s=-1)


def test_worth_translating():
    assert worth_translating("Press E")
    assert worth_translating("剣を")
    assert not worth_translating("100/100")
    assert not worth_translating("12:45 x")
    assert not worth_translating("")
    # Mẩu OCR rác: ít chữ cái lẫn nhiều ký hiệu (Master Duel 25/12, làm model trên máy lặp chữ)
    assert not worth_translating("'_æy_2.E2_")
    for short in ("SHOP", "OK!", "Q&A", "第1話", "Lv.5", "P.S."):
        assert worth_translating(short), short
    # Lời thoại ngắn nhiều dấu câu vẫn dịch (laptop 25/12: bản đầu của luật trên bỏ cả câu này)
    for speech in (
        "...근데...",
        "……なに！？",
        "……是吗？",
        "...No!",
        "Oh...!?",
        '"...OK."',
        "什么？！！",
    ):
        assert worth_translating(speech), speech


def test_gemini_429_parsing():
    assert parse_retry_after("Quota exceeded. Please retry in 37.5s.") == 37.5
    assert parse_retry_after("{'retryDelay': '12s'}") == 12.0
    assert parse_retry_after("no hint") is None
    e = map_api_error(429, "RESOURCE_EXHAUSTED", "Please retry in 8s.", "m")
    assert e.retryable and e.retry_after_s == 8.0 and not e.daily_quota
    details = {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}
    d = map_api_error(429, "RESOURCE_EXHAUSTED", "Quota exceeded", "gemini-x", details)
    assert d.daily_quota and "trong ngày" in str(d) and "gemini-x" in str(d)


def test_service_lookup_separates_cache_and_misses(db):
    service = TranslationService(MockTranslator(), db)
    ctx = TranslationContext()
    service.translate([Segment(1, 1, "Hello")], ctx)
    hits, misses = service.lookup(
        [Segment(2, 1, "Hello"), Segment(3, 1, "New"), Segment(4, 1, " ")], ctx
    )
    assert [(t.region_id, t.from_cache) for t in hits] == [(2, True)]
    assert [s.region_id for s in misses] == [3]


def test_adaptive_ocr_skips_upscale_on_large_frames():
    class Ocr:
        def __init__(self):
            self.shapes = []

        def recognize(self, image, lang=None):
            self.shapes.append(image.shape[:2])
            return [OcrLine("tiny", Rect(0, 0, 20, 8))]

    ocr = Ocr()
    AdaptiveOcr(ocr, max_side_for_upscale=500).recognize(np.zeros((300, 800, 4), np.uint8))
    assert ocr.shapes == [(300, 800)]
    AdaptiveOcr(ocr, max_side_for_upscale=500).recognize(np.zeros((100, 200, 4), np.uint8))
    assert ocr.shapes[1:] == [(100, 200), (200, 400)]


# ----------------------------------------------------------------- bộ quét


def test_scanner_translates_window_in_one_call_and_skips_hud(qapp):
    scene = Scene()
    scene.set(
        {DIALOG: Rect(20, 200, 420, 30), QUEST: Rect(20, 20, 220, 30), HUD: Rect(380, 20, 80, 30)}
    )
    tr = MockTranslator()
    scanner, _ = make_scanner(scene, tr)
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}", f"[vi] {QUEST}"})
        assert len(tr.calls) == 1  # hai đoạn gom vào một lượt gọi
        assert [s.text for s in tr.calls[0]] == [DIALOG, QUEST]  # đoạn dài trước
        views = {v.text: v for v in scanner.snapshot()}
        assert views[f"[vi] {DIALOG}"].rect == Rect(ORIGIN.x + 20, ORIGIN.y + 200, 420, 30)
        assert scanner.window_rect() == ORIGIN
    finally:
        scanner.stop()
    assert not scanner.running


def test_scanner_retranslates_changed_text_and_uses_cache(qapp):
    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30)})
    tr = MockTranslator()
    scanner, _ = make_scanner(scene, tr, min_call_s=30.0)
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"})
        line2 = "Come back tomorrow."
        scene.set({line2: Rect(20, 200, 420, 30)})
        # Chữ đổi: bản dịch cũ ẩn ngay; lượt gọi mới phải đợi 30 s nên chưa có bản dịch
        assert wait(qapp, lambda: texts(scanner) == set())
        time.sleep(0.5)
        assert len(tr.calls) == 1
        # Quay lại câu cũ: vùng còn nhớ bản dịch của chữ nó từng có, hiện ngay, không tốn lượt gọi
        scene.set({DIALOG: Rect(20, 200, 420, 30)})
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"})
        assert len(tr.calls) == 1
    finally:
        scanner.stop()


def test_scanner_new_text_after_gate_opens(qapp):
    scene = Scene()
    scene.set({QUEST: Rect(20, 20, 220, 30)})
    tr = MockTranslator()
    scanner, _ = make_scanner(scene, tr, min_call_s=0.6)
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {QUEST}"})
        t0 = time.perf_counter()
        scene.set({QUEST: Rect(20, 20, 220, 30), DIALOG: Rect(20, 200, 420, 30)})
        assert wait(qapp, lambda: f"[vi] {DIALOG}" in texts(scanner))
        assert len(tr.calls) == 2 and [s.text for s in tr.calls[1]] == [DIALOG]
        assert time.perf_counter() - t0 >= 0.3  # có giãn nhịp, không gọi dồn
    finally:
        scanner.stop()


def test_scanner_pauses_when_game_not_focused_and_stops_when_closed(qapp):
    scene = Scene()
    scene.set({QUEST: Rect(20, 20, 220, 30)})
    api = FakeApi()
    api.fg = 99  # đang ở cửa sổ khác
    tr = MockTranslator()
    scanner, _ = make_scanner(scene, tr, api=api)
    active, finished = [], []
    scanner.active_changed.connect(active.append)
    scanner.finished.connect(finished.append)
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: active == [False])
        time.sleep(0.4)
        assert scanner.stats["scans"] == 0 and not tr.calls
        api.fg = 42
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {QUEST}"})
        assert active == [False, True]
        api.alive_flag = False
        assert wait(qapp, lambda: bool(finished))
        assert "đã đóng" in finished[0]
        assert wait(qapp, lambda: not scanner.running)
    finally:
        scanner.stop()


def test_scanner_backs_off_on_429_without_losing_text(qapp):
    scene = Scene()
    scene.set({QUEST: Rect(20, 20, 220, 30)})
    tr = FlakyTranslator()
    scanner, _ = make_scanner(scene, tr)
    notices = []
    scanner.notice.connect(lambda text, err: notices.append((text, err)))
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {QUEST}"})
        assert len(tr.calls) == 2  # lần 429 không tính là đã thử, lần sau dịch được
        # Lỗi tạm thời lần đầu: chỉ báo ở cửa sổ app, không hiện đè lên game
        assert notices and notices[0] == ("quá nhanh", False)
    finally:
        scanner.stop()


LOOP = "Zq loops forever here"


class PoisonTranslator(MockTranslator):
    """Đoạn LOOP làm model lặp chữ tới trần token: lượt nào có nó cũng trả phản hồi hỏng."""

    def translate(self, segments, ctx):
        if any(s.text == LOOP for s in segments):
            self.calls.append(list(segments))
            raise TranslationError("Bộ dịch trên máy trả lời dài bất thường, bỏ qua lượt này.")
        return super().translate(segments, ctx)


def test_bad_reply_is_traced_to_one_segment_which_stops_being_resent(qapp):
    """Laptop 25/12, Master Duel: một mẩu OCR rác làm Ollama lặp chữ; trước đây lỗi không tính là
    một lần thử nên đoạn đó bị gửi lại mãi và chặn cả hàng dịch. Lô hỏng thì gửi riêng từng đoạn:
    đoạn lành vẫn được dịch, đoạn gây lỗi thôi gửi sau max_attempts lần gửi riêng."""
    scene = Scene()
    scene.set({QUEST: Rect(20, 20, 220, 30), LOOP: Rect(20, 80, 220, 30)})
    tr = PoisonTranslator()
    scanner, _ = make_scanner(scene, tr)
    scanner.gate = RateGate(min_interval_s=0, backoff_start_s=0.01, backoff_max_s=0.05)
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: f"[vi] {QUEST}" in texts(scanner), timeout=8.0)
        assert wait(qapp, lambda: [len(c) for c in tr.calls].count(1) >= 2, timeout=8.0)
        time.sleep(1.5)
        qapp.processEvents()
        alone = [c for c in tr.calls if [s.text for s in c] == [LOOP]]
        assert len(alone) == 2  # max_attempts lần gửi riêng, rồi thôi
        assert f"[vi] {LOOP}" not in texts(scanner)
    finally:
        scanner.stop()


def test_scanner_reports_translator_creation_error(qapp):
    scene = Scene()
    db = Database(":memory:")

    def boom(name):
        raise TranslationError("Chưa có key Gemini")

    scanner = WindowScanner(
        lambda lang: SceneOcr(scene),
        boom,
        lambda: db,
        grab_factory=lambda: SceneGrabber(scene),
        window_api=FakeApi(),
        interval_ms=200,
    )
    finished = []
    scanner.finished.connect(finished.append)
    scanner.start(42, "en", "gemini")
    try:
        assert wait(qapp, lambda: bool(finished))
        assert "Chưa có key Gemini" in finished[0]
    finally:
        scanner.stop()


# ----------------------------------------------------------------- nối vào app


def test_controller_window_mode(qapp):
    from dichtat.app.snip_app import SnipController
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map  # noqa: PLC0415

    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30)})
    api = FakeApi()
    db = Database(":memory:")
    settings = Settings(translator="mock", window_interval_ms=200, window_min_call_ms=0)
    ctrl = SnipController(
        qapp,
        settings,
        FakeGrabber(Rect(0, 0, 800, 600)),
        ocr_factory=lambda lang: SceneOcr(scene) if lang == "en" else StaticOcr(),
        screen_maps=lambda: [screen_map(qapp)],
        save=lambda s: None,
        db_factory=lambda: db,
        window_api=api,
        window_grab_factory=lambda: SceneGrabber(scene),
        window_countdown_ms=50,
    )
    toggles, statuses = [], []
    ctrl.window_toggled.connect(toggles.append)
    ctrl.status.connect(statuses.append)
    try:
        # Phím tắt bấm khi đang ở cửa sổ của chính app: không bật, nhắc chuyển vào game
        api.fg = api.own
        ctrl.toggle_window()
        assert not ctrl.window_mode and toggles == [False]
        assert "Chuyển vào cửa sổ game" in statuses[-1]

        api.fg = api.hwnd
        ctrl.toggle_window()
        assert ctrl.window_mode and toggles[-1] is True

        def shown():
            return [it.text for it in ctrl.overlay._items] == [f"[vi] {DIALOG}"]

        assert wait(qapp, shown)
        item = ctrl.overlay._items[0]
        from dichtat.app.window_mode import cover_pad

        pad = cover_pad(30)  # khung che nới theo cỡ chữ (dòng cao 30 px)
        assert (item.x, item.y) == (ORIGIN.x + 20 - pad, ORIGIN.y + 200 - pad)
        assert (item.w, item.h) == (420 + 2 * pad, 30 + 2 * pad)
        assert ctrl.overlay.isVisible()

        # Chuyển sang cửa sổ khác: ẩn lớp phủ; quay lại game: hiện lại
        api.fg = 99
        assert wait(qapp, lambda: not ctrl.overlay.isVisible())
        api.fg = api.hwnd
        assert wait(qapp, lambda: ctrl.overlay.isVisible() and shown())

        # hwnd cho sẵn (bài thử e2e dựng cửa sổ mẫu trong chính app): được bật
        ctrl.stop_window()
        assert ctrl.start_window(api.own) and ctrl.window_mode
        ctrl.stop_window()
        ctrl.toggle_window()
        assert wait(qapp, shown)

        # Chọn vùng thủ công thì tắt chế độ cả cửa sổ
        ctrl.select_region()
        assert not ctrl.window_mode and toggles[-1] is False
        ctrl.selector.cancel()

        # Ô đánh dấu: đợi đếm ngược rồi mới lấy cửa sổ đang chọn
        ctrl.set_window(True)
        assert not ctrl.window_mode
        assert wait(qapp, lambda: ctrl.window_mode)

        # Game đóng: tự tắt và báo lý do
        api.alive_flag = False
        assert wait(qapp, lambda: not ctrl.window_mode)
        assert "đã đóng" in statuses[-1]
        assert not ctrl.overlay.isVisible()
    finally:
        ctrl.stop()


def test_scanner_scene_change_clears_old_translation_fast_and_traces(qapp, tmp_path):
    """Đóng menu/chuyển cảnh: bản dịch cũ mất ngay (kiểm tra nhanh giữa hai lần quét), quay
    lại màn hình cũ thì bản dịch từ bộ nhớ hiện ngay, không đợi chữ đứng yên. Ghi vết đủ."""
    from dichtat.app.trace import WindowTrace

    scene = Scene()
    scene.set({QUEST: Rect(20, 20, 220, 30), DIALOG: Rect(20, 200, 420, 30)})
    tr = MockTranslator()
    scanner, _ = make_scanner(scene, tr, quick_ms=100)
    scanner._interval = 2.0  # quét đầy đủ thưa: chỉ kiểm tra nhanh mới kịp xoá
    scanner._settle_s = 1.0
    scanner.trace_factory = lambda: WindowTrace(tmp_path / "trace")
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: len(texts(scanner)) == 2, timeout=6)
        t0 = time.perf_counter()
        scene.set({QUEST: Rect(20, 20, 220, 30)})  # hộp thoại đóng
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {QUEST}"})
        assert time.perf_counter() - t0 < 1.6  # không đợi hết nhịp quét 2 s
        calls = len(tr.calls)
        t0 = time.perf_counter()
        scene.set({QUEST: Rect(20, 20, 220, 30), DIALOG: Rect(20, 200, 420, 30)})
        assert wait(qapp, lambda: len(texts(scanner)) == 2, timeout=4)
        assert len(tr.calls) == calls  # từ bộ nhớ dịch
    finally:
        scanner.stop()
    lines = (tmp_path / "trace" / "trace.jsonl").read_text(encoding="utf-8").splitlines()
    kinds = {__import__("json").loads(x)["ev"] for x in lines}
    assert {"start", "window", "scan", "tr", "quick", "stop"} <= kinds
    assert any(p.suffix == ".jpg" for p in (tmp_path / "trace").iterdir())


def test_drop_overlapping_translations():
    from dichtat.app.window_mode import RegionView, drop_overlapping

    def v(i, rect):
        return RegionView(i, rect, f"t{i}", (0, 0, 0), (255, 255, 255))

    merged = v(1, Rect(100, 100, 190, 116))  # OCR gộp hai nút
    a = v(2, Rect(100, 100, 190, 36))
    b = v(3, Rect(110, 180, 160, 36))
    other = v(4, Rect(400, 100, 100, 30))
    edge = v(5, Rect(285, 100, 40, 30))  # chỉ chạm mép
    out = drop_overlapping([a, b, merged, other, edge])
    assert [x.region_id for x in out] == [1, 5, 4]


class CoveredApi(FakeApi):
    """Có cửa sổ chương trình khác (khung chat ghim trên cùng) nằm đè lên game."""

    def __init__(self):
        super().__init__()
        self.covers: list[Rect] = []

    def occluders(self, hwnd):
        return list(self.covers)


def test_scanner_ignores_text_of_windows_covering_the_game(qapp):
    """Khung chat của app khác đè lên game: không đọc, không dịch, không vẽ chữ dịch lên đó;
    dòng game bị che mất một nửa cũng không dịch. Cửa sổ dời đi thì chữ game hiện lại."""
    chat = "Claude is working 12 seconds"
    half = "Half hidden line"
    scene = Scene()
    scene.set(
        {
            QUEST: Rect(20, 20, 220, 30),
            DIALOG: Rect(20, 200, 420, 30),
            chat: Rect(330, 60, 140, 24),
            half: Rect(120, 130, 220, 20),
        }
    )
    api = CoveredApi()
    api.covers = [Rect(ORIGIN.x + 290, ORIGIN.y - 30, 400, 195)]  # che x 290.., y ..165
    tr = MockTranslator()
    scanner, _ = make_scanner(scene, tr, api=api, quick_ms=100)
    scanner.start(42, "en", "mock")
    try:
        ok = wait(qapp, lambda: texts(scanner) == {f"[vi] {QUEST}", f"[vi] {DIALOG}"})
        assert ok, texts(scanner)
        time.sleep(0.5)
        sent = {s.text for call in tr.calls for s in call}
        assert chat not in sent and half not in sent
        assert all(
            v.rect.intersection(api.covers[0]) is None for v in scanner.snapshot()
        )  # không vẽ lên cửa sổ khác
        frame, origin = scanner.latest_frame()
        assert not frame[70, 350, :3].any()  # phần bị che đã tô đen, vết không chụp lại

        # Khung chat kéo xuống che hộp thoại: bản dịch hộp thoại mất ngay
        t0 = time.perf_counter()
        api.covers = [Rect(ORIGIN.x, ORIGIN.y + 190, ORIGIN.w, 60)]
        assert wait(qapp, lambda: f"[vi] {DIALOG}" not in texts(scanner)), texts(scanner)
        assert time.perf_counter() - t0 < 1.5
        # Dời hẳn đi: hộp thoại hiện lại từ bộ nhớ dịch, chữ game vừa lộ ra được dịch
        api.covers = []
        ok = wait(qapp, lambda: {f"[vi] {DIALOG}", f"[vi] {half}"} <= texts(scanner))
        assert ok, texts(scanner)
    finally:
        scanner.stop()


def test_covered_parts_and_mask():
    from dichtat.app.window_mode import covered_parts, mask_covered
    from dichtat.core.pipeline import touches_hidden

    win = Rect(100, 50, 200, 100)
    parts = covered_parts([Rect(250, 0, 500, 500), Rect(0, 0, 50, 50), Rect(120, 60, 10, 10)], win)
    assert parts == [Rect(250, 50, 50, 100), Rect(120, 60, 10, 10)]
    frame = np.full((100, 200, 4), 200, dtype=np.uint8)
    mask_covered(frame, win, parts)
    assert not frame[0, 150:, :3].any() and frame[0, 149, 0] == 200
    assert frame[15, 25, 0] == 0 and frame[0, 0, 0] == 200
    assert (frame[:, :, 3] == 200).all()  # kênh alpha giữ nguyên
    assert touches_hidden(Rect(200, 60, 47, 10), parts)  # sát mép 3 px
    assert not touches_hidden(Rect(200, 60, 40, 10), parts)


def test_scanner_can_scan_without_focus_for_unattended_test(qapp):
    scene = Scene()
    scene.set({QUEST: Rect(20, 20, 220, 30)})
    api = FakeApi()
    api.fg = 999  # người dùng đang ở cửa sổ khác
    tr = MockTranslator()
    scanner, _ = make_scanner(scene, tr, api=api)
    scanner.follow_focus = False
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {QUEST}"})
    finally:
        scanner.stop()


def test_identical_translation_is_not_drawn(qapp):
    """Bản dịch y như chữ gốc (chữ cách điệu đọc ra vô nghĩa, tên riêng): để nguyên chữ gốc."""
    logo = "IDI-JEL"
    scene = Scene()
    scene.set({QUEST: Rect(20, 20, 220, 30), logo: Rect(260, 100, 200, 47)})

    class Echo(MockTranslator):
        def translate(self, segments, ctx):
            out = super().translate(segments, ctx)
            return {s.region_id: (s.text if s.text == logo else out[s.region_id]) for s in segments}

    scanner, _ = make_scanner(scene, Echo())
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {QUEST}"})
        time.sleep(0.4)
        assert texts(scanner) == {f"[vi] {QUEST}"}
    finally:
        scanner.stop()


def test_faded_region_is_not_drawn():
    """Chữ bị bảng trong mờ đè (pipeline đánh dấu faded): không vẽ bản dịch đè lên bảng."""
    from dichtat.core.models import TextBlock, Translation

    scanner, _ = make_scanner(Scene(), MockTranslator())
    frame = np.zeros((200, 400, 4), np.uint8)
    frame[20:50, 20:240, :3] = 200
    scanner._frame, scanner._origin = frame, Rect(0, 0, 400, 200)
    tracker = scanner._tracker
    (region,) = tracker.update([TextBlock((), Rect(20, 20, 220, 30), QUEST)]).changed
    assert tracker.accept(Translation(region.region_id, region.version, f"[vi] {QUEST}"))
    assert [v.text for v in scanner.snapshot()] == [f"[vi] {QUEST}"]
    region.faded = True
    assert scanner.snapshot() == []
    region.faded = False
    assert [v.text for v in scanner.snapshot()] == [f"[vi] {QUEST}"]


def test_views_carry_source_alignment():
    """Bản dịch vẽ căn như chữ gốc; menu mất bớt mục thì mục còn lại không dời ngang."""
    from dichtat.core.models import TextBlock, Translation

    scanner, _ = make_scanner(Scene(), MockTranslator())
    frame = np.zeros((400, 600, 4), np.uint8)
    scanner._frame, scanner._origin = frame, Rect(0, 0, 600, 400)
    subtitle = (
        OcrLine("I waited here for you", Rect(300, 20, 280, 20)),
        OcrLine("all afternoon.", Rect(380, 48, 120, 20)),
    )
    menu = [
        TextBlock((), Rect(20, 100, 120, 20), "Start the game"),
        TextBlock((), Rect(20, 150, 60, 20), "Settings"),
    ]
    joined = TextBlock(subtitle, Rect(300, 20, 280, 48), "I waited here for you all afternoon.")
    for region in scanner._tracker.update([joined, *menu]).changed:
        assert scanner._tracker.accept(
            Translation(region.region_id, region.version, f"[vi] {region.source_text}")
        )
    assert [v.align for v in scanner.snapshot()] == ["center", "left", "left"]
    gone = scanner._tracker.regions()[-1].region_id
    scanner._tracker.remove([gone])
    assert [v.align for v in scanner.snapshot()] == ["center", "left"]


def test_views_carry_source_size_for_one_line_labels_only():
    from dichtat.core.models import TextBlock, Translation

    scanner, _ = make_scanner(Scene(), MockTranslator())
    frame = np.zeros((400, 600, 4), np.uint8)
    for x in range(24, 130, 8):  # nét chữ cao 18 px trong khung cao 30 px
        frame[106:124, x : x + 3, :3] = 230
        frame[206:224, x : x + 3, :3] = 230
    scanner._frame, scanner._origin = frame, Rect(0, 0, 600, 400)
    one = (OcrLine("START THE GAME", Rect(20, 100, 120, 30)),)
    two = (
        OcrLine("I waited here", Rect(20, 200, 120, 30)),
        OcrLine("for you.", Rect(20, 235, 80, 30)),
    )
    blocks = [
        TextBlock(one, one[0].rect, "START THE GAME"),
        TextBlock(two, Rect(20, 200, 120, 65), "I waited here for you."),
    ]
    for region in scanner._tracker.update(blocks).changed:
        assert scanner._tracker.accept(
            Translation(region.region_id, region.version, f"[vi] {region.source_text}")
        )
    label, para = scanner.snapshot()
    assert label.ink.px == pytest.approx(18 / 0.72) and para.ink is None
    assert (label.ink.left, label.ink.right) == (4, 9)
    scanner._comic_on = True  # bong bóng thoại: chữ dịch được to hết chỗ
    scanner._looks.clear()
    assert [v.ink for v in scanner.snapshot()] == [None, None]


def test_long_translation_uses_spare_room_only_when_allowed():
    from dichtat.core.models import TextBlock, Translation

    scanner, _ = make_scanner(Scene(), MockTranslator())
    frame = np.zeros((400, 600, 4), np.uint8)
    for x in (*range(24, 116, 8), *range(324, 376, 8)):
        frame[106:124, x : x + 3, :3] = 230
    scanner._frame, scanner._origin = frame, Rect(0, 0, 600, 400)
    lines = [
        OcrLine("START THE GAME", Rect(20, 100, 100, 30)),
        OcrLine("Level 5", Rect(320, 100, 60, 30)),
    ]
    blocks = [TextBlock((ln,), ln.rect, ln.text) for ln in lines]
    for region in scanner._tracker.update(blocks).changed:
        assert scanner._tracker.accept(
            Translation(region.region_id, region.version, f"[vi] {region.source_text}")
        )
    before = {v.text: v for v in scanner.snapshot()}
    assert all(v.text_rect is None for v in before.values())
    scanner.use_spare_room = True
    scanner._looks.clear()
    after = {v.text: v for v in scanner.snapshot()}
    label, level = after["[vi] START THE GAME"], after["[vi] Level 5"]
    assert label.rect == before["[vi] START THE GAME"].rect  # phần che chữ gốc không đổi
    assert label.text_rect.right > label.rect.right + 30
    left = level.rect if level.text_rect is None else level.text_rect
    assert label.text_rect.right <= left.x  # hai đoạn không nới đè lên nhau


def test_text_still_appearing_letter_by_letter_waits_for_model():
    """Hội thoại chạy từng chữ: lần đọc sau dài hơn đang chờ xác nhận thì chưa gọi model (kết
    quả cho câu dở dang sẽ bị bỏ, còn phí một lượt). Đọc lệch vài ký tự thì vẫn gọi như thường."""
    from dichtat.app.window_mode import is_growing
    from dichtat.core.models import TextBlock

    scanner, _ = make_scanner(Scene(), MockTranslator())
    tracker = scanner._tracker
    box = Rect(20, 300, 500, 30)
    (line,) = tracker.update([TextBlock((), box, "Welcome back,")]).changed
    tracker.update([TextBlock((), box, "Welcome back, duelist!")])
    assert line.pending_text == "Welcome back, duelist!" and is_growing(line)
    segments, settled, next_due = scanner._ready_segments(100.0)
    assert [s.text for s in segments] == ["Welcome back,"]
    assert settled == set() and next_due is not None
    # Câu chạy xong, thấy lại đúng câu đó: nhận câu đầy đủ, gọi model được.
    tracker.update([TextBlock((), box, "Welcome back, duelist!")])
    assert not is_growing(line)
    segments, settled, _ = scanner._ready_segments(101.0)
    assert [s.text for s in segments] == ["Welcome back, duelist!"]
    assert settled == {(line.region_id, line.version)}
    # Nhãn đọc lệch một ký tự (chờ xác nhận nhưng không dài thêm): không phải chữ đang hiện dần.
    (label,) = tracker.update([TextBlock((), Rect(20, 20, 220, 30), "Gold Pass")]).changed
    tracker.update([TextBlock((), Rect(20, 20, 220, 30), "Gold Pasa")])
    assert label.pending_text is not None and not is_growing(label)


def test_speaker_name_waits_for_dialogue_still_appearing():
    """Game: tên người nói đã đứng yên nhưng lời thoại ngay dưới còn hiện dần: chưa gửi riêng cái
    tên (phí một lượt model, câu thoại phải chờ lượt sau); lời thoại xong thì gửi cả hai. Nhãn ở xa
    lời thoại thì gửi như thường."""
    from dichtat.app.window_mode import SPEAKER_HOLD_S
    from dichtat.core.models import TextBlock

    scanner, _ = make_scanner(Scene(), MockTranslator())
    tracker = scanner._tracker
    name_box, body_box, far_box = (
        Rect(20, 262, 80, 24),
        Rect(20, 300, 500, 30),
        Rect(900, 20, 90, 24),
    )
    blocks = [
        TextBlock((), name_box, "Guide"),
        TextBlock((), body_box, "Welcome back,"),
        TextBlock((), far_box, "Missions"),
    ]
    name, body, far = tracker.update(blocks).changed
    for r in (name, body, far):
        scanner._settle[r.region_id] = (r.version, 99.0)  # cả ba hiện lúc 99 s
    tracker.update([blocks[0], TextBlock((), body_box, "Welcome back, duelist!"), blocks[2]])
    _, settled, next_due = scanner._ready_segments(100.0)
    assert settled == {(far.region_id, far.version)} and next_due is not None
    # Chữ bên dưới đổi mãi (đồng hồ, số đếm): nhãn không chờ quá SPEAKER_HOLD_S.
    _, settled, _ = scanner._ready_segments(99.0 + SPEAKER_HOLD_S)
    assert (name.region_id, name.version) in settled
    tracker.update([blocks[0], TextBlock((), body_box, "Welcome back, duelist!"), blocks[2]])
    _, settled, _ = scanner._ready_segments(101.0)
    assert settled == {(r.region_id, r.version) for r in (name, body, far)}


def test_cover_pad_grows_with_text_size():
    from dichtat.app.window_mode import cover_pad

    assert cover_pad(14) == 3 and cover_pad(30) == 4 and cover_pad(45) == 5 and cover_pad(90) == 6


def test_take_batch_caps_segments_and_characters():
    segs = [Segment(i, 1, "x" * n) for i, n in enumerate((150, 150, 150, 900, 10))]
    assert [s.region_id for s in take_batch(segs, 12, 320)] == [0, 1]
    assert [s.region_id for s in take_batch(segs[3:], 12, 320)] == [3]  # đoạn dài vẫn đi một mình
    assert [s.region_id for s in take_batch(segs, 2, 10_000)] == [0, 1]
    assert take_batch([], 12, 320) == []


def test_reading_with_local_model_sends_few_characters_per_call(qapp):
    """Đọc web bằng Ollama: mỗi lượt chỉ ~320 ký tự, đoạn trên cùng có bản dịch trước; Gemini và
    kiểu game giữ lô lớn như cũ."""
    spy = MockTranslator()
    calls = []
    real = spy.translate
    spy.translate = lambda segments, ctx: (
        calls.append([s.region_id for s in segments]) or real(segments, ctx)
    )
    scanner, db = make_scanner([], spy)
    service = TranslationService(spy, db)
    segs = [Segment(i, 1, f"Paragraph {i}: " + "word " * 25) for i in range(6)]
    scanner._ready_segments = lambda now: (segs, {(s.region_id, s.version) for s in segs}, None)
    scanner._is_current = lambda s: True
    scanner.follow_scroll, scanner.translator_name = True, "ollama"
    scanner._translate_step(service, TranslationContext(), threading.Event())
    assert calls[-1] == [0, 1]
    scanner.translator_name = "gemini"
    segs[:] = [Segment(i + 10, 1, s.text + " again") for i, s in enumerate(segs)]
    scanner._translate_step(service, TranslationContext(), threading.Event())
    assert len(calls[-1]) == 6


def test_browser_window_scans_only_the_page_area():
    """Thanh địa chỉ và tên thẻ của trình duyệt không bị dịch, vẽ đè (laptop 24/12)."""
    from dichtat.app.window_mode import Win32WindowApi

    class FakeWin32:
        exe = "msedge.exe"
        page = Rect(0, 130, 1600, 870)
        calls = 0

        def is_minimized(self, hwnd):
            return False

        def client_rect(self, hwnd):
            return Rect(0, 0, 1600, 1000)

        def window_exe_name(self, hwnd):
            FakeWin32.calls += 1
            return self.exe

        def browser_content_rect(self, hwnd):
            return self.page

    api = Win32WindowApi.__new__(Win32WindowApi)
    api._w, api._browser = FakeWin32(), {}
    assert api.rect(1) == Rect(0, 130, 1600, 870)
    assert api.rect(1) == Rect(0, 130, 1600, 870) and FakeWin32.calls == 1  # nhớ theo cửa sổ
    FakeWin32.page = Rect(0, 900, 1600, 100)  # khung nhỏ lạ (thanh bên): dùng cả cửa sổ
    assert api.rect(1) == Rect(0, 0, 1600, 1000)
    FakeWin32.page = None  # Firefox: không có khung trang riêng
    assert api.rect(1) == Rect(0, 0, 1600, 1000)
    FakeWin32.exe = "masterduel.exe"
    FakeWin32.page = Rect(0, 130, 1600, 870)
    assert api.rect(2) == Rect(0, 0, 1600, 1000)  # game: cả vùng nội dung như cũ


class DraftTranslator:
    """Bộ dịch nháp giả: dịch tức thì, đánh dấu [nháp]; không ghi bộ nhớ như bản thật."""

    last_cacheable = False

    def __init__(self):
        self.calls = []

    @property
    def model_id(self):
        return "nhap-gia"

    def translate(self, segments, ctx):
        self.calls.append([s.text for s in segments])
        return {s.region_id: f"[nháp] {s.text}" for s in segments}


class SlowTranslator(MockTranslator):
    def __init__(self, delay):
        super().__init__()
        self.delay = delay

    def translate(self, segments, ctx):
        time.sleep(self.delay)
        return super().translate(segments, ctx)


def test_reading_shows_draft_at_once_then_main_translation_replaces_it(qapp):
    """Đọc web: bộ dịch chính chậm (Ollama trên laptop ~100-140 ký tự/giây) thì chữ vừa hiện có
    bản nháp ngay, bản dịch chính thay vào đúng khung đó sau; bản nháp không vào bộ nhớ dịch."""
    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30)})
    drafter = DraftTranslator()
    langs = []
    scanner, db = make_scanner(
        scene,
        SlowTranslator(1.0),
        draft_factory=lambda lang: langs.append(lang) or drafter,
    )
    scanner.start(42, "en", "ollama", follow_scroll=True)
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[nháp] {DIALOG}"}, 1.5)
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"}, 4.0)
        assert langs == ["en"] and scanner.stats["drafts"] == 1
        assert drafter.calls == [[DIALOG]]
        rows = db._conn().execute("SELECT translated FROM translation_cache").fetchall()
        assert rows and all(not r[0].startswith("[nháp]") for r in rows)
    finally:
        scanner.stop()


def test_game_mode_and_missing_draft_model_keep_old_behaviour(qapp):
    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30)})
    drafter = DraftTranslator()
    scanner, _ = make_scanner(scene, MockTranslator(), draft_factory=lambda lang: drafter)
    scanner.start(42, "en", "mock")  # game: không dời theo cuộn, không có bản nháp
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"})
        assert drafter.calls == []
    finally:
        scanner.stop()

    def broken(lang):
        raise RuntimeError("không có sentencepiece")

    scanner, _ = make_scanner(scene, MockTranslator(), draft_factory=broken)
    scanner.start(42, "en", "mock", follow_scroll=True)
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"})
    finally:
        scanner.stop()


def test_game_drafts_long_lines_but_not_button_labels(qapp):
    """Game bật bản nháp: câu thoại có bản nháp ngay rồi bản dịch chính thay vào; nhãn nút một hai
    từ chờ bản dịch chính (bộ dịch nhanh hay dịch sai nghĩa nhãn ngắn)."""
    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30), "Duel Pass": Rect(20, 40, 120, 30)})
    drafter = DraftTranslator()
    scanner, _ = make_scanner(scene, SlowTranslator(1.0), draft_factory=lambda lang: drafter)
    scanner.game_draft = True
    scanner.start(42, "en", "ollama")
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[nháp] {DIALOG}"}, 2.0)
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}", "[vi] Duel Pass"}, 5.0)
        assert drafter.calls == [[DIALOG]]
    finally:
        scanner.stop()


def test_game_draft_waits_for_text_that_is_still_changing(qapp):
    from dichtat.core.models import TextBlock

    now = [100.0]
    scanner, _ = make_scanner(
        Scene(), MockTranslator(), draft_factory=lambda lang: None, clock=lambda: now[0]
    )
    rect = Rect(20, 200, 420, 30)
    tracker = scanner._tracker
    r = tracker.update([TextBlock((), rect, "Welcome back to the")]).changed[0]
    scanner._settle[r.region_id] = (r.version, now[0])
    assert scanner.draft_pick() is None  # vừa đọc được: có thể chỉ là nền đọc nhầm
    now[0] += 0.3
    assert scanner.draft_pick().batch[0].text == "Welcome back to the"
    tracker.update([TextBlock((), rect, "Welcome back to the old")])
    assert scanner.draft_pick() is None  # chữ đang chạy từng chữ
    ja = tracker.update([TextBlock((), Rect(20, 300, 200, 30), "早くここから逃げよう")]).changed[0]
    assert [s.region_id for s in scanner.draft_pick().batch] == [ja.region_id]


def test_worth_translating_skips_hud_numbers_and_player_handles():
    """Master Duel 24/12: "LP 8000" và tên "000ku@joker" bị dịch rồi vẽ đè lệch lên chữ gốc."""
    assert not worth_translating("LP 8000")
    assert not worth_translating("HP 120/300")
    assert not worth_translating("000ku@joker")
    assert worth_translating("Turn 2")
    assert worth_translating("Lv 5")
    assert worth_translating("Send it to admin@example.com please")


def test_reading_waits_for_page_to_stop_before_main_model_when_drafts_exist(qapp):
    """Có bản nháp thì lúc trang còn cuộn không gọi model chính (kết quả về thì đoạn đã trôi qua,
    chỉ tốn CPU); trang đứng yên READING_IDLE_S giây mới gọi. Không có bản nháp thì gọi như cũ."""
    spy = MockTranslator()
    now = [100.0]
    scanner, db = make_scanner([], spy, clock=lambda: now[0])
    service = TranslationService(spy, db)
    segs = [Segment(1, 1, "Paragraph that just scrolled into view.")]
    scanner._ready_segments = lambda t: (segs, {(1, 1)}, None)
    scanner._is_current = lambda s: True
    scanner.follow_scroll, scanner.translator_name = True, "ollama"
    scanner._drafting, scanner._last_scroll_t = True, 99.8
    wait_s = scanner._translate_step(service, TranslationContext(), threading.Event())
    assert spy.calls == [] and wait_s == pytest.approx(READING_IDLE_S - 0.2)
    now[0] = 99.8 + READING_IDLE_S + 0.1
    scanner._translate_step(service, TranslationContext(), threading.Event())
    assert len(spy.calls) == 1
    scanner._drafting, scanner._last_scroll_t = False, now[0]
    segs[:] = [Segment(2, 1, "Another paragraph without a draft.")]
    scanner._ready_segments = lambda t: (segs, {(2, 1)}, None)
    scanner._translate_step(service, TranslationContext(), threading.Event())
    assert len(spy.calls) == 2


# Câu khác nhau bằng chữ, không chỉ bằng số (bộ nhớ dịch coi câu chỉ khác số là cùng một câu).
LONG_SENTENCES = [
    f"The {w} sentence is long enough to fill a good part of the line on this page."
    for w in ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
]
LONG_PARAGRAPH = " ".join(LONG_SENTENCES)
LONG_PARTS = [
    " ".join(LONG_SENTENCES[0:3]),
    " ".join(LONG_SENTENCES[3:6]),
    " ".join(LONG_SENTENCES[6:8]),
]


def test_split_chunks_groups_sentences_and_leaves_short_text_whole():
    assert split_chunks(LONG_PARAGRAPH) == LONG_PARTS
    assert all(len(p) <= 300 for p in LONG_PARTS)
    assert split_chunks("Short one. Another.") == ["Short one. Another."]
    assert split_chunks("") == []
    one = "word " * 120  # không có dấu câu: không cắt giữa câu
    assert split_chunks(one) == [one.strip()]
    long_sentence = "x" * 400 + ". Tail sentence here."
    assert split_chunks(long_sentence, min_total=100) == ["x" * 400 + ".", "Tail sentence here."]


def test_reading_long_paragraph_is_translated_part_by_part(qapp):
    """Laptop 24/12: đoạn 1.570-2.111 ký tự gửi một lần làm Ollama bận 13-18 s, không hiện gì và
    chặn cả chương mới. Giờ dịch từng nhóm câu: phần đầu hiện trước (phần sau tạm giữ chữ gốc),
    rồi thay dần đến đủ cả đoạn."""
    scene = Scene()
    scene.set({LONG_PARAGRAPH: Rect(20, 200, 1500, 30)})
    tr = SlowTranslator(0.4)
    scanner, db = make_scanner(scene, tr)
    scanner.start(42, "en", "ollama", follow_scroll=True)
    try:
        partial = f"[vi] {LONG_PARTS[0]} {LONG_PARTS[1]} {LONG_PARTS[2]}"
        assert wait(qapp, lambda: texts(scanner) == {partial}, 3.0)
        final = " ".join(f"[vi] {p}" for p in LONG_PARTS)
        assert wait(qapp, lambda: texts(scanner) == {final}, 4.0)
        assert [[s.text for s in call] for call in tr.calls] == [[p] for p in LONG_PARTS]
        region = scanner._tracker.regions()[0]
        assert not region.needs_final
    finally:
        scanner.stop()
    # Lần sau gặp lại cùng đoạn: các nhóm câu lấy từ bộ nhớ dịch, không gọi model.
    tr2 = MockTranslator()
    scanner2, _ = make_scanner(scene, tr2)
    scanner2._db_factory = lambda: db
    scanner2.start(42, "en", "ollama", follow_scroll=True)
    try:
        assert wait(qapp, lambda: texts(scanner2) == {final}, 3.0)
        assert tr2.calls == []
    finally:
        scanner2.stop()


def test_reading_long_paragraph_drafts_part_by_part_then_final_replaces(qapp):
    scene = Scene()
    scene.set({LONG_PARAGRAPH: Rect(20, 200, 1500, 30)})
    drafter = DraftTranslator()
    scanner, _ = make_scanner(scene, SlowTranslator(0.8), draft_factory=lambda lang: drafter)
    scanner.start(42, "en", "ollama", follow_scroll=True)
    try:
        drafts = " ".join(f"[nháp] {p}" for p in LONG_PARTS)
        assert wait(qapp, lambda: texts(scanner) == {drafts}, 1.5)
        mixed = f"[vi] {LONG_PARTS[0]} " + " ".join(f"[nháp] {p}" for p in LONG_PARTS[1:])
        assert wait(qapp, lambda: texts(scanner) == {mixed}, 2.0)
        final = " ".join(f"[vi] {p}" for p in LONG_PARTS)
        assert wait(qapp, lambda: texts(scanner) == {final}, 4.0)
        assert drafter.calls == [[p] for p in LONG_PARTS]
    finally:
        scanner.stop()


def test_game_mode_sends_long_text_whole():
    """Game không dời theo cuộn: hộp thoại dài vẫn gửi cả đoạn như cũ (đủ ngữ cảnh)."""
    scanner, _ = make_scanner(Scene(), MockTranslator())
    seg = Segment(1, 1, LONG_PARAGRAPH)
    assert scanner._chunked(seg) is None
    scanner.follow_scroll = True
    assert scanner._chunked(seg).parts == LONG_PARTS
    assert scanner._chunked(Segment(2, 1, "Short text.")) is None


def test_reading_waits_longer_while_user_keeps_scrolling(qapp):
    """Cuộn đều mỗi 3 s: đợi 2,5 s vẫn để lượt gọi model chính bắt đầu giữa hai lần cuộn rồi về
    khi đoạn đã trôi qua. Cuộn liền từ 3 lần trong 10 s thì đợi 4 s; một lần cuộn kéo dài qua
    nhiều lần quét chỉ tính một lần."""
    scanner, _ = make_scanner(Scene(), MockTranslator())
    for t in (0.0, 0.25, 0.5):  # một lần cuộn, thấy ở ba lần quét liền
        scanner._saw_scroll(t)
    assert len(scanner._scroll_starts) == 1
    assert scanner._reading_idle_needed(1.0) == READING_IDLE_S
    scanner._saw_scroll(3.0)
    scanner._saw_scroll(6.0)
    assert scanner._reading_idle_needed(8.5) == READING_BUSY_IDLE_S
    assert scanner._reading_idle_needed(17.0) == READING_IDLE_S  # đã dừng đọc một lúc


def test_comic_mode_uses_detector_only_when_reading_and_survives_errors(qapp):
    class NoBubbles:
        def __init__(self):
            self.calls = 0

        def detect(self, image):
            self.calls += 1
            return []  # không có bong bóng nào: chữ trên trang không phải lời thoại

    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30)})
    det = NoBubbles()
    scanner, _ = make_scanner(scene, MockTranslator(), comic_provider=lambda: det)
    scanner.start(42, "en", "mock", follow_scroll=True)
    try:
        assert wait(qapp, lambda: det.calls >= 1, 3.0)
        qapp.processEvents()
        time.sleep(0.3)
        assert texts(scanner) == set()
    finally:
        scanner.stop()
    det2 = NoBubbles()
    scanner, _ = make_scanner(scene, MockTranslator(), comic_provider=lambda: det2)
    scanner.start(42, "en", "mock")  # game: không dùng bộ dò
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"})
        assert det2.calls == 0
    finally:
        scanner.stop()

    def broken():
        raise RuntimeError("onnxruntime hỏng")

    scanner, _ = make_scanner(scene, MockTranslator(), comic_provider=broken)
    scanner.start(42, "en", "mock", follow_scroll=True)
    try:  # bộ dò lỗi: đọc như trang thường
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"})
    finally:
        scanner.stop()


def test_stacked_paragraph_boxes_overlapping_by_a_line_are_separated():
    from dichtat.app.window_mode import separate_stacked

    a, b = Rect(5, 4, 900, 225), Rect(5, 211, 900, 202)  # chồng 18 điểm ảnh (một dòng)
    assert separate_stacked([a, b]) == [Rect(5, 4, 900, 207), b]
    assert separate_stacked([b, a]) == [b, Rect(5, 4, 900, 207)]
    # Chồng nhiều (một khung nằm gần trọn trong khung kia) thì không cắt: để drop_overlapping xét
    big, inner = Rect(0, 0, 900, 300), Rect(0, 100, 900, 150)
    assert separate_stacked([big, inner]) == [big, inner]
    # Hai cột cạnh nhau không đụng nhau
    left, right = Rect(0, 0, 400, 100), Rect(420, 50, 400, 100)
    assert separate_stacked([left, right]) == [left, right]


def test_short_dialogue_line_overlapped_by_two_line_box_is_separated():
    """Laptop 24/12 (1920x1080, 100%): '"Come here: child...' [148,558,1132,56] đè 14 điểm ảnh lên
    '"Very well—and this offer...' [149,600,374,34], chồng 9,4 giây."""
    from dichtat.app.window_mode import separate_stacked

    a, b = Rect(148, 558, 1132, 56), Rect(149, 600, 374, 34)
    assert separate_stacked([a, b]) == [Rect(148, 558, 1132, 42), b]


def test_low_confidence_lines_are_read_again_zoomed():
    """RapidOCR (Nhật, Trung, Hàn): dòng tin cậy dưới 0,9 cắt riêng, phóng 2 lần, đọc lại."""
    from dichtat.app.window_mode import AdaptiveOcr
    from dichtat.core.models import OcrLine

    class Engine:
        handles_small_text = True

        def __init__(self):
            self.shapes = []

        def recognize(self, image, lang=None):
            self.shapes.append(image.shape[:2])
            if image.shape[:2] == (200, 400):
                return [
                    OcrLine("뭐0이건", Rect(20, 40, 120, 24), 0.62),
                    OcrLine("확실한 줄", Rect(20, 100, 120, 24), 0.98),
                ]
            # ảnh cắt dòng đầu (nới 8 điểm ảnh) phóng 2 lần
            return [OcrLine("뭐야 이건", Rect(16, 16, 240, 48), 0.95)]

    eng = Engine()
    lines = AdaptiveOcr(eng).recognize(np.zeros((200, 400, 4), np.uint8), "ko")
    assert [(ln.text, ln.rect) for ln in lines] == [
        ("뭐야 이건", Rect(20, 40, 120, 24)),
        ("확실한 줄", Rect(20, 100, 120, 24)),
    ]
    assert eng.shapes == [(200, 400), ((24 + 16) * 2, (120 + 16) * 2)]


def test_draft_queue_skips_text_about_to_scroll_out_while_scrolling(qapp):
    """Mô phỏng đọc web 24/12, cuộn liên tục 240 px/s: nháp từ trên xuống thì luồng nháp lo cho
    đoạn sắp trôi khỏi mép trên, đoạn mới vào phải đợi (28 đoạn không kịp có bản dịch nào). Đang
    cuộn thì đoạn ở dải trên cùng nháp sau; trang đứng yên thì lại từ trên xuống."""
    import numpy as np

    from dichtat.core.models import TextBlock

    clock = [100.0]
    scanner, _ = make_scanner(Scene(), MockTranslator(), draft_factory=lambda lang: None)
    scanner._clock = lambda: clock[0]
    scanner.follow_scroll = True
    scanner._frame, scanner._origin = np.zeros((800, 1000), np.uint8), Rect(0, 100, 1000, 800)
    tracker = scanner._tracker
    top = tracker.update(
        [TextBlock((), Rect(20, 110, 700, 50), "Mr. Bennet made no answer to his wife.")]
    ).changed[0]
    mid = tracker.update(
        [
            TextBlock((), Rect(20, 110, 700, 50), "Mr. Bennet made no answer to his wife."),
            TextBlock((), Rect(20, 500, 700, 50), "Do you not want to know who has taken it?"),
        ]
    ).changed[0]
    scanner._saw_scroll(clock[0], -120)  # chữ trôi lên: đang đọc tiếp xuống dưới
    assert [s.region_id for s in scanner.draft_pick().batch] == [mid.region_id]
    clock[0] += 2.0  # trang đứng yên: từ trên xuống như người đọc (hai đoạn ngắn nháp chung)
    both = [top.region_id, mid.region_id]
    assert [s.region_id for s in scanner.draft_pick().batch] == both
    scanner._saw_scroll(clock[0], 120)  # cuộn ngược lên: đoạn ở dải dưới cùng sắp ra
    assert [s.region_id for s in scanner.draft_pick().batch] == both


def test_short_paragraphs_share_one_draft_call(qapp):
    """Dòng gom theo dàn trang thì lời thoại thành nhiều đoạn ngắn riêng. Mô phỏng đọc web 25/12,
    cuộn liên tục: nháp từng đoạn một thì 5 đoạn trôi qua chưa kịp có bản dịch nào. Đoạn ngắn liền
    nhau nháp chung một lượt, tới CHUNK_CHARS ký tự; đoạn dài vẫn nháp riêng từng nhóm câu."""
    from dichtat.core.chunks import CHUNK_CHARS
    from dichtat.core.models import TextBlock, Translation

    scanner, _ = make_scanner(Scene(), MockTranslator(), draft_factory=lambda lang: None)
    scanner.follow_scroll = True
    tracker = scanner._tracker
    a = '"Is he married or single?" asked Mrs. Bennet, who had heard the news from Mrs. Long.'
    b = '"Oh! Single, my dear, to be sure! A single man of large fortune," said Mr. Bennet.'
    c = (
        "What a fine thing for our girls! How can it affect them, she wondered all evening long,"
        " until the candles burned low and the whole house was quiet."
    )
    d = " ".join(["She was a woman of mean understanding, little information, and temper."] * 8)
    assert len(a) + len(b) <= CHUNK_CHARS < len(a) + len(b) + len(c) and len(d) > 450
    blocks = [TextBlock((), Rect(20, 100 + 60 * i, 700, 40), t) for i, t in enumerate((a, b, c, d))]
    ra, rb, rc, rd = sorted(tracker.update(blocks).changed, key=lambda r: r.rect.y)

    job = scanner.draft_pick()
    assert [s.region_id for s in job.batch] == [ra.region_id, rb.region_id]
    drafts = [Translation(s.region_id, s.version, "[nháp] " + s.text) for s in job.batch]
    assert len(scanner.draft_apply(job, drafts, 1.0)) == 2
    job = scanner.draft_pick()
    assert [s.region_id for s in job.batch] == [rc.region_id]  # đoạn sau là đoạn dài: dừng
    scanner.draft_apply(job, [Translation(rc.region_id, rc.version, "[nháp] c")], 1.0)
    job = scanner.draft_pick()
    assert job.part is not None and [s.region_id for s in job.batch] == [rd.region_id]
    assert len(job.batch[0].text) <= CHUNK_CHARS


def test_draft_queue_serves_text_showing_nothing_before_ocr_churn(qapp):
    """Màn hình nhiều chữ (laptop 24/12, 1920x1080 tỉ lệ 100%): vùng chỉ đổi chút ít do OCR đọc
    lệch vẫn đang hiện bản dịch cũ, nên bản nháp lo trước cho đoạn mới lộ ra chưa có gì."""
    from dichtat.core.models import TextBlock, Translation

    scanner, _ = make_scanner(Scene(), MockTranslator(), draft_factory=lambda lang: None)
    scanner.follow_scroll = True
    tracker = scanner._tracker
    top = "Mr. Bennet made no answer to his wife that morning."
    low = "Do you not want to know who has taken it, cried his wife."
    a = tracker.update([TextBlock((), Rect(20, 100, 600, 24), top)]).changed[0]
    tracker.accept(Translation(a.region_id, a.version, "[nháp] cũ"), draft=True)
    for _ in range(2):  # OCR đọc lệch một ký tự, thấy hai lần: đổi version, giữ bản cũ để hiện
        tracker.update([TextBlock((), Rect(20, 100, 600, 24), top.replace("answer", "answcr"))])
    b = tracker.update(
        [
            TextBlock((), Rect(20, 100, 600, 24), top.replace("answer", "answcr")),
            TextBlock((), Rect(20, 300, 600, 24), low),
        ]
    ).changed[0]
    assert tracker.get(a.region_id).stale_text == "[nháp] cũ"
    job = scanner.draft_pick()
    assert [s.region_id for s in job.batch] == [b.region_id]
    scanner.draft_apply(job, [Translation(b.region_id, b.version, "[nháp] mới")], 1.0)
    assert [s.region_id for s in scanner.draft_pick().batch] == [a.region_id]


def test_comic_mode_uses_flat_bubble_fill_instead_of_rebuilt_patch(qapp):
    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30)})
    scanner, _ = make_scanner(scene, MockTranslator())
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"})
        (game,) = scanner.snapshot()
        assert game.bg_patch is not None  # game, trang web: dựng nền từ dải viền như cũ
        scanner._comic_on = True
        scanner._looks.clear()
        (bubble,) = scanner.snapshot()
        from dichtat.render.style import bubble_patch, flat_fill

        frame, origin = scanner.latest_frame()
        local = bubble.rect.offset(-origin.x, -origin.y)
        assert bubble.bg == flat_fill(frame, local, bubble.pad)
        # Chỉ lòng bong bóng tô màu trơn (viền, tranh ở góc khung giữ nguyên).
        expected = bubble_patch(frame, local, bubble.bg, bubble.pad)
        assert bubble.bg_patch is not None and np.array_equal(bubble.bg_patch, expected)
        from dichtat.render.style import bubble_room

        room = bubble_room(frame, local, bubble.bg, bubble.pad)
        assert bubble.text_rect == (None if room is None else room.offset(origin.x, origin.y))
    finally:
        scanner.stop()


def test_controller_subtitle_only_setting_reaches_scanner(qapp):
    """Chỉ dịch phụ đề: cửa sổ trình duyệt (video) quét như game, không theo cuộn; đổi cài đặt lúc
    đang dịch thì chạy lại với cài đặt mới."""
    from dataclasses import replace

    from dichtat.app.snip_app import SnipController
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map  # noqa: PLC0415

    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30)})
    api = FakeApi()
    api.exe_name = lambda hwnd: "msedge.exe"
    db = Database(":memory:")
    settings = Settings(
        translator="mock", window_interval_ms=200, window_min_call_ms=0, subtitle_only=True
    )
    ctrl = SnipController(
        qapp,
        settings,
        FakeGrabber(Rect(0, 0, 800, 600)),
        ocr_factory=lambda lang: SceneOcr(scene) if lang == "en" else StaticOcr(),
        screen_maps=lambda: [screen_map(qapp)],
        save=lambda s: None,
        db_factory=lambda: db,
        window_api=api,
        window_grab_factory=lambda: SceneGrabber(scene),
        window_countdown_ms=50,
    )
    scanner = ctrl.window_scanner
    try:
        assert ctrl.start_window(api.hwnd)
        assert scanner.subtitle_only and not scanner.follow_scroll
        ctrl.apply_settings(replace(ctrl.settings, subtitle_only=False))
        assert not scanner.subtitle_only and scanner.follow_scroll  # trình duyệt: đọc web
        ctrl.apply_settings(replace(ctrl.settings, subtitle_only=True))
        assert scanner.subtitle_only and not scanner.follow_scroll
    finally:
        ctrl.stop()


def test_comic_mode_translates_japanese_sound_effects_by_table(qapp):
    """Đọc truyện tranh tiếng Nhật: "シーン" tra bảng chữ tượng thanh, không gửi model (Gemma 4 E2B
    dịch thành "Cảnh"); lời thoại vẫn gửi model như cũ."""
    scene = Scene()
    scene.set({"シーン…": Rect(20, 60, 120, 30), "おはよう": Rect(20, 200, 200, 30)})
    tr = MockTranslator()
    scanner, _ = make_scanner(scene, tr)
    scanner._comic_on = True
    scanner.start(42, "ja", "mock")
    try:
        assert wait(qapp, lambda: texts(scanner) == {"Im phăng phắc", "[vi] おはよう"})
        sent = {s.text for batch in tr.calls for s in batch}
        assert "おはよう" in sent and "シーン…" not in sent
    finally:
        scanner.stop()


def test_japanese_comic_bubbles_use_the_box_reader_and_fall_back_to_ocr(qapp):
    """Truyện Nhật: bộ đọc cả lời thoại (manga-ocr-charspot) thay OCR thường trong bong bóng; chỉ
    khi đang dò bong bóng; bộ đọc lỗi hay chưa có thì đọc như cũ."""
    from dichtat.core.comic import ComicBox

    class OneBubble:
        def detect(self, image):
            return [ComicBox(Rect(10, 190, 440, 50), 0.9, True)]

    asked: list[str | None] = []

    def provider(lang):
        asked.append(lang)
        return lambda image, rect: ("待って", [OcrLine("待って", rect, 0.9, "ja")])

    scene = Scene()
    scene.set({DIALOG: Rect(20, 200, 420, 30)})
    det = OneBubble()
    scanner, _ = make_scanner(
        scene, MockTranslator(), comic_provider=lambda: det, box_reader_provider=provider
    )
    scanner.start(42, "ja", "mock", follow_scroll=True)
    try:
        assert wait(qapp, lambda: texts(scanner) == {"[vi] 待って"})
        assert asked and set(asked) == {"ja"}
    finally:
        scanner.stop()

    def broken(lang):
        raise RuntimeError("onnxruntime hỏng")

    scanner, _ = make_scanner(
        scene, MockTranslator(), comic_provider=lambda: det, box_reader_provider=broken
    )
    scanner.start(42, "ja", "mock", follow_scroll=True)
    try:
        assert wait(qapp, lambda: texts(scanner) == {f"[vi] {DIALOG}"})
    finally:
        scanner.stop()


class _Asks(MockTranslator):
    """Bộ dịch giả: câu hỏi có đuôi tiếng Việt, câu khác ra nguyên văn."""

    def translate(self, segments, ctx):
        out = super().translate(segments, ctx)
        return {i: "Con ăn chưa?" if "eaten" in t else t for i, t in out.items()}


def test_window_scan_pairs_the_reply_with_the_line_it_replaced():
    from types import SimpleNamespace

    scanner, db = make_scanner([], _Asks())
    service = TranslationService(_Asks(), db)
    shown = []
    scanner._tracker.accept = lambda t: shown.append(t.text) or True
    scanner._is_current = lambda s: True
    ctx = TranslationContext(source_lang="en")
    for version, (text, rect) in enumerate(
        [
            ("Have you eaten?", Rect(400, 800, 600, 40)),
            ("I have.", Rect(400, 800, 90, 40)),
            ("I have.", Rect(400, 100, 90, 40)),  # chỗ khác trên màn hình: không ghép
        ],
        1,
    ):
        seg = Segment(1, version, text) if version < 3 else Segment(2, 1, text)
        region = SimpleNamespace(region_id=seg.region_id, rect=rect)
        scanner._tracker.regions = lambda region=region: [region]
        scanner._tracker.get = lambda _id: None
        scanner._ready_segments = lambda now, s=seg: ([s], {(s.region_id, s.version)}, None)
        scanner.nearby_labels = lambda batch: []
        if version == 3:
            scanner._exchange._said.clear()
            scanner._exchange.note("Have you eaten?", "Con ăn chưa?", Rect(400, 800, 600, 40))
        scanner._translate_step(service, ctx, threading.Event())
    assert shown[0] == "Con ăn chưa?"
    assert shown[1] == "Rồi."
    assert shown[2] != "Rồi."
