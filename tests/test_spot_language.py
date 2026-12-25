"""Để "Tự nhận": nhìn khung hình đoán tiếng, trang sang tiếng khác thì quét lại theo tiếng đó."""

import numpy as np
import pytest

from dichtat.core.spot_language import (
    AUTO,
    LOOK_MAX_S,
    LOOK_MIN_S,
    ScreenLanguage,
    spot_language,
)

HUD = [("HP 1200/1500", 1.0), ("Lv. 25", 0.98), ("SKIP", 1.0), ("AUTO", 1.0)]


@pytest.mark.parametrize(
    "lines, korean, lang",
    [
        (["Start", "Continue", "Settings"], [], "en"),
        (["はじめる", "設定"], [], "ja"),
        (
            ["設定", "装備", "編成"],
            [],
            "ja",
        ),  # không kana: 設 và 装 chỉ tiếng Nhật có cả hai
        (["开始", "设置", "装备"], [], "zh"),
        (["開始", "設置", "裝備"], [], "zh-tw"),
        (["返回", "背包"], [], "zh"),  # viết giống nhau ở cả ba tiếng: coi là giản thể
        ([], ["시작", "설정"], "ko"),
    ],
)
def test_native_script_wins_over_interface_english(lines, korean, lang):
    readings = [*HUD, *((t, 0.99) for t in lines)]
    assert spot_language(readings, [(t, 0.99) for t in korean]) == lang


def test_unsure_readings_do_not_count():
    # Model Hàn đọc chữ Nhật ra hangul bừa với điểm thấp; model Nhật đọc chữ Hàn cũng vậy.
    assert spot_language([("設定", 1.0), ("はじめる", 1.0)], [("성니어정눛", 0.7)]) == "ja"
    assert spot_language([("礼三旦", 0.55)], [("장비", 1.0), ("설정", 1.0)]) == "ko"
    assert spot_language([], []) is None
    assert spot_language([("12:45", 1.0)]) is None


def test_one_foreign_word_on_an_english_page():
    page = [("The word 猫 means cat and it is written with one character", 1.0)]
    assert spot_language(page) == "en"
    assert (
        spot_language([("Read the story of 桃太郎 in this long English article " * 2, 1.0)]) == "en"
    )


FRAME = np.zeros((90, 160, 3), np.uint8)


def _watch(lang, *answers):
    left = list(answers)
    return ScreenLanguage(lambda _frame: left.pop(0), lang), left


def test_first_look_decides_at_once():
    screen, _ = _watch("", None, "ko")
    assert screen.look(FRAME, [], 0.0) is None  # chưa thấy chữ
    assert screen.look(FRAME, [], 0.1) is None  # chưa tới lúc nhìn lại
    assert screen.look(FRAME, [], LOOK_MIN_S) == "ko"
    old, _ = _watch("ja", "en")  # lần trước đọc tiếng Nhật, giờ mở game Anh
    assert old.look(FRAME, ["x"], 0.0) == "en"


def test_change_needs_two_looks_in_a_row():
    screen, left = _watch("ko", "ko", "ja", "ko", "ja", "ja")
    page, t = 0, 0.0
    heard = []
    for _ in range(4):
        page += 1
        t += LOOK_MAX_S
        heard.append(screen.look(FRAME, [f"trang {page} dòng {i}" for i in range(4)], t))
    assert heard == [None] * 4
    texts = [f"trang {page} dòng {i}" for i in range(4)]
    assert screen.look(FRAME, texts, t + 0.1) is None  # còn sớm
    assert screen.look(FRAME, texts, t + LOOK_MIN_S) == "ja" and not left


def test_same_text_is_not_looked_at_again():
    screen, left = _watch("en", "en", "en")
    texts = ["Start", "Continue", "Settings", "Quit"]
    screen.look(FRAME, texts, 0.0)
    noisy = np.full_like(FRAME, 200)  # nền đổi, chữ vẫn vậy
    assert screen.look(noisy, [*texts[:3], "Exit"], 100.0) is None and len(left) == 1
    screen.look(noisy, ["Shop", "Back"], 200.0)
    assert not left


def test_blank_reading_falls_back_to_the_picture():
    """Đọc nhầm tiếng thì có khi không ra chữ nào: hình đổi thì vẫn nhìn lại."""
    screen, left = _watch("en", "en", "ko", "ko")
    screen.look(FRAME, [], 0.0)
    assert screen.look(FRAME, [], 50.0) is None and len(left) == 2
    page = FRAME.copy()
    page[20:40] = 255
    assert screen.look(page, [], 60.0) is None and len(left) == 1
    assert screen.look(page, [], 60.0 + LOOK_MIN_S) == "ko"


# ------------------------------------------------- trong app


def test_controller_reads_again_in_the_new_language(qapp):
    from dichtat.app.settings import Settings
    from dichtat.app.snip_app import SnipController
    from dichtat.storage.db import Database
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map
    from tests.test_voice import wait_for
    from tests.test_window_mode import FakeApi, Scene, SceneGrabber

    screen = screen_map(qapp)
    scene, made, now = Scene(), [], ["ko"]

    def factory(lang):
        made.append(lang)
        return StaticOcr()

    c = SnipController(
        qapp,
        Settings(translator="mock", ocr_lang=AUTO),
        FakeGrabber(screen.physical),
        ocr_factory=factory,
        screen_maps=lambda: [screen],
        save=lambda _s: None,
        db_factory=lambda: Database(":memory:"),
        window_api=FakeApi(),
        window_grab_factory=lambda: SceneGrabber(scene),
        spotter=lambda _frame: now[0],
    )
    try:
        assert c.start_window(42)
        assert wait_for(qapp, lambda: made == ["ko"])
        assert c.window_scanner.ctx.source_lang == "ko"
        now[0] = "ja"  # mở lại sau khi đã sang game Nhật: đoán "ko" trước, thấy sai thì đổi
        c.stop_window()
        assert c.start_window(42)
        assert wait_for(qapp, lambda: made[-1] == "ja" and c.window_scanner.running)
        assert c.window_scanner.ctx.source_lang == "ja"
        assert c.settings.ocr_lang == AUTO  # lựa chọn của người dùng giữ nguyên
        c.set_lang("en")  # đang quét mà chọn tay tiếng khác: có tác dụng ngay
        assert wait_for(qapp, lambda: made[-1] == "en")
    finally:
        c.stop()


def test_single_reading_uses_the_spotted_language(qapp):
    from dichtat.app.ocr_worker import OcrWorker
    from tests.test_snip_app import StaticOcr

    made, done = [], []
    found = ["ja", None]
    worker = OcrWorker(
        lambda lang: made.append(lang) or StaticOcr(), spotter=lambda _image: found.pop(0)
    )
    worker.ocr_done.connect(lambda _id, result: done.append(result.lang))
    worker.recognize(1, np.zeros((40, 80, 4), np.uint8), AUTO)
    worker.recognize(2, np.zeros((40, 80, 4), np.uint8), AUTO)  # không đoán được: tiếng Anh
    assert made == done == ["ja", "en"]


def test_spotter_reads_real_pictures():
    pytest.importorskip("rapidocr")
    pytest.importorskip("onnxruntime")
    from dichtat.engines.ocr.spotter import LanguageSpotter
    from tests.test_rapid_ocr import FONTS, render

    spotter = LanguageSpotter()
    spotter._read_korean = lambda _crops: []  # model Hàn phải tải về: không thử ở đây
    assert spotter(np.full((200, 300, 4), 30, np.uint8)) is None
    for text, lang in (("ゲームを始める", "ja"), ("开始游戏设置", "zh")):
        if lang in FONTS:
            assert spotter(render([text, "Start", "HP 1200"], 28, lang=lang)) == lang
            assert spotter(render(["Start the game", "Settings"], 28, lang=lang)) == "en"
    spotter.close()
