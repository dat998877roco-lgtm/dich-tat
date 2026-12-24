"""Hồ sơ theo từng game (PR-01): lưu/đọc, chọn theo file .exe, prompt, giao diện."""

import json
import os

import pytest

from dichtat.context.cache_key import make_cache_key
from dichtat.context.profiles import (
    DEFAULT_GLOSSARY,
    DEFAULT_GLOSSARY_VERSION,
    PROFILE_AUTO,
    PROFILE_NONE,
    GameProfile,
    ProfileStore,
    default_profile,
    normalize_exe,
    resolve_profile,
    safe_file_name,
)
from dichtat.context.prompt import build_system_prompt
from dichtat.core.models import TranslationContext


def wuxia():
    return GameProfile(
        name="Tiên Kiếm",
        exe_names=["pal.exe"],
        content_hint="nhập vai kiếm hiệp",
        address="ta - ngươi, huynh - đệ",
        glossary={"Stamina": "Thể lực"},
        names={"李逍遥": "Lý Tiêu Dao"},
    )


def test_normalize_exe_and_file_name():
    assert normalize_exe(r"C:\Games\Pal.EXE ") == "pal.exe"
    assert normalize_exe("D:/x/GenshinImpact") == "genshinimpact.exe"
    assert normalize_exe("  ") == ""
    assert safe_file_name('Tiên Kiếm: Kỳ "Hiệp"?') == "Tiên Kiếm_ Kỳ _Hiệp__"
    assert safe_file_name("CON") == "_CON"
    assert safe_file_name("...") == "_"


def test_default_profile_keeps_old_cache_keys():
    ctx = default_profile().context("en")
    old = TranslationContext(
        source_lang="en", glossary=DEFAULT_GLOSSARY, glossary_version=DEFAULT_GLOSSARY_VERSION
    )
    assert ctx == old  # bản dịch đã lưu trước khi có hồ sơ vẫn dùng lại được
    assert build_system_prompt(ctx) == build_system_prompt(old)


def test_profile_context_and_prompt():
    p = wuxia()
    ctx = p.context("zh")
    assert ctx.profile_name == "profile:Tiên Kiếm" and ctx.source_lang == "zh"
    assert ctx.glossary == {"Stamina": "Thể lực", "李逍遥": "Lý Tiêu Dao"}
    prompt = build_system_prompt(ctx)
    assert "XƯNG HÔ" in prompt and "ta - ngươi" in prompt
    assert "nhập vai kiếm hiệp" in prompt and "李逍遥 => Lý Tiêu Dao" in prompt
    assert "XƯNG HÔ" not in build_system_prompt(default_profile().context("zh"))
    p.source_lang = "zh-tw"  # hồ sơ ghi ngôn ngữ gốc: thắng ô ngôn ngữ ở cửa sổ chính
    assert p.context("en").source_lang == "zh-tw"


def test_fingerprint_changes_cache_key():
    a = wuxia()
    b = wuxia()
    assert a.fingerprint() == b.fingerprint()
    b.address = "tôi - bạn"
    assert a.fingerprint() != b.fingerprint()
    c = wuxia()
    c.names["Anu"] = "A Nô"
    assert a.fingerprint() != c.fingerprint()
    c2 = wuxia()
    c2.exe_names = ["other.exe"]  # đổi file game không ảnh hưởng bản dịch
    assert a.fingerprint() == c2.fingerprint()

    def key(ctx):
        return make_cache_key(
            "Hello",
            target_lang="vi",
            source_lang=ctx.source_lang,
            profile_name=ctx.profile_name,
            glossary_version=ctx.glossary_version,
            model="m",
        )

    assert key(a.context("en")) != key(b.context("en"))
    assert key(a.context("en")) != key(default_profile().context("en"))


def test_from_json_validation():
    p = GameProfile.from_json(
        {
            "name": "  A  ",
            "exe_names": ["A.EXE", 3, ""],
            "glossary": {"x": "y", "bad": 1, " ": "z"},
            "names": "không phải dict",
            "address": 5,
        }
    )
    assert p.name == "A" and p.exe_names == ["a.exe"]
    assert p.glossary == {"x": "y"} and p.names == {} and p.address == ""
    for bad in ([], {"name": ""}, {"glossary": {}}):
        with pytest.raises(ValueError):
            GameProfile.from_json(bad)
    assert GameProfile.from_json(wuxia().to_json()) == wuxia()


def test_store_roundtrip_and_resolve(tmp_path):
    store = ProfileStore(tmp_path / "profiles")
    assert store.load_all() == []  # chưa có thư mục
    other = GameProfile(name="Genshin", exe_names=["genshinimpact.exe"])
    store.save_all([wuxia(), other])
    files = sorted(f.name for f in (tmp_path / "profiles").iterdir())
    assert files == ["Genshin.json", "Tiên Kiếm.json"]
    loaded = store.load_all()
    assert [p.name for p in loaded] == ["Genshin", "Tiên Kiếm"]
    assert loaded[1] == wuxia()

    assert store.match_exe(r"C:\Games\PAL.exe").name == "Tiên Kiếm"
    assert store.match_exe("notepad.exe") is None
    assert resolve_profile(store, PROFILE_AUTO, "pal.exe").name == "Tiên Kiếm"
    assert resolve_profile(store, PROFILE_AUTO, "").builtin
    assert resolve_profile(store, PROFILE_NONE, "pal.exe").builtin
    assert resolve_profile(store, "genshin", "pal.exe").name == "Genshin"  # chọn tay, hoa/thường
    assert resolve_profile(store, "Đã xoá", "pal.exe").builtin

    with pytest.raises(ValueError):
        store.save_all([wuxia(), wuxia()])


def test_store_skips_broken_files_and_never_deletes_them(tmp_path):
    folder = tmp_path / "p"
    store = ProfileStore(folder)
    store.save_all([wuxia()])
    (folder / "hỏng.json").write_text("{không phải json", encoding="utf-8")
    (folder / "trùng.json").write_text(json.dumps(wuxia().to_json()), encoding="utf-8")
    (folder / "mặc định.json").write_text(json.dumps({"name": "Mặc định"}), encoding="utf-8")
    assert [p.name for p in store.load_all()] == ["Tiên Kiếm"]
    # đổi tên hồ sơ: file cũ bị xoá, file hỏng anh đang sửa tay vẫn còn
    renamed = wuxia()
    renamed.name = "Tiên Kiếm 1"
    store.save_all([renamed], removed=["Tiên Kiếm"])
    names = {f.name for f in folder.iterdir()}
    assert names == {"hỏng.json", "mặc định.json", "trùng.json", "Tiên Kiếm 1.json"}


# ----------------------------------------------------------------- giao diện
pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent  # noqa: E402

from dichtat.app.settings import Settings  # noqa: E402
from dichtat.storage.db import Database  # noqa: E402


@pytest.fixture
def dialogs(qapp):
    made = []
    yield made
    for d in made:
        d.close()
        d.deleteLater()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def make_dialog(dialogs, store, **kw):
    from dichtat.app.profile_dialog import ProfileDialog

    dlg = ProfileDialog(store, **kw)
    dialogs.append(dlg)
    return dlg


def test_dialog_add_edit_save(dialogs, tmp_path):
    store = ProfileStore(tmp_path)
    dlg = make_dialog(dialogs, store, list_windows=lambda: [], current_exe="pal.exe")
    assert dlg.empty.isVisibleTo(dlg) and not dlg.tabs.isVisibleTo(dlg)
    dlg.add_profile(exe="pal.exe")
    assert dlg.exes.text() == "pal.exe"  # game đang chơi được điền sẵn
    dlg.name.setText("Tiên Kiếm")
    dlg.hint.setText("nhập vai kiếm hiệp")
    dlg.address.setCurrentText("ta - ngươi")
    dlg.source.setCurrentIndex(dlg.source.findData("zh"))
    dlg.glossary.add_row("Stamina", "Thể lực", edit=False)
    dlg.glossary.add_row("thiếu", "", edit=False)  # dòng thiếu bản dịch: bỏ qua
    dlg.names.add_row("李逍遥", "Lý Tiêu Dao", edit=False)
    dlg._save()
    assert dlg.saved
    (p,) = store.load_all()
    assert (p.name, p.exe_names, p.address, p.source_lang) == (
        "Tiên Kiếm",
        ["pal.exe"],
        "ta - ngươi",
        "zh",
    )
    assert p.glossary == {"Stamina": "Thể lực"} and p.names == {"李逍遥": "Lý Tiêu Dao"}

    # mở lại: chọn sẵn hồ sơ của game đang chơi, đổi tên, xoá dòng
    dlg2 = make_dialog(dialogs, store, current_exe="PAL.EXE")
    assert dlg2.list.currentRow() == 0 and dlg2.name.text() == "Tiên Kiếm"
    assert dlg2.glossary.table.rowCount() == 1
    dlg2.glossary.table.selectRow(0)
    dlg2.glossary.remove_selected()
    dlg2.name.setText("Tiên Kiếm Kỳ Hiệp")
    dlg2._save()
    (p,) = store.load_all()
    assert p.name == "Tiên Kiếm Kỳ Hiệp" and p.glossary == {}
    assert [f.name for f in tmp_path.iterdir()] == ["Tiên Kiếm Kỳ Hiệp.json"]


def test_dialog_validation_and_cancel(dialogs, tmp_path):
    store = ProfileStore(tmp_path)
    store.save_all([wuxia()])
    dlg = make_dialog(dialogs, store)
    dlg.add_profile()
    assert dlg.name.text() == "Game mới"
    dlg.add_profile()
    assert dlg.name.text() == "Game mới 2"
    dlg.name.setText("tiên kiếm")
    dlg._save()
    assert not dlg.saved and "cùng tên" in dlg.error.text()
    dlg.name.setText("Mặc định")
    dlg._save()
    assert "dành cho hồ sơ có sẵn" in dlg.error.text()
    dlg.name.setText("Khác")
    dlg.exes.setText("Pal.exe")
    dlg._save()
    assert "đã gán cho hồ sơ" in dlg.error.text()
    dlg.name.setText("")
    dlg._save()
    assert "chưa đặt tên" in dlg.error.text()
    dlg.reject()
    assert [p.name for p in store.load_all()] == ["Tiên Kiếm"]  # Huỷ: không ghi gì

    # xoá hồ sơ rồi lưu: file bị xoá
    dlg2 = make_dialog(dialogs, store)
    dlg2.delete_current()
    assert dlg2.list.count() == 0 and dlg2.empty.isVisibleTo(dlg2)
    dlg2._save()
    assert store.load_all() == [] and list(tmp_path.iterdir()) == []


def test_dialog_pick_running_window(dialogs, tmp_path):
    dlg = make_dialog(
        dialogs,
        ProfileStore(tmp_path),
        list_windows=lambda: [("Genshin Impact", "genshinimpact.exe"), ("Pal " * 30, "pal.exe")],
    )
    dlg.add_profile()
    dlg._fill_window_menu()  # bấm nút: menu đọc danh sách ngay, không phải bấm hai lần
    actions = dlg.pick_menu.actions()
    assert len(actions) == 2 and actions[1].text().endswith("...")  # tiêu đề dài được rút gọn
    actions[1].trigger()
    actions[1].trigger()  # chọn lại: không thêm trùng
    actions[0].trigger()
    assert dlg.exes.text() == "pal.exe, genshinimpact.exe"
    empty = make_dialog(dialogs, ProfileStore(tmp_path), list_windows=lambda: [])
    empty.add_profile()
    empty._fill_window_menu()
    (only,) = empty.pick_menu.actions()
    assert not only.isEnabled() and "gõ tên file .exe" in only.text()


def test_dialog_list_follows_name_while_typing(dialogs, tmp_path):
    dlg = make_dialog(dialogs, ProfileStore(tmp_path))
    dlg.add_profile()
    dlg.name.textEdited.emit("Notepad thử")
    assert dlg.list.item(0).text() == "Notepad thử"
    dlg.name.textEdited.emit("  ")
    assert dlg.list.item(0).text() == "(chưa đặt tên)"


class ExeApi:
    """WindowApi giả: cửa sổ 42 là game pal.exe, 7 là app."""

    def __init__(self):
        self.fg = 42

    def foreground_window(self):
        return self.fg

    def is_own(self, hwnd):
        return hwnd == 7

    def exe_name(self, hwnd):
        return {42: "pal.exe", 43: "other.exe"}.get(hwnd, "")


def test_controller_uses_profile_of_game(qapp, tmp_path):
    from dichtat.app.snip_app import SnipController
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map, wait

    store = ProfileStore(tmp_path)
    p = wuxia()
    p.glossary = {"Hello": "Xin chào"}
    store.save_all([p])
    m = screen_map(qapp)
    saved = []
    api = ExeApi()
    c = SnipController(
        qapp,
        Settings(translator="mock", show_result_window=True, auto_translate=False),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=saved.append,
        db_factory=lambda: Database(":memory:"),
        window_api=api,
        profile_store=store,
    )
    try:
        c.select_region()  # bấm phím tắt khi đang ở game: nhớ cửa sổ game
        c.selector.cancel()
        assert c.game_exe() == "pal.exe" and c.current_profile().name == "Tiên Kiếm"
        c._translate("Hello there")
        assert wait(qapp, lambda: c.result.translation.toPlainText() == "[vi] Xin chào there")

        api.fg = 7  # bấm nút trong cửa sổ app: vẫn giữ game cũ
        c.select_region()
        c.selector.cancel()
        assert c.current_profile().name == "Tiên Kiếm"

        c.set_profile(PROFILE_NONE)
        assert saved[-1].profile == PROFILE_NONE and c.current_profile().builtin
        c.set_profile(PROFILE_AUTO)
        assert c.current_profile(43).builtin  # game khác không có hồ sơ

        # dịch cả cửa sổ: luồng dịch nhận ngữ cảnh của hồ sơ, sửa hồ sơ là áp dụng ngay
        c.window_scanner.start = lambda hwnd, lang, tr, ctx=None, **kw: setattr(c, "_started", ctx)
        c._window_on = True
        c.window_scanner.hwnd = 42
        c.profiles_changed()
        assert c._started.profile_name == "profile:Tiên Kiếm"
        assert c._started.address == "ta - ngươi, huynh - đệ"
        assert c._started.content_hint == "nhập vai kiếm hiệp"  # hồ sơ có mô tả: giữ nguyên
        c._window_on = False
    finally:
        c.stop()


@pytest.mark.parametrize(
    ("title", "exe", "hint"),
    [
        ("Genshin Impact", "GenshinImpact.exe", 'nội dung trong cửa sổ "Genshin Impact"'),
        (
            "【Vietsub】Thiên Quan Tứ Phúc tập 3 - YouTube - Google Chrome",
            "chrome.exe",
            'nội dung trong cửa sổ "【Vietsub】Thiên Quan Tứ Phúc tập 3 - YouTube"',
        ),
        ("  Elden\tRing\x00 ", "", 'nội dung trong cửa sổ "Elden Ring"'),
        ("", "PAL4.exe", 'nội dung trong cửa sổ "pal4"'),
        ("", "javaw.exe", ""),  # tên file chung chung: không đoán
        ("12345", "", ""),
        ("A" * 80, "", 'nội dung trong cửa sổ "' + "A" * 59 + '…"'),
    ],
)
def test_hint_from_window(title, exe, hint):
    from dichtat.context.profiles import hint_from_window

    assert hint_from_window(title, exe) == hint


def test_window_title_as_context_when_profile_has_no_hint(qapp, tmp_path):
    from dichtat.app.snip_app import SnipController
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map

    class TitleApi(ExeApi):
        def title(self, hwnd):
            return {42: "Tiên Kiếm Kỳ Hiệp 4", 43: "Hollow Knight"}.get(hwnd, "")

    store = ProfileStore(tmp_path)
    store.save_all([wuxia()])
    m = screen_map(qapp)
    settings = Settings(translator="mock", show_result_window=True, auto_translate=False)
    c = SnipController(
        qapp,
        settings,
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=lambda s: None,
        db_factory=lambda: Database(":memory:"),
        window_api=TitleApi(),
        profile_store=store,
    )
    try:
        assert c.window_context(42, "en").content_hint == "nhập vai kiếm hiệp"  # hồ sơ có mô tả
        ctx = c.window_context(43, "en")  # game không có hồ sơ
        assert ctx.content_hint == 'nội dung trong cửa sổ "Hollow Knight"'
        assert ctx.profile_name == "default"
        assert "Hollow Knight" in build_system_prompt(ctx)
        assert c.window_context(None, "en").content_hint == ""
        settings.hint_from_title = False  # người dùng tắt: không gửi tên cửa sổ
        assert c.window_context(43, "en").content_hint == ""
    finally:
        c.stop()


def test_main_window_profile_box(qapp, tmp_path):
    from dichtat.app.snip_app import MainWindow, SnipController
    from tests.test_snip_app import FakeGrabber, StaticOcr, screen_map

    store = ProfileStore(tmp_path)
    store.save_all([wuxia()])
    m = screen_map(qapp)
    saved = []
    c = SnipController(
        qapp,
        Settings(translator="mock", profile="Đã xoá"),
        FakeGrabber(m.physical),
        ocr_factory=lambda lang: StaticOcr(),
        screen_maps=lambda: [m],
        save=saved.append,
        db_factory=lambda: Database(":memory:"),
        window_api=ExeApi(),
        profile_store=store,
    )
    win = MainWindow(c, [], ["en"], None)
    try:
        box = win.profile_box
        assert [box.itemData(i) for i in range(box.count())] == [
            PROFILE_AUTO,
            PROFILE_NONE,
            "Tiên Kiếm",
        ]
        # hồ sơ đã chọn không còn: quay về tự chọn
        assert box.currentData() == PROFILE_AUTO and c.settings.profile == PROFILE_AUTO
        box.activated.emit(2)
        assert c.settings.profile == "Tiên Kiếm" and saved[-1].profile == "Tiên Kiếm"
    finally:
        win.deleteLater()
        c.stop()
        qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)
