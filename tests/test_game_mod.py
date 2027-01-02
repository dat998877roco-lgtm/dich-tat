"""Cài và gỡ mod Master Duel trên thư mục game giả: không đụng tệp gốc, gỡ sạch, không cài đè."""

from __future__ import annotations

import configparser
import hashlib
import re
import socket
import sys
import time
import zipfile
from pathlib import Path

import pytest

from dichtat.app import game_mod
from dichtat.app.game_mod import ModError, Package


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DICHTAT_HOME", str(tmp_path / "data"))
    return tmp_path / "data"


@pytest.fixture
def game(tmp_path):
    folder = tmp_path / "lib" / "steamapps" / "common" / "Yu-Gi-Oh!  Master Duel"
    (folder / "masterduel_Data").mkdir(parents=True)
    (folder / "GameAssembly.dll").write_bytes(b"game")
    (folder / "masterduel_Data" / "data.bin").write_bytes(b"data")
    return folder


def _zip(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, body in files.items():
            z.writestr(name, body)
    return path


@pytest.fixture
def packages(tmp_path):
    return [
        _zip(
            tmp_path / "a.zip", {"winhttp.dll": "x", "dotnet/a.dll": "x", "BepInEx/core/b.dll": "x"}
        ),
        _zip(tmp_path / "b.zip", {"BepInEx/plugins/XUnity/c.dll": "x"}),
    ]


def _tree(folder):
    return {p.relative_to(folder): p.is_file() and p.read_bytes() for p in folder.rglob("*")}


def test_shipped_packages_are_pinned():
    for pack in (
        *game_mod.PACKAGES,
        *game_mod.MONO_X64,
        *game_mod.MONO_X86,
        game_mod.CARD_LIST,
    ):
        assert re.fullmatch(r"[0-9a-f]{64}", pack.sha256), pack.name
        assert pack.url.startswith("https://")


def test_find_game_in_second_steam_library(tmp_path, game):
    steam = tmp_path / "steam"
    (steam / "steamapps").mkdir(parents=True)
    lib = str(tmp_path / "lib").replace("\\", "\\\\")
    (steam / "steamapps" / "libraryfolders.vdf").write_text(f'"0" {{ "path"  "{lib}" }}')
    assert game_mod.find_game(steam) == game
    assert game_mod.find_game(tmp_path / "khong-co") is None
    assert game_mod.find_game(None) is None


def test_install_then_uninstall_leaves_the_game_as_it_was(game, packages):
    before = _tree(game)
    game_mod.install(game, packages, 17860)
    assert game_mod.is_installed()
    assert (game / "BepInEx/plugins/XUnity/c.dll").is_file()
    ini = configparser.ConfigParser()
    ini.read(game / "BepInEx/config/AutoTranslatorConfig.ini", encoding="utf-8")
    assert ini["Service"]["Endpoint"] == "CustomTranslate"
    assert ini["Custom"]["EnableShortDelay"] == "True"
    assert ini["Behaviour"]["IgnoreWhitespaceInDialogue"] == "False"
    loader = configparser.ConfigParser()
    loader.read(game / "BepInEx/config/BepInEx.cfg", encoding="utf-8")
    assert loader["Logging.Console"]["Enabled"] == "false"
    assert ini["Custom"]["Url"] == "http://127.0.0.1:17860/translate"
    ready = (game / "BepInEx/Translation/vi/Text/dich-tat.txt").read_text("utf-8").splitlines()
    assert "CLOSE=ĐÓNG" in ready and "Close=Đóng" in ready
    with pytest.raises(ModError):
        game_mod.install(game, packages, 17860)
    # game chạy rồi, BepInEx sinh thêm tệp
    (game / "BepInEx" / "interop").mkdir()
    (game / "BepInEx" / "interop" / "gen.dll").write_bytes(b"x")
    game_mod.uninstall()
    assert _tree(game) == before
    assert not game_mod.is_installed()
    with pytest.raises(ModError):
        game_mod.uninstall()


def test_never_writes_over_files_already_there(game, packages):
    (game / "winhttp.dll").write_bytes(b"cua nguoi khac")
    before = _tree(game)
    with pytest.raises(ModError, match="winhttp.dll"):
        game_mod.install(game, packages, 17860)
    assert _tree(game) == before and not game_mod.is_installed()


def test_failed_copy_is_rolled_back(game, packages, monkeypatch):
    before = _tree(game)
    real = zipfile.ZipFile.extractall

    def broken(self, path):
        real(self, path)
        if "b.zip" in str(self.filename):
            raise OSError("disk full")

    monkeypatch.setattr(zipfile.ZipFile, "extractall", broken)
    with pytest.raises(ModError, match="disk full"):
        game_mod.install(game, packages, 17860)
    assert _tree(game) == before and not game_mod.is_installed()


def test_running_game_is_left_alone(game, packages, monkeypatch):
    game_mod.install(game, packages, 17860)
    before = _tree(game)

    def busy(*_args):
        raise ModError("đang mở")

    monkeypatch.setattr(game_mod, "_check_closed", busy)
    with pytest.raises(ModError):
        game_mod.uninstall()
    assert _tree(game) == before and game_mod.is_installed()


@pytest.mark.parametrize("name", ["../x.dll", "BepInEx/../../x.dll", "/x.dll", "C:/x.dll"])
def test_archive_with_odd_paths_is_refused(game, tmp_path, name):
    before = _tree(game)
    with pytest.raises(ModError):
        game_mod.install(game, [_zip(tmp_path / "c.zip", {name: "x"})], 17860)
    assert _tree(game) == before


def test_fetch_checks_the_hash_and_reuses_files(tmp_path):
    body = b"goi mod"
    pack = Package("a.zip", "https://x/a.zip", len(body), hashlib.sha256(body).hexdigest())
    asked = []

    def fetch(content):
        return lambda url, dest: (asked.append(url), dest.write_bytes(content))

    folder = tmp_path / "mods"
    with pytest.raises(ModError, match="mã kiểm"):
        game_mod.fetch_packages(folder, [pack], fetch(b"goi xxx"))
    assert list(folder.iterdir()) == []
    assert game_mod.fetch_packages(folder, [pack], fetch(body)) == [folder / "a.zip"]
    game_mod.fetch_packages(folder, [pack], fetch(body))
    assert len(asked) == 2


def test_tray_asks_first_and_follows_the_result(qapp, game, packages, monkeypatch):
    from dichtat.app.tray import TrayIcon
    from tests.test_settings_dialog import _controller

    monkeypatch.setattr(game_mod, "find_game", lambda _steam: game)
    monkeypatch.setattr(
        game_mod, "fetch_packages", lambda _folder, packs=None: [None] if packs else packages
    )
    c = _controller(qapp, [])
    c.settings.xunity_port = 0
    tray = TrayIcon(c, lambda: None, lambda: None, lambda: None)
    notes = []
    tray.notify = notes.append

    def wait(n):
        end = time.time() + 5
        while len(notes) < n and time.time() < end:
            qapp.processEvents()
            time.sleep(0.01)

    try:
        tray._confirm = lambda text: False
        tray.mod_action.trigger()
        assert not c._mod_busy and not game_mod.is_installed()
        tray._confirm = lambda text: "Tài khoản" in text
        tray.mod_action.trigger()
        wait(1)
        assert "Đã cài" in notes[0] and c.xunity_mode
        assert c._xunity_ctx.glossary["face-up"] == "ngửa" and c._xunity_ctx.source_lang == "en"
        assert "Gỡ" in tray.mod_action.text()
        tray._confirm = lambda text: False
        tray.mod_action.trigger()
        assert not c._mod_busy and game_mod.is_installed()
        tray._confirm = lambda text: "BepInEx" in text
        tray.mod_action.trigger()
        wait(2)
        assert "Đã gỡ" in notes[1] and not c.xunity_mode
        assert "Cài" in tray.mod_action.text() and not (game / "BepInEx").exists()
    finally:
        c.stop()


def test_busy_port_is_reported_after_install(qapp, game, packages):
    from tests.test_settings_dialog import _controller

    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        c = _controller(qapp, [])
        c.settings.xunity_port = taken.getsockname()[1]
        notes = []
        c.mod_changed.connect(lambda _on, note: notes.append(note))
        try:
            game_mod.install(game, packages, c.settings.xunity_port)
            c._on_mod_done("Đã cài mod", "")
            assert "đang bận" in notes[0] and not c.xunity_mode
        finally:
            c.stop()


@pytest.mark.skipif(sys.platform != "win32", reason="hỏi danh sách tiến trình của Windows")
def test_running_process_is_found_by_name():
    from dichtat.platform.win32 import process_running

    assert process_running(Path(sys.executable).name.upper())
    assert not process_running("khong-co-chuong-trinh-nay.exe")


def test_old_install_gets_the_new_font_and_asks_again(game, packages, monkeypatch):
    game_mod.install(game, packages, 17860)
    assert not game_mod.refresh("master-duel")  # mới cài: không có gì để đổi
    config = game / "BepInEx/config/AutoTranslatorConfig.ini"
    config.write_text(
        "[General]\nLanguage=vi\n\n[Behaviour]\nFallbackFontTextMeshPro=Cu\nOverrideFont=\nX=1\n",
        encoding="utf-8-sig",
    )
    seen = game / "BepInEx/Translation/vi/Text/_AutoGeneratedTranslations.txt"
    seen.write_text("Turn 3=Bước sang tuổi 3\n", encoding="utf-8")
    ready = seen.with_name("dich-tat.txt")
    ready.write_text("DECK=BỘ BÀI\n", encoding="utf-8")
    polished = seen.with_name("dich-tat-la-bai.txt")
    story = (
        "Long ago this dragon swore to destroy the whole valley, and nobody came back since then."
    )
    polished.write_text(
        f"{story}\\nA\\=B=Rồng thề hủy cả thung lũng.\\nA\\=B\nDestroy 1 card.=Hủy 1 lá.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(game_mod, "WORDING", 99)

    def busy(*_args):
        raise ModError("đang mở")

    with monkeypatch.context() as m:
        m.setattr(game_mod, "_check_closed", busy)
        assert not game_mod.refresh("master-duel") and seen.is_file()
    assert game_mod.refresh("master-duel")
    assert "DECK=DECK\n" in ready.read_text("utf-8")
    assert polished.read_text("utf-8") == (
        f"{story}\\nA\\=B=Rồng thề phá hủy cả thung lũng.\\nA\\=B\n"
    )
    assert not seen.exists() and seen.with_suffix(".cu").is_file()
    ini = configparser.ConfigParser()
    ini.read(config, encoding="utf-8")
    fonts = {k: ini["Behaviour"][k] for k in game_mod._FONTS}
    assert fonts == game_mod._FONTS and ini["Behaviour"]["X"] == "1"
    assert ini["General"]["Language"] == "vi"
    assert not game_mod.refresh("master-duel")
    game_mod.uninstall()


def test_cards_saved_before_the_rules_check_are_redone(game, packages):
    import json

    game_mod.install(game, packages, 17860)
    record = game_mod._record_file()
    data = json.loads(record.read_text("utf-8"))
    record.write_text(json.dumps(data | {"wording": 7}), "utf-8")
    saved = game / "BepInEx/Translation/vi/Text" / game_mod.POLISHED
    saved.write_text("Draw 1 card.=Rút 1 lá bài.\n", encoding="utf-8")
    assert game_mod.refresh("master-duel")
    assert not saved.exists() and saved.with_suffix(".cu").is_file()
