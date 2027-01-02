"""Mod cho game Unity bất kỳ: nhận loại game, từ chối chống gian lận, cài, dịch theo từng game."""

from __future__ import annotations

import configparser
import struct
import threading
import zipfile
from urllib.parse import quote

import pytest

from dichtat.app import game_mod, mod_games, unity_games
from dichtat.app.game_mod import ModError
from dichtat.app.mod_dialog import find_games
from dichtat.app.mod_games import ModGames
from dichtat.app.xunity_server import XUnityServer
from dichtat.core.models import Translation, TranslationContext
from tests.test_xunity_server import _get


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("DICHTAT_HOME", str(tmp_path / "data"))


def _exe(machine):
    return b"MZ" + bytes(58) + struct.pack("<I", 64) + b"PE\0\0" + struct.pack("<H", machine)


def _game(root, name="Hollow Tale", il2cpp=False, machine=0x8664):
    folder = root / name
    (folder / "Tale_Data" / "Managed").mkdir(parents=True)
    (folder / "Tale.exe").write_bytes(_exe(machine))
    (folder / "UnityCrashHandler64.exe").write_bytes(_exe(machine))
    if il2cpp:
        (folder / "GameAssembly.dll").write_bytes(b"x")
    return folder


@pytest.fixture
def packages(tmp_path):
    path = tmp_path / "a.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("winhttp.dll", "x")
        z.writestr("BepInEx/core/b.dll", "x")
    return [path]


@pytest.mark.parametrize(
    ("il2cpp", "machine", "packs"),
    [
        (True, 0x8664, game_mod.PACKAGES),
        (False, 0x8664, game_mod.MONO_X64),
        (False, 0x14C, game_mod.MONO_X86),
    ],
)
def test_each_kind_of_unity_game_gets_its_packages(tmp_path, il2cpp, machine, packs):
    game = unity_games.inspect(_game(tmp_path, il2cpp=il2cpp, machine=machine))
    assert (game.exe, game.blocked) == ("Tale.exe", "")
    assert game_mod.packages_for(game) == packs


def test_games_that_cannot_take_the_mod(tmp_path):
    assert unity_games.inspect(tmp_path) is None
    assert unity_games.inspect(tmp_path / "khong-co") is None
    old = unity_games.inspect(_game(tmp_path, "Old", il2cpp=True, machine=0x14C))
    assert "32-bit" in old.blocked
    broken = _game(tmp_path, "Broken")
    (broken / "Tale.exe").write_bytes(b"MZ")
    assert unity_games.inspect(broken).blocked


@pytest.mark.parametrize(
    "file",
    ["EasyAntiCheat/a.txt", "x/y/NeacSafe64.sys", "BattlEye/BEService.exe", "AntiCheatExpert/a"],
)
def test_anti_cheat_is_refused(tmp_path, packages, file):
    folder = _game(tmp_path)
    (folder / file).parent.mkdir(parents=True, exist_ok=True)
    (folder / file).write_bytes(b"")
    game = unity_games.inspect(folder)
    assert game.blocked
    with pytest.raises(ModError):
        game_mod.install_unity(game, packages, 17860, "en")
    assert not (folder / "BepInEx").exists()


def test_steam_search_and_stable_keys(tmp_path):
    common = tmp_path / "steamapps" / "common"
    _game(common, "B Game")
    _game(common, "A Game")
    (common / "Not Unity").mkdir()
    vn = common / "My Novel"
    (vn / "renpy").mkdir(parents=True)
    (vn / "game").mkdir()
    (vn / "novel.exe").write_bytes(b"x")
    games = sorted(find_games(tmp_path), key=lambda g: g.name)
    assert [g.name for g in games] == ["A Game", "B Game", "novel"]
    assert find_games(None) == []
    assert games[0].key != games[1].key
    assert games[0].key == unity_games.inspect(common / "A Game").key


def test_two_games_are_installed_and_removed_apart(tmp_path, packages):
    a = unity_games.inspect(_game(tmp_path, "勇者の冒険"))
    b = unity_games.inspect(_game(tmp_path, "B"))
    game_mod.install_unity(a, packages, 17860, "ja")
    game_mod.install_unity(b, packages, 17860, "ko")
    ini = configparser.ConfigParser()
    ini.read(a.folder / "BepInEx/config/AutoTranslatorConfig.ini", encoding="utf-8")
    assert ini["General"]["FromLanguage"] == "ja"
    assert ini["Custom"]["Url"] == f"http://127.0.0.1:17860/translate/{a.key}"
    assert not game_mod.is_installed()  # Master Duel không liên quan
    game_mod.uninstall(a.key)
    assert list(game_mod.installed_mods()) == [b.key]
    assert not (a.folder / "BepInEx").exists() and (a.folder / "Tale.exe").is_file()
    assert (b.folder / "BepInEx").is_dir()


class _Service:
    def __init__(self, name, fail=False):
        self.name, self.fail, self.langs = name, fail, []

    def translate(self, segs, ctx):
        self.langs.append(ctx.source_lang)
        if self.fail:
            raise RuntimeError("chưa có model")
        return [Translation(s.region_id, 1, f"{self.name}:{s.text}") for s in segs]


@pytest.mark.parametrize(
    ("fail", "has_main", "answer"),
    [
        (False, False, (200, "<b>nhanh:開始</b>")),
        (True, True, (200, "<b>chính:開始</b>")),
        (True, False, (500, "")),
    ],
)
def test_port_translates_each_game_in_its_language(tmp_path, packages, fail, has_main, answer):
    game = unity_games.inspect(_game(tmp_path))
    game_mod.install_unity(game, packages, 17860, "ja")
    fast, main, asked = _Service("nhanh", fail), _Service("chính"), []
    others = ModGames(
        lambda lang: asked.append(lang) or object(),
        lambda draft: fast,
        (lambda: main) if has_main else None,
        lambda exe: None,
    )
    s = XUnityServer(
        lambda: main, lambda: TranslationContext(), port=0, other_game=others.translate
    )
    s.start()
    try:
        text = "%3Cb%3E%E9%96%8B%E5%A7%8B%3C/b%3E"
        assert _get(s, f"/translate/{game.key}?text={text}") == answer
        item = quote("龍の剣を手に入れた！")
        if not fail:
            assert _get(s, f"/translate/{game.key}?text={item}")[1] == "Nhận được nhanh:龍の剣!"
            assert fast.langs.pop() == "ja"
        assert asked == ["ja"] and fast.langs == ["ja"]
        assert _get(s, f"/translate/la?text={text}") == (404, "")
        assert _get(s, f"/translate/?text={text}") == (404, "")
        assert _get(s, f"/translate/master-duel?text={text}") == (404, "")
    finally:
        s.stop()


def test_model_is_fetched_before_the_game_is_touched():
    class Broken:
        def translate(self, segs, ctx):
            raise OSError("mất mạng")

    with pytest.raises(ModError, match="mất mạng"):
        mod_games.prepare(Broken(), "ja")
    with pytest.raises(ModError):
        mod_games.prepare(None, "fr")


def _wait(qapp, done, seconds=5.0):
    import time

    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.01)
    assert done()


def test_dialog_installs_then_removes(qapp, tmp_path, packages, monkeypatch):
    from dichtat.app import mod_dialog, snip_app
    from dichtat.app.mod_dialog import ModDialog
    from tests.test_settings_dialog import _controller

    lib = tmp_path / "lib"
    folder = _game(lib / "steamapps" / "common", "Tale")
    blocked = _game(lib / "steamapps" / "common", "Online")
    (blocked / "EasyAntiCheat").mkdir()
    _game(lib / "steamapps" / "common", "Yu-Gi-Oh!  Master Duel")
    monkeypatch.setattr(game_mod, "steam_dir", lambda: lib)
    monkeypatch.setattr(game_mod, "fetch_packages", lambda *a, **k: packages)
    monkeypatch.setattr(mod_games, "prepare", lambda draft, lang: None)
    monkeypatch.setattr(ModDialog, "_confirm", lambda self, text: True)
    monkeypatch.setattr(mod_dialog, "threading", threading)
    monkeypatch.setattr(snip_app, "data_dir", lambda: tmp_path / "data")
    c = _controller(qapp, [])
    c.settings.xunity_port = 0
    d = ModDialog(c)
    try:
        _wait(qapp, lambda: d.list.count() == 2)
        d.list.setCurrentRow(0)
        assert "Easy Anti-Cheat" in d.list.currentItem().text()
        assert not d.action_button.isEnabled()
        d.list.setCurrentRow(1)
        d.lang.setCurrentIndex(d.lang.findData("ko"))
        d.action_button.click()
        _wait(qapp, game_mod.installed_mods)
        _wait(qapp, lambda: d.action_button.text() == "Gỡ mod" and d.action_button.isEnabled())
        assert [m.lang for m in game_mod.installed_mods().values()] == ["ko"]
        assert c.xunity_mode and not d.lang.isEnabled()
        d.action_button.click()
        _wait(qapp, lambda: d.action_button.text() == "Cài mod" and d.action_button.isEnabled())
        assert not c.xunity_mode and not (folder / "BepInEx").exists()
        vn = tmp_path / "Novel"
        (vn / "renpy").mkdir(parents=True)
        (vn / "game").mkdir()
        (vn / "novel.exe").write_bytes(b"x")
        d.add_folder(vn)
        d.action_button.click()
        _wait(qapp, lambda: d.action_button.text() == "Gỡ mod" and d.action_button.isEnabled())
        assert (vn / "game" / "zz_dichtat.rpy").is_file()
        d.action_button.click()
        _wait(qapp, lambda: d.action_button.text() == "Cài mod" and d.action_button.isEnabled())
        assert list((vn / "game").iterdir()) == []
        d.add_folder(tmp_path)
        assert "không phải" in d.note.text()
    finally:
        d.close()
        c.stop()
