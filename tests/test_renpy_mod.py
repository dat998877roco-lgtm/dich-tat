"""Mod cho game Ren'Py: nhận ra game, cài một tệp, gỡ đúng tệp đó."""

from __future__ import annotations

from pathlib import Path

import pytest

from dichtat.app import game_mod, renpy_mod


@pytest.fixture
def game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(game_mod, "data_dir", lambda: tmp_path / "data")
    folder = tmp_path / "Truyen Tinh"
    (folder / "renpy").mkdir(parents=True)
    (folder / "game").mkdir()
    (folder / "game" / "script.rpy").write_text("label start:\n", "utf-8")
    (folder / "TruyenTinh-32.exe").write_bytes(b"MZ")
    (folder / "TruyenTinh.exe").write_bytes(b"MZ")
    return folder


def test_inspect(game: Path, tmp_path: Path) -> None:
    found = renpy_mod.inspect(game)
    assert found is not None
    assert (found.exe, found.name, found.blocked) == ("TruyenTinh.exe", "TruyenTinh", "")
    assert found.key.startswith("renpy-")
    assert renpy_mod.inspect(tmp_path) is None


def test_someone_elses_file_is_left_alone(game: Path) -> None:
    (game / "game" / renpy_mod.SCRIPT).write_text("# cua nguoi khac\n", "utf-8")
    found = renpy_mod.inspect(game)
    assert found is not None and found.blocked
    with pytest.raises(game_mod.ModError):
        renpy_mod.install(found, 17860, "ja")
    assert (game / "game" / renpy_mod.SCRIPT).read_text("utf-8") == "# cua nguoi khac\n"


def test_install_then_uninstall_leaves_the_game_as_it_was(game: Path) -> None:
    before = sorted(p.relative_to(game) for p in game.rglob("*"))
    found = renpy_mod.inspect(game)
    assert found is not None
    renpy_mod.install(found, 12345, "ja")
    script = (game / "game" / renpy_mod.SCRIPT).read_text("utf-8")
    assert f"http://127.0.0.1:12345/translate/{found.key}?text=" in script
    assert "@" not in script.split("\n", 1)[0]
    mod = game_mod.installed_mods()[found.key]
    assert (mod.folder, mod.lang, mod.name) == (game / "game", "ja", "TruyenTinh")
    with pytest.raises(game_mod.ModError):
        renpy_mod.install(found, 12345, "ja")

    (game / "game" / (renpy_mod.SCRIPT + "c")).write_bytes(b"x")  # Ren'Py tự biên dịch
    renpy_mod.uninstall(found.key)
    assert sorted(p.relative_to(game) for p in game.rglob("*")) == before
    assert found.key not in game_mod.installed_mods()


def test_hook_runs_on_renpy_7_text_without_tokenized() -> None:
    script = renpy_mod.script_text(1, "renpy-x")
    assert "self.tokenized" not in script
