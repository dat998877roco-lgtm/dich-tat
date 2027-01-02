"""Nhãn công tắc, vai người nói và câu không dịch được từng khúc ở game Unity khác."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dichtat.app import game_mod
from dichtat.app.mod_games import ModGames
from dichtat.core.models import Translation


def _lost(text):
    return text == "按" or "X1Z" in text


class _Service:
    def translate(self, segs, ctx):
        return [Translation(s.region_id, 1, f"vi:{s.text}") for s in segs if not _lost(s.text)]


@pytest.fixture
def games(monkeypatch: pytest.MonkeyPatch) -> ModGames:
    mod = SimpleNamespace(name="Game", exe="g.exe", lang="zh")
    monkeypatch.setattr(game_mod, "installed_mods", lambda: {"g": mod})
    return ModGames(lambda lang: object(), lambda draft: _Service(), None, lambda exe: None)


@pytest.mark.parametrize(
    ("text", "vi"),
    [
        ("字幕：开", "vi:字幕: Bật"),
        ("长老：快走", "Trưởng lão: vi:快走"),
        ("按<b>E</b>键调查", "vi:按E键调查"),
    ],
)
def test_line(games: ModGames, text: str, vi: str) -> None:
    assert games.translate("g", text) == vi
