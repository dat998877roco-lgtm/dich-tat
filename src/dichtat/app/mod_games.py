"""Dịch chữ mod gửi từ các game Unity khác Master Duel: không luật bài, mỗi game một ngôn ngữ."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import replace

from dichtat.app import game_mod
from dichtat.app.game_lines import system_line
from dichtat.app.mod_text import translate_pieces
from dichtat.context.profiles import GameProfile
from dichtat.core.models import ContentKind, Segment, Translation
from dichtat.core.service import TranslationService
from dichtat.engines.translate.base import Translator

log = logging.getLogger("dichtat.xunity")

# Tên vật phẩm còn chữ Nhật, Hàn, Trung: phông đang dùng không có các chữ này, sẽ thành ô vuông.
_CJK = re.compile(
    r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af][\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af ]*"
)


class ModGames:
    """Chạy trong luồng của cổng dịch, từng câu một. `main` None: không có bộ dịch nào ngoài model
    nhanh (Ollama và game không được cùng dùng card đồ hoạ)."""

    def __init__(
        self,
        load_draft: Callable[[str], Translator | None],
        make_service: Callable[[Translator], TranslationService],
        make_main: Callable[[], TranslationService] | None,
        find_profile: Callable[[str], GameProfile | None],
    ) -> None:
        self._load_draft = load_draft
        self._make_service = make_service
        self._make_main = make_main
        self._find_profile = find_profile
        self._fast: dict[str, TranslationService | None] = {}
        self._main: TranslationService | None = None

    def translate(self, key: str, text: str) -> str | None:
        """None: không có game này. Rỗng: không dịch được."""
        game = game_mod.installed_mods().get(key)
        if game is None or key == game_mod.MASTER_DUEL:
            return None
        profile = self._find_profile(game.exe) or GameProfile(name=game.name)
        ctx = replace(profile.context(game.lang), source_lang=game.lang)

        def by(service: TranslationService) -> str:
            def pieces(segs: list[Segment]) -> dict[int, str]:
                found: list[Translation] = service.translate(segs, ctx)
                return {t.region_id: t.text for t in found}

            def name(m: re.Match[str]) -> str:
                seg = Segment(0, 1, m[0].strip(), ContentKind.DIALOGUE)
                return pieces([seg]).get(0) or m[0]

            def ready(line: str) -> str | None:
                vi = system_line(line, game.lang)
                return None if vi is None else _CJK.sub(name, vi)

            return translate_pieces(text, pieces, ready=ready)

        try:
            if game.lang not in self._fast:
                draft = self._load_draft(game.lang)
                self._fast[game.lang] = None if draft is None else self._make_service(draft)
            fast = self._fast[game.lang]
            if fast is not None and (vi := by(fast)):
                return vi
        except Exception as e:  # noqa: BLE001 - model nhanh hỏng: còn bộ dịch chính
            log.warning("Model nhanh không dịch được cho %s: %s", game.name, e)
        if self._make_main is None:
            return ""
        if self._main is None:
            self._main = self._make_main()
        return by(self._main)


def prepare(draft: Translator | None, lang: str) -> None:
    """Tải sẵn model nhanh trước khi cài: XUnity ngừng dịch sau năm câu lỗi liền nhau."""
    if draft is None:
        raise game_mod.ModError("Tiếng này chưa có model dịch nhanh")
    sample = {"en": "Start", "ja": "開始", "ko": "시작"}.get(lang, "开始")
    ctx = GameProfile(name="mod").context(lang)
    try:
        draft.translate([Segment(0, 1, sample, ContentKind.DIALOGUE)], ctx)
    except Exception as e:  # noqa: BLE001 - lỗi mạng hay tệp hỏng đều chỉ cần báo ra
        raise game_mod.ModError(f"Chưa tải được model dịch: {e}") from e
