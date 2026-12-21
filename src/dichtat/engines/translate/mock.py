"""Translator giả cho test và chạy pipeline không tốn tiền API."""

from __future__ import annotations

from collections.abc import Sequence

from dichtat.core.models import Segment, TranslationContext


class MockTranslator:
    def __init__(self, prefix: str = "[vi] ", fail_ids: set[int] | None = None) -> None:
        self._prefix = prefix
        self._fail_ids = fail_ids or set()
        self.calls: list[list[Segment]] = []

    @property
    def model_id(self) -> str:
        return "mock"

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        self.calls.append(list(segments))
        out: dict[int, str] = {}
        for seg in segments:
            if seg.region_id in self._fail_ids:
                continue
            text = seg.text
            for src, dst in ctx.glossary.items():
                text = text.replace(src, dst)
            out[seg.region_id] = self._prefix + text
        return out
