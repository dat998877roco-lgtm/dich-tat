"""Dịch vụ dịch: ghép bản sửa của người dùng, cache và model dịch.

Thứ tự ưu tiên cho mỗi đoạn:
1. Bản người dùng đã sửa (theo hồ sơ game).
2. Cache dịch.
3. Gọi model, theo lô tối đa `batch_size` đoạn, rồi ghi cache + lịch sử.

Bản dịch thiếu (model bỏ sót id) không ghi cache, để lần quét sau thử lại.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from dichtat.context.cache_key import make_cache_key
from dichtat.context.normalize import clean_display_text, fix_vi_spelling, normalize_text
from dichtat.context.prompt import PROMPT_VERSION
from dichtat.core.models import Segment, Translation, TranslationContext
from dichtat.engines.translate.base import Translator
from dichtat.storage.db import Database

log = logging.getLogger(__name__)


class TranslationService:
    def __init__(
        self,
        translator: Translator,
        db: Database,
        batch_size: int = 20,
        record_history: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size phải >= 1")
        self._translator = translator
        self._db = db
        self._batch_size = batch_size
        self._record_history = record_history
        self.stats = {"corrections": 0, "cache_hits": 0, "model_segments": 0, "missing": 0}

    def _key(self, text: str, ctx: TranslationContext) -> str:
        return make_cache_key(
            text,
            target_lang=ctx.target_lang,
            source_lang=ctx.source_lang,
            profile_name=ctx.profile_name,
            glossary_version=ctx.glossary_version,
            model=f"{self._translator.model_id}|prompt{PROMPT_VERSION}",
        )

    def lookup(
        self, segments: Sequence[Segment], ctx: TranslationContext
    ) -> tuple[list[Translation], list[Segment]]:
        """Chỉ tra bản sửa và cache, không gọi model.

        Trả về (đã có bản dịch, còn phải gọi model). Đoạn rỗng bị bỏ qua.
        Dùng khi cần giãn nhịp gọi model: câu đã dịch rồi vẫn hiện ngay.
        """
        results: list[Translation] = []
        pending: list[Segment] = []
        for seg in segments:
            norm = normalize_text(seg.text)
            if not norm:
                continue
            corrected = self._db.correction_get(ctx.profile_name, norm)
            if corrected is not None:
                self.stats["corrections"] += 1
                results.append(
                    Translation(
                        seg.region_id, seg.version, clean_display_text(corrected), from_cache=True
                    )
                )
                continue
            cached = self._db.cache_get(self._key(seg.text, ctx))
            if cached is not None:
                self.stats["cache_hits"] += 1
                results.append(
                    Translation(
                        seg.region_id,
                        seg.version,
                        fix_vi_spelling(clean_display_text(cached)),
                        from_cache=True,
                    )
                )
                continue
            pending.append(seg)
        return results, pending

    def translate(self, segments: Sequence[Segment], ctx: TranslationContext) -> list[Translation]:
        results, pending = self.lookup(segments, ctx)

        # Cùng một câu xuất hiện nhiều vùng (ví dụ tên vật phẩm lặp lại): chỉ gửi 1 lần.
        unique: dict[str, Segment] = {}
        for seg in pending:
            unique.setdefault(normalize_text(seg.text), seg)
        to_send = list(unique.values())

        translated_by_norm: dict[str, str] = {}
        for start in range(0, len(to_send), self._batch_size):
            batch = to_send[start : start + self._batch_size]
            out = self._translator.translate(batch, ctx)
            self.stats["model_segments"] += len(batch)
            # Bản dịch của bộ dịch dự phòng (chất lượng thấp hơn) không ghi bộ nhớ:
            # lần sau bộ dịch chính dịch lại.
            cacheable = getattr(self._translator, "last_cacheable", True)
            for seg in batch:
                raw = out.get(seg.region_id)
                if raw is None:
                    self.stats["missing"] += 1
                    log.warning("Model bỏ sót đoạn region_id=%s", seg.region_id)
                    continue
                text = fix_vi_spelling(clean_display_text(raw))
                translated_by_norm[normalize_text(seg.text)] = text
                if not cacheable:
                    continue
                key = self._key(seg.text, ctx)
                self._db.cache_put(key, seg.text, text, self._translator.model_id)
                if self._record_history:
                    self._db.history_add(ctx.profile_name, seg.text, text)

        for seg in pending:
            text = translated_by_norm.get(normalize_text(seg.text))
            if text is not None:
                results.append(Translation(seg.region_id, seg.version, text))
        return results

    def save_correction(self, source_text: str, corrected: str, ctx: TranslationContext) -> None:
        """Người dùng sửa bản dịch: lần sau luôn dùng bản này (TR-04)."""
        self._db.correction_put(ctx.profile_name, normalize_text(source_text), corrected)
