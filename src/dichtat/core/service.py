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
from dichtat.context.normalize import (
    clean_display_text,
    fix_sentence_case,
    fix_vi_spelling,
    loose_key,
    normalize_text,
)
from dichtat.context.numbers import fill_template, make_template, template_key
from dichtat.context.prompt import PROMPT_VERSION
from dichtat.context.repetition import trim_repetition
from dichtat.core.models import Segment, Translation, TranslationContext
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.storage.db import Database

log = logging.getLogger(__name__)


def _display(source: str, raw: str) -> str | None:
    """Bản dịch như sẽ hiện: làm sạch, sửa chính tả chắc chắn sai, viết hoa đầu câu.

    None khi bản dịch rỗng mà chữ gốc có chữ cái (model làm rơi dòng, hoặc bộ nhớ dịch cũ còn
    lưu bản rỗng): coi như chưa dịch. Chữ gốc chỉ có ký hiệu/số thì bản rỗng vẫn hợp lệ.
    """
    text = trim_repetition(source, clean_display_text(raw))
    text = fix_sentence_case(source, fix_vi_spelling(text))
    if not text and sum(ch.isalpha() for ch in source) >= 2:
        return None
    return text


class TranslationService:
    # Dịch lại riêng tối đa chừng này dòng bị bỏ sót mỗi lô (giữ lượt gọi miễn phí của Gemini).
    MAX_SINGLE_RETRIES = 3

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
        self.stats = {
            "corrections": 0,
            "cache_hits": 0,
            "model_segments": 0,
            "missing": 0,
            "retried": 0,
            "template_hits": 0,
        }

    def _key(self, text: str, ctx: TranslationContext) -> str:
        return make_cache_key(
            text,
            target_lang=ctx.target_lang,
            source_lang=ctx.source_lang,
            profile_name=ctx.profile_name,
            glossary_version=ctx.glossary_version,
            model=f"{self._translator.model_id}|prompt{PROMPT_VERSION}",
        )

    def _loose_key(self, text: str, ctx: TranslationContext) -> str | None:
        """Khóa bộ nhớ dịch phụ theo chữ đã bỏ dấu câu, khoảng trắng, dấu lạ: cùng một dòng chữ
        game mà OCR đọc lệch chút ít ("Duel Pass." / "Duel Pass" / "Duel Pas s") dùng lại bản dịch
        đã có, không tốn thêm lượt gọi model. Chữ quá ngắn thì không dùng (dễ trùng nhầm)."""
        key = loose_key(text, fold_case=False)
        if len(key) < 4:
            return None
        return self._key("\u241f" + key, ctx)

    def _template_key(self, text: str, ctx: TranslationContext) -> str | None:
        """Khóa mẫu theo con số: "Gold 3,450" và "Gold 12,800" cùng khóa."""
        key = template_key(text)
        return None if key is None else self._key("\u2400" + key, ctx)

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
            if cached is None and (lk := self._loose_key(seg.text, ctx)) is not None:
                cached = self._db.cache_get(lk)
            text = None if cached is None else _display(seg.text, cached)
            if text is not None:
                self.stats["cache_hits"] += 1
                results.append(Translation(seg.region_id, seg.version, text, from_cache=True))
                continue
            # Câu chỉ khác con số với câu đã dịch: điền số mới vào bản dịch cũ.
            tk = self._template_key(seg.text, ctx)
            stored = None if tk is None else self._db.cache_get(tk)
            filled = None if stored is None else fill_template(stored, seg.text)
            text = None if filled is None else _display(seg.text, filled)
            if text is not None:
                self.stats["template_hits"] += 1
                results.append(Translation(seg.region_id, seg.version, text, from_cache=True))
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
            done = self._accept(batch, out, cacheable, ctx, translated_by_norm)
            dropped = [s for s in batch if s.region_id not in done]
            if dropped and len(batch) > 1:
                # Model (nhất là model nhỏ trên máy) đôi khi bỏ sót một dòng trong lô: dịch lại
                # riêng từng dòng đó một lần, thay vì để khung trống.
                for seg in dropped[: self.MAX_SINGLE_RETRIES]:
                    try:
                        again = self._translator.translate([seg], ctx)
                    except TranslationError as e:
                        log.warning("Dịch lại đoạn bị bỏ sót lỗi: %s", e)
                        break
                    self.stats["model_segments"] += 1
                    cacheable = getattr(self._translator, "last_cacheable", True)
                    if self._accept([seg], again, cacheable, ctx, translated_by_norm):
                        self.stats["retried"] += 1
                        dropped = [s for s in dropped if s is not seg]
            for seg in dropped:
                self.stats["missing"] += 1
                log.warning("Model bỏ sót đoạn region_id=%s", seg.region_id)

        for seg in pending:
            text = translated_by_norm.get(normalize_text(seg.text))
            if text is not None:
                results.append(Translation(seg.region_id, seg.version, text))
        return results

    def _accept(
        self,
        batch: Sequence[Segment],
        out: dict[int, str],
        cacheable: bool,
        ctx: TranslationContext,
        translated_by_norm: dict[str, str],
    ) -> set[int]:
        """Nhận bản dịch của một lô: làm sạch, ghi bộ nhớ. Trả về region_id đã có bản dịch.

        Bản dịch rỗng cho chữ gốc có chữ cái (model làm rơi dòng) không được nhận, không ghi
        bộ nhớ; chữ gốc không có chữ (ký hiệu, số) thì bản dịch rỗng là hợp lệ.
        """
        done: set[int] = set()
        for seg in batch:
            raw = out.get(seg.region_id)
            text = None if raw is None else _display(seg.text, raw)
            if text is None:
                continue
            done.add(seg.region_id)
            translated_by_norm[normalize_text(seg.text)] = text
            if not cacheable:
                continue
            key = self._key(seg.text, ctx)
            self._db.cache_put(key, seg.text, text, self._translator.model_id)
            loose = self._loose_key(seg.text, ctx)
            if loose is not None:
                self._db.cache_put(loose, seg.text, text, self._translator.model_id)
            tk = self._template_key(seg.text, ctx)
            template = None if tk is None else make_template(seg.text, text)
            if tk is not None and template is not None:
                self._db.cache_put(tk, seg.text, template, self._translator.model_id)
            if self._record_history:
                self._db.history_add(ctx.profile_name, seg.text, text)
        return done

    def save_correction(self, source_text: str, corrected: str, ctx: TranslationContext) -> None:
        """Người dùng sửa bản dịch: lần sau luôn dùng bản này (TR-04)."""
        self._db.correction_put(ctx.profile_name, normalize_text(source_text), corrected)
