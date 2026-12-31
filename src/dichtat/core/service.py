"""Dịch vụ dịch: ghép bản sửa của người dùng, cache và model dịch.

Thứ tự ưu tiên cho mỗi đoạn:
1. Bản người dùng đã sửa (theo hồ sơ game).
2. Cache dịch.
3. Gọi model, theo lô tối đa `batch_size` đoạn, rồi ghi cache + lịch sử.

Bản dịch thiếu (model bỏ sót id) không ghi cache, để lần quét sau thử lại.
"""

from __future__ import annotations

import logging
import re
import threading
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import replace

from dichtat.context.address import enforce
from dichtat.context.cache_key import make_cache_key
from dichtat.context.calling import fix_called
from dichtat.context.chat_slang import slang_translation
from dichtat.context.headings import heading_translation
from dichtat.context.names_ja import find_ja_names
from dichtat.context.names_ko import find_ko_names
from dichtat.context.normalize import (
    clean_display_text,
    fix_sentence_case,
    fix_vi_spelling,
    meaning_key,
    normalize_text,
)
from dichtat.context.numbers import fill_template, make_template, template_key
from dichtat.context.pairs import fix_pairs
from dichtat.context.prompt import PROMPT_VERSION
from dichtat.context.repetition import trim_repetition
from dichtat.context.short_answer import is_short_reply, short_answer
from dichtat.context.sound_effects import translate_sfx
from dichtat.context.stutter import stutter_in_vietnamese, without_stutter
from dichtat.context.ui_words import ui_word_translation
from dichtat.core.bullets import keep_mark
from dichtat.core.models import Address, Segment, Translation, TranslationContext
from dichtat.engines.translate.base import TranslationError, Translator
from dichtat.storage.db import Database

log = logging.getLogger(__name__)

_KANA = re.compile("[\u3041-\u30fa]")
_HANGUL = re.compile("[\uac00-\ud7a3]")
_VIETNAMESE = re.compile("[ăâđêôơư\u1ea1-\u1ef9]")


def _display(source: str, raw: str) -> str | None:
    """Bản dịch như sẽ hiện: làm sạch, sửa chính tả chắc chắn sai, viết hoa đầu câu.

    None khi bản dịch rỗng mà chữ gốc có chữ cái (model làm rơi dòng, hoặc bộ nhớ dịch cũ còn
    lưu bản rỗng): coi như chưa dịch. Chữ gốc chỉ có ký hiệu/số thì bản rỗng vẫn hợp lệ.
    """
    text = trim_repetition(source, clean_display_text(raw))
    text = fix_sentence_case(source, fix_vi_spelling(text))
    if not text and sum(ch.isalpha() for ch in source) >= 2:
        return None
    return keep_mark(source, text)


def _same(seg: Segment) -> str:
    """Hai đoạn cùng khóa này thì dùng chung một bản dịch. Cùng chữ mà hai người nói khác nhau thì
    xưng hô khác nhau ("I know." của bố và của con)."""
    norm = normalize_text(seg.text)
    return f"{norm}\u241e{seg.speaker.note()}" if seg.speaker else norm


def _sfx_lang(ctx: TranslationContext) -> bool:
    """Bảng chữ tượng thanh chỉ có tiếng Nhật sang tiếng Việt (nguồn tự nhận cũng dùng: bảng chỉ
    nhận chữ kana)."""
    return ctx.target_lang == "vi" and ctx.source_lang in (None, "", "ja")


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold()


_CJK_RUN = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7a3]+")


def leftover_cjk(text: str) -> list[str]:
    """Các cụm chữ Hán, Kana, Hangul còn trong một bản dịch tiếng Việt."""
    return _CJK_RUN.findall(text)


def _same_text(source: str, translated: str | None) -> bool:
    """Bản dịch chỉ chép lại chữ gốc (có chữ cái, và chưa phải tiếng Việt)."""
    a = " ".join(source.split()).casefold()
    if _VIETNAMESE.search(a) or not any(c.isalpha() for c in a):
        return False
    return a == " ".join((translated or "").split()).casefold()


class TranslationService:
    # Dịch lại riêng tối đa chừng này dòng bị bỏ sót mỗi lô (giữ lượt gọi miễn phí của Gemini).
    MAX_SINGLE_RETRIES = 3
    COPIED_MIN = 3  # model chép nguyên từ chừng này đoạn, và chừng này phần của lô, thì dịch lại
    COPIED_SHARE = 0.7
    MAX_NAME_SRC = 40  # tên gốc dài hơn thì không nhớ (dễ là cả câu)
    MAX_NAME_VI = 60
    MAX_KNOWN_NAMES = 30  # gửi kèm tối đa chừng này tên đã nhớ mỗi lô
    NAMES_RELOAD_S = 30.0  # đọc lại tên từ DB sau chừng này giây (chế độ khác có thể vừa nhớ thêm)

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
            "names_learned": 0,
            "rules": 0,
            "leftover_fixed": 0,
            "copied_fixed": 0,
        }
        # Tên riêng đã nhớ theo hồ sơ: (lúc nạp từ DB, tên gốc -> tên đã dịch).
        self._names: dict[str, tuple[float, dict[str, str]]] = {}
        self._names_lock = threading.Lock()
        # Tên người Nhật, Hàn đã gặp cùng họ hay kính ngữ, theo hồ sơ và tiếng nguồn
        # (context/names_ja.py, names_ko.py).
        self._read_seen: dict[tuple[str, str], dict[str, str]] = {}

    def _key(self, text: str, ctx: TranslationContext, speaker: Address | None = None) -> str:
        return make_cache_key(
            text,
            target_lang=ctx.target_lang,
            source_lang=ctx.source_lang,
            profile_name=ctx.profile_name,
            glossary_version=ctx.glossary_version,
            model=f"{self._translator.model_id}|prompt{PROMPT_VERSION}"
            + (f"|{speaker.note()}" if speaker else ""),
        )

    def _loose_key(
        self, text: str, ctx: TranslationContext, speaker: Address | None = None
    ) -> str | None:
        """Khóa bộ nhớ dịch phụ theo chữ đã bỏ dấu câu, khoảng trắng, dấu lạ: cùng một dòng chữ
        game mà OCR đọc lệch chút ít ("Duel Pass." / "Duel Pass" / "Duel Pas s") dùng lại bản dịch
        đã có, không tốn thêm lượt gọi model. Dấu làm đổi nghĩa thì giữ (meaning_key).
        Chữ quá ngắn thì không dùng (dễ trùng nhầm)."""
        key = meaning_key(text)
        if len(key) < 4:
            return None
        # "2": khóa trước vòng 49 bỏ cả dấu hỏi, dấu trừ, dấu kana nên có thể đang giữ bản dịch sai.
        return self._key("\u241f2" + key, ctx, speaker)

    def _template_key(
        self, text: str, ctx: TranslationContext, speaker: Address | None = None
    ) -> str | None:
        """Khóa mẫu theo con số: "Gold 3,450" và "Gold 12,800" cùng khóa."""
        key = template_key(text)
        return None if key is None else self._key("\u24002" + key, ctx, speaker)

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
            # Tiêu đề "CHAPTER LIII." dịch bằng luật, trước cả bộ nhớ dịch: bản model đã lưu
            # có thể đọc sai số La Mã ("CHƯƠNG XIII.").
            rule = heading_translation(norm, ctx.target_lang)
            if rule is None and ctx.comic and _sfx_lang(ctx):
                rule = translate_sfx(norm)  # "シーン": model nhỏ dịch thành "Cảnh"
            if rule is None and not ctx.comic:  # nút "SHOP": model nhỏ dịch thành "TÔI MUA"
                rule = ui_word_translation(norm, ctx.source_lang, ctx.target_lang, ctx.glossary)
                if rule is None and ctx.target_lang == "vi":  # "gg wp": model nhỏ để nguyên
                    rule = slang_translation(norm, ctx.glossary)
                if rule is None and ctx.target_lang == "vi" and seg.before is not None:
                    rule = short_answer(norm, *seg.before)  # "I have.": model dịch "Tôi có."
            if rule is not None:
                self.stats["rules"] += 1
                results.append(Translation(seg.region_id, seg.version, rule, from_cache=True))
                continue
            cached = self._db.cache_get(self._key(seg.text, ctx, seg.speaker))
            if cached is None and (lk := self._loose_key(seg.text, ctx, seg.speaker)) is not None:
                cached = self._db.cache_get(lk)
            text = None if cached is None else _display(seg.text, cached)
            if text is not None:
                if ctx.target_lang == "vi":  # bản lưu trước vòng 53: "W-Cậu đang làm gì"
                    text = stutter_in_vietnamese(seg.text, text)
                self.stats["cache_hits"] += 1
                results.append(Translation(seg.region_id, seg.version, text, from_cache=True))
                continue
            # Câu chỉ khác con số với câu đã dịch: điền số mới vào bản dịch cũ.
            tk = self._template_key(seg.text, ctx, seg.speaker)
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
            unique.setdefault(_same(seg), seg)
        to_send = list(unique.values())

        translated_by_norm: dict[str, str] = {}
        for start in range(0, len(to_send), self._batch_size):
            batch = to_send[start : start + self._batch_size]
            bctx = self._with_known_names(batch, ctx)
            out = self._ask(batch, bctx)
            self.stats["model_segments"] += len(batch)
            out = self._retry_copied(batch, out, bctx)
            # Bản dịch của bộ dịch dự phòng (chất lượng thấp hơn) không ghi bộ nhớ:
            # lần sau bộ dịch chính dịch lại.
            cacheable = getattr(self._translator, "last_cacheable", True)
            done = self._accept(batch, out, cacheable, ctx, translated_by_norm)
            if cacheable and ctx.learn_names:
                self._learn_names(batch, out, ctx)
            dropped = [s for s in batch if s.region_id not in done]
            if dropped and len(batch) > 1:
                # Model (nhất là model nhỏ trên máy) đôi khi bỏ sót một dòng trong lô: dịch lại
                # riêng từng dòng đó một lần, thay vì để khung trống.
                for seg in dropped[: self.MAX_SINGLE_RETRIES]:
                    try:
                        again = self._ask([seg], bctx)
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
            self._retry_leftovers(batch, bctx, ctx, translated_by_norm)

        for seg in pending:
            text = translated_by_norm.get(_same(seg))
            if text is not None:
                results.append(Translation(seg.region_id, seg.version, text))
        return results

    def _ask(self, segments: Sequence[Segment], ctx: TranslationContext) -> dict[int, str]:
        """Gọi model. "W-What are you doing?" gửi đi không có chỗ nói lắp (xem context/stutter)."""
        plain = [(s, without_stutter(s.text)) for s in segments]
        return self._translator.translate(
            [s if text == s.text else replace(s, text=text) for s, text in plain], ctx
        )

    def _retry_copied(
        self, batch: Sequence[Segment], out: dict[int, str], bctx: TranslationContext
    ) -> dict[int, str]:
        """Model nhỏ gặp đoạn đầu là chữ nó giữ nguyên ("Boss") thì có lúc chép nguyên cả lô
        ("SELL" -> "SELL"). Nhắc trong prompt không ăn thua, gửi lại y như vậy cũng ra y như vậy;
        đảo thứ tự các đoạn thì dịch được. Lô có tên riêng để nguyên là bình thường: chỉ dịch lại
        khi chép gần hết lô."""
        if not bctx.target_lang.lower().startswith("vi"):
            return out  # dịch sang tiếng khác: chữ Latin giữ nguyên có thể là đúng
        copied = [s for s in batch if _same_text(s.text, out.get(s.region_id))]
        if len(copied) < self.COPIED_MIN or len(copied) < self.COPIED_SHARE * len(batch):
            return out
        log.warning("Model chép nguyên %d/%d đoạn, dịch lại một lần", len(copied), len(batch))
        try:
            again = self._ask(copied[::-1], bctx)
        except TranslationError as e:
            log.warning("Dịch lại lô bị chép nguyên lỗi: %s", e)
            return out
        self.stats["model_segments"] += len(copied)
        fixed = {
            s.region_id: again[s.region_id]
            for s in copied
            if again.get(s.region_id) and not _same_text(s.text, again[s.region_id])
        }
        self.stats["copied_fixed"] += len(fixed)
        return {**out, **fixed}

    def _retry_leftovers(
        self,
        batch: Sequence[Segment],
        bctx: TranslationContext,
        ctx: TranslationContext,
        translated_by_norm: dict[str, str],
    ) -> None:
        """Bản dịch tiếng Việt còn sót chữ Hán/Kana/Hangul (laptop 24/12, truyện Trung qua Ollama:
        "thị trưởng thành phố 科魔那"): dịch lại riêng đoạn đó một lần, nhắc đúng chữ bị sót; bản
        mới sót ít hơn thì thay (và ghi đè bộ nhớ dịch)."""
        if not ctx.target_lang.lower().startswith("vi"):
            return
        tried = 0
        for seg in batch:
            text = translated_by_norm.get(_same(seg))
            runs = leftover_cjk(text) if text else []
            if not runs or tried >= self.MAX_SINGLE_RETRIES:
                continue
            tried += 1
            note = (
                "bản dịch trước còn để nguyên chữ gốc "
                + ", ".join(runs[:4])
                + ". Viết toàn bộ bằng tiếng Việt, không để sót chữ Hán, Kana hay Hangul: "
                "tên riêng Trung Quốc đọc theo âm Hán-Việt, tên Nhật và Hàn phiên âm chữ Latinh."
            )
            try:
                again = self._ask([seg], replace(bctx, retry_note=note))
            except TranslationError as e:
                log.warning("Dịch lại đoạn còn sót chữ gốc lỗi: %s", e)
                return
            self.stats["model_segments"] += 1
            raw = again.get(seg.region_id)
            better = None if raw is None else _display(seg.text, raw)
            if better is None or sum(map(len, leftover_cjk(better))) >= sum(map(len, runs)):
                continue
            cacheable = getattr(self._translator, "last_cacheable", True)
            if self._accept([seg], again, cacheable, ctx, translated_by_norm):
                self.stats["leftover_fixed"] += 1

    # ----- tên riêng tự nhớ -----
    def _profile_names(self, profile: str) -> dict[str, str]:
        now = time.monotonic()
        with self._names_lock:
            entry = self._names.get(profile)
            if entry is None or now - entry[0] > self.NAMES_RELOAD_S:
                entry = (now, self._db.names_load(profile))
                self._names[profile] = entry
            return entry[1]

    def _with_known_names(
        self, batch: Sequence[Segment], ctx: TranslationContext
    ) -> TranslationContext:
        """Gửi kèm các tên đã nhớ có mặt trong lô, để model viết tên thống nhất."""
        if not ctx.learn_names:
            return ctx
        names = self._profile_names(ctx.profile_name)
        read = self._read_names(batch, ctx, names)
        if not names:
            return replace(ctx, known_names=read) if read else ctx
        text = "\n".join(_fold(s.text) for s in batch)
        found = [src for src in names if _fold(src) in text and src not in ctx.glossary]
        if not found:
            return replace(ctx, known_names=read) if read else ctx
        found.sort(key=len, reverse=True)  # tên dài trước: "Lý Tiêu Dao" trước "Lý"
        found = found[: self.MAX_KNOWN_NAMES]
        self._db.names_used(ctx.profile_name, found)
        known = [f"{src} => {names[src]}" for src in found] + read
        return replace(ctx, known_names=known[: self.MAX_KNOWN_NAMES])

    def _read_names(
        self, batch: Sequence[Segment], ctx: TranslationContext, names: dict[str, str]
    ) -> list[str]:
        """Cách viết tên người Nhật, Hàn dò được trong đoạn, cho bộ dịch hay đọc sai (model trên
        máy, bộ dịch nhanh). Tên đã nhớ và tên trong từ điển của người dùng luôn được dùng trước."""
        langs = getattr(self._translator, "name_reading_langs", ())
        if not langs or ctx.target_lang != "vi":
            return []
        lang = (ctx.source_lang or "").split("-")[0].lower()
        read: list[tuple[str, str]] = []
        for code, script, finder in (
            # Không rõ tiếng nguồn: chỉ tra đoạn có kana, chữ Hán không kana có thể là tiếng Trung.
            ("ja", _KANA, find_ja_names),
            ("ko", _HANGUL, find_ko_names),
        ):
            if code not in langs or (lang and lang != code):
                continue
            texts = [s.text for s in batch if lang or script.search(s.text)]
            if not texts:
                continue
            with self._names_lock:
                seen = self._read_seen.setdefault((ctx.profile_name, code), {})
                read += finder(texts, seen)
        return [f"{a} => {b}" for a, b in read if a not in names and a not in ctx.glossary]

    def _learn_names(
        self, batch: Sequence[Segment], out: dict[int, str], ctx: TranslationContext
    ) -> None:
        """Nhớ tên model đề nghị, chỉ khi chắc: tên gốc có trong đoạn gốc và cách viết có trong
        bản dịch của chính đoạn đó. Tên giữ nguyên văn (tên phương Tây) không cần nhớ."""
        proposed = getattr(out, "names", None) or []
        if not proposed:
            return
        names = self._profile_names(ctx.profile_name)
        glossary = {_fold(k) for k in ctx.glossary}
        for src, vi in proposed:
            if not (1 <= len(src) <= self.MAX_NAME_SRC and 1 <= len(vi) <= self.MAX_NAME_VI):
                continue
            fsrc, fvi = _fold(src), _fold(vi)
            if fsrc == fvi or fsrc in glossary or src in names:
                continue
            if not any(ch.isalpha() for ch in src):
                continue
            seen = any(
                fsrc in _fold(seg.text) and fvi in _fold(out.get(seg.region_id, ""))
                for seg in batch
            )
            if not seen:
                log.debug("Bỏ tên model đề nghị không khớp đoạn: %r => %r", src, vi)
                continue
            if self._db.names_add(ctx.profile_name, src, vi):
                with self._names_lock:
                    names[src] = vi
                self.stats["names_learned"] += 1
                log.info("Nhớ tên riêng (%s): %s => %s", ctx.profile_name, src, vi)

    def forget_names(self, profile: str | None = None) -> int:
        with self._names_lock:
            if profile is None:
                self._names.clear()
            else:
                self._names.pop(profile, None)
        return self._db.names_clear(profile)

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
            if ctx.target_lang == "vi":
                if seg.speaker is not None:
                    text = enforce(text, seg.speaker)
                elif not ctx.address:  # hồ sơ game đã ghi cách xưng hô thì theo hồ sơ
                    text = fix_called(seg.text, fix_pairs(seg.text, text))
                text = stutter_in_vietnamese(seg.text, text)
            done.add(seg.region_id)
            translated_by_norm[_same(seg)] = text
            if not cacheable:
                continue
            if ctx.recent_lines and is_short_reply(seg.text):
                continue  # "No, I didn't." đúng với câu trước này, sai với câu trước khác
            key = self._key(seg.text, ctx, seg.speaker)
            self._db.cache_put(key, seg.text, text, self._translator.model_id)
            loose = self._loose_key(seg.text, ctx, seg.speaker)
            if loose is not None:
                self._db.cache_put(loose, seg.text, text, self._translator.model_id)
            tk = self._template_key(seg.text, ctx, seg.speaker)
            template = None if tk is None else make_template(seg.text, text)
            if tk is not None and template is not None:
                self._db.cache_put(tk, seg.text, template, self._translator.model_id)
            if self._record_history:
                self._db.history_add(ctx.profile_name, seg.text, text)
        return done

    def save_correction(self, source_text: str, corrected: str, ctx: TranslationContext) -> None:
        """Người dùng sửa bản dịch: lần sau luôn dùng bản này (TR-04)."""
        self._db.correction_put(ctx.profile_name, normalize_text(source_text), corrected)
