from dataclasses import replace

from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator


def test_cache_prevents_second_call(db):
    tr = MockTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="game-a")
    first = svc.translate([Segment(1, 1, "Hello")], ctx)
    second = svc.translate([Segment(2, 1, "Hello")], ctx)
    assert first[0].text == "[vi] Hello" and not first[0].from_cache
    assert second[0].text == "[vi] Hello" and second[0].from_cache
    assert len(tr.calls) == 1


def test_glossary_version_invalidates_cache(db):
    tr = MockTranslator()
    svc = TranslationService(tr, db)
    svc.translate([Segment(1, 1, "Old Quest")], TranslationContext(glossary_version=1))
    svc.translate([Segment(1, 1, "Old Quest")], TranslationContext(glossary_version=2))
    assert len(tr.calls) == 2


def test_profiles_do_not_share_cache(db):
    tr = MockTranslator()
    svc = TranslationService(tr, db)
    svc.translate([Segment(1, 1, "Party")], TranslationContext(profile_name="a"))
    svc.translate([Segment(1, 1, "Party")], TranslationContext(profile_name="b"))
    assert len(tr.calls) == 2


def test_user_correction_wins(db):
    tr = MockTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="g")
    svc.save_correction("Party", "Đội", ctx)
    out = svc.translate([Segment(7, 3, "Party")], ctx)
    assert out[0].text == "Đội" and out[0].version == 3
    assert tr.calls == []


def test_duplicates_sent_once_and_batched(db):
    tr = MockTranslator()
    svc = TranslationService(tr, db, batch_size=2)
    segs = [Segment(i, 1, t) for i, t in enumerate(["A", "B", "A", "C", "  "], start=1)]
    out = svc.translate(segs, TranslationContext())
    assert sorted(r.region_id for r in out) == [1, 2, 3, 4]
    assert [len(c) for c in tr.calls] == [2, 1]


def test_missing_translation_not_cached(db):
    tr = MockTranslator(fail_ids={1})
    svc = TranslationService(tr, db)
    assert svc.translate([Segment(1, 1, "X")], TranslationContext()) == []
    assert svc.stats["missing"] == 1
    svc.translate([Segment(1, 1, "X")], TranslationContext())
    assert len(tr.calls) == 2


def test_history_recorded(db):
    svc = TranslationService(MockTranslator(), db)
    svc.translate([Segment(1, 1, "Hi")], TranslationContext(profile_name="p"))
    assert db.history_recent() == [("p", "Hi", "[vi] Hi")]


def test_ocr_variants_reuse_translation_memory(db):
    from dichtat.core.models import Segment, TranslationContext
    from dichtat.core.service import TranslationService
    from dichtat.engines.translate.mock import MockTranslator

    tr = MockTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext()
    svc.translate([Segment(1, 1, "Complete missions to earn Duel Pass points.")], ctx)
    # OCR đọc lệch dấu câu, khoảng trắng, dấu lạ: dùng lại bản dịch, không gọi model
    for text in (
        "Complete missions to earn Duel Pass points",
        "Complete missions to earn Duel Pass  points.",
        "Complete missions to earn Duel Pàss points.",
    ):
        hit, miss = svc.lookup([Segment(2, 1, text)], ctx)
        assert miss == [] and hit[0].text.startswith("[vi]"), text
    # Hoa thường khác: không dùng chung; chữ ngắn: không dùng khóa lỏng
    assert svc.lookup([Segment(3, 1, "complete missions to earn duel pass points.")], ctx)[1]
    svc.translate([Segment(4, 1, "OK")], ctx)
    assert svc.lookup([Segment(5, 1, "O.K")], ctx)[1]
    assert len(tr.calls) == 2


def test_model_loop_trimmed_before_showing(db):
    class LoopTranslator(MockTranslator):
        def translate(self, segments, ctx):
            self.calls.append(list(segments))
            return {s.region_id: "Tôi không biết. " * 12 for s in segments}

    svc = TranslationService(LoopTranslator(), db)
    out = svc.translate([Segment(1, 1, "I don't know.")], TranslationContext())
    assert out[0].text == "Tôi không biết."


def test_numbers_change_reuses_translation_without_model(db):
    class NumTranslator(MockTranslator):
        def translate(self, segments, ctx):
            self.calls.append(list(segments))
            return {s.region_id: s.text.replace("Gold", "Vàng") for s in segments}

    tr = NumTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="game-a")
    assert svc.translate([Segment(1, 1, "Gold 3,450")], ctx)[0].text == "Vàng 3,450"
    out = svc.translate([Segment(2, 1, "Gold 12,800")], ctx)
    assert out[0].text == "Vàng 12,800" and out[0].from_cache
    assert len(tr.calls) == 1 and svc.stats["template_hits"] == 1
    # hồ sơ khác không dùng chung mẫu
    svc.translate([Segment(3, 1, "Gold 7")], TranslationContext(profile_name="game-b"))
    assert len(tr.calls) == 2


def test_chapter_heading_by_rule_even_if_wrong_translation_was_saved(db):
    """Laptop 24/12: model dịch "CHAPTER LIII." thành "CHƯƠNG XIII." và lưu vào bộ nhớ dịch."""
    tr = MockTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="web", target_lang="vi")
    db.cache_put(svc._key("CHAPTER LIII.", ctx), "CHAPTER LIII.", "CHƯƠNG XIII.", "old")
    out = svc.translate([Segment(1, 1, "CHAPTER LIII."), Segment(2, 1, "第五十三章")], ctx)
    assert [t.text for t in out] == ["CHƯƠNG LIII.", "Chương 53"]
    assert tr.calls == [] and svc.stats["rules"] == 2


def test_lone_game_button_word_by_table_not_by_model(db):
    """Laptop 25/12, Master Duel: gemma4:e2b dịch nút "SHOP" thành "TÔI MUA". Chữ giao diện một từ
    đứng riêng dịch bằng bảng, theo kiểu chữ gốc. Câu, lời thoại có dấu câu, truyện tranh, nguồn
    không phải tiếng Anh, từ điển hồ sơ có từ đó: vẫn để model hoặc từ điển."""
    tr = MockTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="Master Duel", source_lang="en", target_lang="vi")
    db.cache_put(svc._key("SHOP", ctx), "SHOP", "TÔI MUA", "old")
    out = svc.translate(
        [Segment(1, 1, "SHOP"), Segment(2, 1, "Settings"), Segment(3, 1, "New Game")], ctx
    )
    assert [t.text for t in out] == ["CỬA HÀNG", "Cài đặt", "Trò chơi mới"]
    assert tr.calls == [] and svc.stats["rules"] == 3
    for text in ("Help!", "Go back", "Shop now?"):
        svc.translate([Segment(9, 1, text)], ctx)
    svc.translate([Segment(9, 1, "BACK")], replace(ctx, comic=True))
    svc.translate([Segment(9, 1, "Start")], replace(ctx, source_lang="fr"))
    svc.translate([Segment(9, 1, "Shop")], replace(ctx, glossary={"shop": "Tiệm"}))
    assert len(tr.calls) == 6


def test_bar_beside_a_button_read_as_i_is_dropped(db):
    """Laptop 25/12, Master Duel: vạch xanh cạnh nút bị OCR đọc thành "I": "I SHOP" ra "Tôi mua
    sắm". Bỏ "I", "|", "l" trước tên mục viết hoa; "I QUIT", "I shop here" vẫn để model."""
    tr = MockTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="Master Duel", source_lang="en", target_lang="vi")
    texts = ["I SHOP", "I DECK", "| SOLO", "lSHOP", "DECK"]
    out = svc.translate([Segment(i, 1, t) for i, t in enumerate(texts)], ctx)
    assert [t.text for t in out] == ["CỬA HÀNG", "BỘ BÀI", "CHƠI ĐƠN", "CỬA HÀNG", "BỘ BÀI"]
    assert tr.calls == []
    for text in ("I QUIT", "I shop here", "INVENTORY BAG", "I Shop"):
        svc.translate([Segment(9, 1, text)], ctx)
    assert len(tr.calls) == 4


def test_user_correction_still_wins_over_heading_rule(db):
    svc = TranslationService(MockTranslator(), db)
    ctx = TranslationContext(profile_name="web", target_lang="vi")
    svc.save_correction("PROLOGUE", "KHỞI ĐẦU", ctx)
    assert svc.translate([Segment(1, 1, "PROLOGUE")], ctx)[0].text == "KHỞI ĐẦU"


class _LeftoverTranslator:
    """Lần đầu để sót tên chữ Hán; được nhắc thì đọc theo âm Hán-Việt."""

    model_id = "leftover"

    def __init__(self):
        self.notes = []

    def translate(self, segments, ctx):
        self.notes.append(ctx.retry_note)
        if ctx.retry_note:
            return {s.region_id: "thị trưởng thành phố Khoa Ma Na" for s in segments}
        return {s.region_id: "thị trưởng thành phố 科魔那" for s in segments}


def test_leftover_chinese_name_is_retried_once_with_a_note(db):
    """Laptop 24/12, Pepper&Carrot bản Trung qua Ollama: '科魔那' còn nguyên chữ Hán trong bản
    dịch tiếng Việt."""
    from dichtat.core.service import leftover_cjk

    assert leftover_cjk("thị trưởng 科魔那 và ねこ") == ["科魔那", "ねこ"]
    assert leftover_cjk("Khoa Ma Na") == []
    tr = _LeftoverTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="manhua", target_lang="vi")
    out = svc.translate([Segment(1, 1, "科魔那市长")], ctx)
    assert out[0].text.lower() == "thị trưởng thành phố khoa ma na"
    assert tr.notes[0] == "" and "科魔那" in tr.notes[1] and len(tr.notes) == 2
    assert svc.stats["leftover_fixed"] == 1
    # Bản đã sửa vào bộ nhớ dịch: lần sau không gọi model
    again = svc.translate([Segment(2, 1, "科魔那市长")], ctx)
    assert again[0].text == out[0].text and len(tr.notes) == 2


class _CopyingTranslator:
    """Gemma 4 E2B: lô mở đầu bằng "Boss" thì chép nguyên cả lô; đảo thứ tự thì dịch được."""

    model_id = "copying"

    def __init__(self):
        self.sent = []

    def translate(self, segments, ctx):
        self.sent.append([s.text for s in segments])
        copy = segments[0].text == "Boss"
        return {
            s.region_id: s.text if copy or s.text == "Boss" else f"Dịch {s.text}" for s in segments
        }


def test_batch_copied_by_the_model_is_sent_again_in_reverse(db):
    tr = _CopyingTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="game", source_lang="en", target_lang="vi")
    texts = ["Boss", "Vault", "Relic", "Tavern"]
    out = svc.translate([Segment(i, 1, t) for i, t in enumerate(texts)], ctx)
    assert [t.text for t in out] == ["Boss", "Dịch Vault", "Dịch Relic", "Dịch Tavern"]
    assert tr.sent == [texts, texts[::-1]] and svc.stats["copied_fixed"] == 3
    # Bộ nhớ dịch giữ bản đã sửa
    assert svc.translate([Segment(9, 1, "Relic")], ctx)[0].text == "Dịch Relic"
    assert len(tr.sent) == 2


def test_few_kept_names_or_vietnamese_text_are_not_sent_again(db):
    class Same(_CopyingTranslator):
        def translate(self, segments, ctx):
            self.sent.append([s.text for s in segments])
            return {s.region_id: s.text for s in segments}

    for texts in (
        ["Petra", "Guyuk"],
        ["Đã có rồi", "Của tôi đây", "Người chơi"],
        ["12", "3/4", "%"],
    ):
        tr = Same()
        svc = TranslationService(tr, db)
        ctx = TranslationContext(profile_name="p", target_lang="vi")
        svc.translate([Segment(i, 1, t) for i, t in enumerate(texts)], ctx)
        assert len(tr.sent) == 1


def test_copied_batch_is_not_sent_again_when_translating_into_english(db):
    tr = _CopyingTranslator()
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="game", source_lang="en", target_lang="en")
    svc.translate([Segment(i, 1, t) for i, t in enumerate(["Boss", "Vault", "Relic"])], ctx)
    assert len(tr.sent) == 1 and svc.stats["copied_fixed"] == 0


def test_no_retry_when_translating_into_other_languages(db):
    tr = _LeftoverTranslator()
    svc = TranslationService(tr, db)
    svc.translate([Segment(1, 1, "科魔那市长")], TranslationContext(target_lang="ja"))
    assert tr.notes == [""]
