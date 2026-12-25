import json

from dichtat.context.names import trusted_names
from dichtat.context.prompt import OUTPUT_SCHEMA, build_system_prompt, build_user_message
from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from dichtat.engines.translate.parsing import Translations, parse_translations
from dichtat.storage.db import Database


def test_parse_translations_reads_optional_names():
    raw = json.dumps(
        {
            "translations": [{"id": 1, "text": "Lý Tiêu Dao rút kiếm."}],
            "names": [
                {"src": "李逍遥", "vi": "Lý Tiêu Dao"},
                {"src": "", "vi": "x"},
                {"src": "A"},
                "rác",
            ],
        },
        ensure_ascii=False,
    )
    out = parse_translations(raw, {1})
    assert dict(out) == {1: "Lý Tiêu Dao rút kiếm."}
    assert out.names == [("李逍遥", "Lý Tiêu Dao")]
    plain = parse_translations('{"translations": []}', {1})
    assert isinstance(plain, Translations) and plain.names == []


def test_schema_names_optional_and_prompt_asks_only_when_learning():
    assert OUTPUT_SCHEMA["required"] == ["translations"]
    assert "names" in OUTPUT_SCHEMA["properties"]
    segs = [Segment(1, 1, "李逍遥拔剑。")]
    off = build_user_message(segs, TranslationContext())
    assert "names" not in off and "known_names" not in off
    on = build_user_message(
        segs, TranslationContext(learn_names=True, known_names=["李逍遥 => Lý Tiêu Dao"])
    )
    assert "ghi thêm vào names" in on and '"known_names": ["李逍遥 => Lý Tiêu Dao"]' in on
    # lời dặn nằm ở tin nhắn, prompt hệ thống giữ nguyên (không làm hỏng prompt cache)
    assert build_system_prompt(TranslationContext(learn_names=True)) == build_system_prompt(
        TranslationContext()
    )


class NameTranslator(MockTranslator):
    """Dịch theo bảng; đề nghị nhớ tên theo `propose`; ghi lại ngữ cảnh nhận được."""

    def __init__(self, table, propose):
        super().__init__()
        self.table = table
        self.propose = propose
        self.contexts = []

    def translate(self, segments, ctx):
        self.calls.append(list(segments))
        self.contexts.append(ctx)
        return Translations({s.region_id: self.table[s.text] for s in segments}, self.propose)


def test_service_learns_checked_names_and_sends_them_back():
    table = {
        "李逍遥拔剑。": "Lý Tiêu Dao rút kiếm.",
        "李逍遥笑了。": "Lý Tiêu Dao cười.",
        "Aria waved.": "Aria vẫy tay.",
    }
    propose = [
        ("李逍遥", "Lý Tiêu Dao"),  # đúng: có trong gốc và bản dịch
        ("林月如", "Lâm Nguyệt Như"),  # không có trong đoạn: bỏ
        ("Aria", "Aria"),  # giữ nguyên văn: không cần nhớ
        ("拔剑", "Bạt Kiếm"),  # cách viết không có trong bản dịch: bỏ
    ]
    db = Database(":memory:")
    tr = NameTranslator(table, propose)
    svc = TranslationService(tr, db)
    ctx = TranslationContext(profile_name="truyen", learn_names=True)
    svc.translate([Segment(1, 1, "李逍遥拔剑。"), Segment(2, 1, "Aria waved.")], ctx)
    assert db.names_load("truyen") == {"李逍遥": "Lý Tiêu Dao"}
    assert svc.stats["names_learned"] == 1
    assert tr.contexts[0].known_names == []
    tr.propose = []
    svc.translate([Segment(3, 1, "李逍遥笑了。")], ctx)
    assert tr.contexts[1].known_names == ["李逍遥 => Lý Tiêu Dao"]
    # hồ sơ khác không thấy tên này; tắt tự nhớ thì không gửi, không học
    other = TranslationService(NameTranslator(table, propose), db)
    other.translate([Segment(4, 1, "李逍遥笑了。")], TranslationContext(profile_name="game"))
    assert db.names_load("game") == {}


def test_service_skips_learning_from_fallback_and_glossary_terms():
    table = {"李逍遥拔剑。": "Lý Tiêu Dao rút kiếm."}
    db = Database(":memory:")
    tr = NameTranslator(table, [("李逍遥", "Lý Tiêu Dao")])
    tr.last_cacheable = False  # bản dịch của bộ dịch dự phòng
    svc = TranslationService(tr, db)
    svc.translate([Segment(1, 1, "李逍遥拔剑。")], TranslationContext("vi", learn_names=True))
    assert db.names_load("default") == {}
    tr.last_cacheable = True
    ctx = TranslationContext(learn_names=True, glossary={"李逍遥": "Tiêu Dao"})
    TranslationService(tr, db).translate([Segment(2, 1, "李逍遥拔剑。")], ctx)
    assert db.names_load("default") == {}


def test_names_keep_first_spelling_cap_and_clear():
    db = Database(":memory:")
    assert db.names_add("p", "李逍遥", "Lý Tiêu Dao")
    assert not db.names_add("p", "李逍遥", "Li Xiaoyao")  # giữ cách viết đầu tiên
    assert db.names_load("p") == {"李逍遥": "Lý Tiêu Dao"}
    db.names_used("p", ["李逍遥"])
    for i in range(5):
        db.names_add("p", f"名{i}", f"Danh {i}", cap=3)
    names = db.names_load("p")
    assert len(names) == 3 and "李逍遥" in names  # tên hay dùng được giữ
    svc = TranslationService(MockTranslator(), db)
    assert svc.forget_names("p") == 3 and db.names_load("p") == {}


class ScoutTranslator(MockTranslator):
    """Model trên máy: không tự khai tên khi dịch, chỉ trả lời khi được hỏi riêng."""

    def __init__(self, table, names):
        super().__init__()
        self.table = table
        self.names = names
        self.asked = []
        self.contexts = []

    def translate(self, segments, ctx):
        self.contexts.append(ctx)
        return Translations({s.region_id: self.table[s.text] for s in segments})

    def find_names(self, lines, lang, cancelled):
        self.asked.append((list(lines), lang))
        return None if cancelled() else self.names


def _story():
    rooms = dict(zip("赤青白黒金銀緑紫", "đỏ xanh trắng đen vàng bạc lục tím".split(), strict=True))
    table = {
        f"如月は{ja}い部屋を出た。": f"Đêm đó Kisaragi rời phòng {vi}." for ja, vi in rooms.items()
    }
    return table, [Segment(i + 1, 1, src) for i, src in enumerate(table)]


def test_names_are_asked_when_idle_and_used_afterwards():
    table, segs = _story()
    tr = ScoutTranslator(table, [("如月", "Kisaragi"), ("部屋", "phòng"), ("神崎", "Kanzaki")])
    db = Database(":memory:")
    svc = TranslationService(tr, db)
    ctx = TranslationContext(source_lang="ja", profile_name="truyen", learn_names=True)
    svc.translate(segs[:7], ctx)
    assert not svc.scout_names(ctx, lambda: False) and tr.asked == []  # chưa đủ câu
    svc.translate(segs[7:], ctx)
    assert not svc.scout_names(ctx, lambda: True)  # có chữ mới: bỏ dở
    assert db.names_load("truyen") == {}
    assert svc.scout_names(ctx, lambda: False)  # rảnh: hỏi lại
    assert tr.asked[-1][1] == "ja" and len(tr.asked[-1][0]) == 8
    assert db.names_load("truyen") == {"如月": "Kisaragi"}  # từ thường, tên không có: bỏ
    assert not svc.scout_names(ctx, lambda: False)  # không hỏi lại các câu cũ
    tr.table["如月が来た。それだけだ。"] = "Kisaragi đã đến. Chỉ vậy thôi."
    svc.translate([Segment(50, 1, "如月が来た。それだけだ。")], ctx)
    assert tr.contexts[-1].known_names == ["如月 => Kisaragi"]


def test_names_are_not_asked_when_off_or_when_the_translator_cannot():
    table, segs = _story()
    tr = ScoutTranslator(table, [("如月", "Kisaragi")])
    svc = TranslationService(tr, Database(":memory:"))
    off = TranslationContext(source_lang="ja", learn_names=False)
    svc.translate(segs, off)
    assert not svc.scout_names(off, lambda: False) and tr.asked == []
    plain = NameTranslator(table, [])  # bộ dịch không có cách hỏi riêng (Gemini, Claude)
    svc = TranslationService(plain, Database(":memory:"))
    on = TranslationContext(source_lang="ja", learn_names=True)
    svc.translate(segs, on)
    assert not svc.scout_names(on, lambda: False)


def test_trusted_names_rejects_common_words():
    said = [
        ("师父，弟子知错了。", "Sư phụ, đệ tử biết lỗi rồi."),
        ("师父，您去哪儿？", "Sư phụ, ngài đi đâu vậy?"),
        ("他们到了落霞谷。", "Bọn họ đã đến Lạc Hà Cốc."),
        ("落霞谷下雪了。", "Lạc Hà Cốc có tuyết rồi."),
        ("阿木走了。", "A Mộc đi rồi."),
    ]
    proposed = [("师父", "Sư phụ"), ("落霞谷", "Lạc Hà Cốc"), ("阿木", "A Mộc"), ("他", "Bọn họ")]
    assert trusted_names(proposed, said) == [("落霞谷", "Lạc Hà Cốc")]  # 阿木 mới gặp một lần
    ja = [("田中さんが来た。", "Hôm nay Tanaka đến."), ("田中さんだ。", "Là Tanaka.")]
    assert trusted_names([("田中さん", "Tanaka"), ("田中", "Tanaka")], ja) == [("田中", "Tanaka")]
