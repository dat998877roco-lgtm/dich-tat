import json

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
