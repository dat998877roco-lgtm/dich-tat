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
    svc.translate([Segment(1, 1, "Quest")], TranslationContext(glossary_version=1))
    svc.translate([Segment(1, 1, "Quest")], TranslationContext(glossary_version=2))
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
