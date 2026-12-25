"""Chữ tượng thanh tiếng Nhật trong truyện tranh: tra bảng (context/sound_effects.py)."""

from dichtat.context.sound_effects import translate_sfx
from dichtat.core.models import Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator


def test_sound_effects_found_in_their_usual_spellings():
    """Gemma 4 E2B dịch "シーン" thành "Cảnh", "ガチャ" thành "Gacha", "ペコペコ" là "mập mạp"."""
    assert translate_sfx("シーン") == "Im phăng phắc"
    assert translate_sfx("シ〜〜ン…") == "Im phăng phắc"  # dấu kéo dài, chấm lửng
    assert translate_sfx("ガチャ") == "Cạch"
    assert translate_sfx("ペコペコ") == "Cúi rạp"
    assert translate_sfx("ドキドキ!!") == "Thình thịch!!"  # giữ dấu chấm than, tối đa hai
    assert translate_sfx("ドキドキ!!!") == "Thình thịch!!"
    assert translate_sfx("どきどき") == "Thình thịch"  # viết bằng hiragana
    assert translate_sfx("ゴゴゴゴゴゴ") == translate_sfx("ゴゴゴゴ")  # kéo dài bằng lặp chữ


def test_dialogue_and_bare_single_kana_are_left_to_the_model():
    assert translate_sfx("ピッ") == "Bíp"
    assert translate_sfx("ピ") is None  # một chữ không có đuôi ッ: có thể là chữ khác
    assert translate_sfx("ドキドキしてる") is None  # lời thoại có chữ tượng thanh
    assert translate_sfx("ガチャを引こう！") is None
    assert translate_sfx("こんにちは") is None
    assert translate_sfx("Hello") is None
    assert translate_sfx("") is None
    assert translate_sfx("！！") is None


def test_service_uses_the_table_only_when_reading_comics(db):
    tr = MockTranslator()
    svc = TranslationService(tr, db)
    seg = [Segment(1, 1, "シーン…")]
    comic = TranslationContext(profile_name="web", source_lang="ja", comic=True)
    out = svc.translate(seg, comic)
    assert [t.text for t in out] == ["Im phăng phắc"] and tr.calls == []
    assert svc.stats["rules"] == 1
    # Tự nhận ngôn ngữ cũng dùng; nguồn Trung, đích khác tiếng Việt, ngoài truyện tranh thì không.
    auto = TranslationContext(profile_name="web", comic=True)
    assert svc.translate([Segment(2, 1, "ガチャ")], auto)[0].text == "Cạch"
    for text, ctx in (
        ("ドキドキ", TranslationContext(profile_name="web", source_lang="ja")),
        ("シーン", TranslationContext(profile_name="web", source_lang="zh", comic=True)),
        ("ドキドキ", TranslationContext(source_lang="ja", target_lang="en", comic=True)),
    ):
        before = len(tr.calls)
        svc.translate([Segment(3, 1, text)], ctx)
        assert len(tr.calls) > before  # gửi model, không tra bảng
    game = TranslationContext(profile_name="web", source_lang="ja")
    assert svc.translate([Segment(4, 1, "ガチャ")], game)[0].text == "Quay gacha"
