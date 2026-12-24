"""Gửi kèm câu thoại vừa dịch (câu gốc => bản dịch) để giữ xưng hô giữa các lần dịch."""

from __future__ import annotations

from dichtat.context.recent import RecentPairs, is_sentence
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.mock import MockTranslator


def test_is_sentence():
    assert is_sentence("Who are you, stranger?")
    assert is_sentence("お前は誰だ？")
    assert is_sentence("여기서 뭐 해?")
    assert not is_sentence("HP 120")
    assert not is_sentence("Save Game")
    assert not is_sentence("設定")


def test_recent_pairs_keep_order_skip_noise_and_expire():
    now = [0.0]
    r = RecentPairs(maxlen=3, max_age_s=60, clock=lambda: now[0])
    r.add("Who are you, stranger?", "Ngươi là ai, kẻ lạ mặt?")
    r.add("Save Game", "Lưu game")  # nhãn giao diện: bỏ
    r.add("I am  nobody   important.", "Ta chẳng là ai cả.")
    r.add("Same text here ok", "Same text here ok")  # chưa dịch (giống hệt): bỏ
    r.add("x " * 400, "y")  # đoạn quá dài: bỏ
    assert r.lines() == [
        "Who are you, stranger? => Ngươi là ai, kẻ lạ mặt?",
        "I am nobody important. => Ta chẳng là ai cả.",
    ]
    r.add("Who are you, stranger?", "Ngươi là ai?")  # gặp lại: lên làm mới nhất, không lặp
    assert r.lines()[-1] == "Who are you, stranger? => Ngươi là ai?" and len(r.lines()) == 2
    assert r.lines(exclude={"Who are you,  stranger?"}) == [
        "I am nobody important. => Ta chẳng là ai cả."
    ]
    for i in range(5):
        r.add(f"Line number {i} here", f"Dòng {i}")
    assert len(r.lines()) == 3 and r.lines()[0].startswith("Line number 2")
    now[0] = 61.0
    assert r.lines() == []
    r.clear()
    assert r.lines() == []


class Spy(MockTranslator):
    def __init__(self):
        super().__init__()
        self.ctxs = []

    def translate(self, segments, ctx):
        self.ctxs.append(ctx)
        return super().translate(segments, ctx)


def test_region_worker_sends_previous_dialogue(qapp):
    from dichtat.app.ocr_worker import OcrWorker
    from dichtat.storage.db import Database

    spy = Spy()
    w = OcrWorker(lambda lang: None, lambda name: spy, lambda: Database(":memory:"))
    done = []
    w.translate_done.connect(lambda i, r: done.append(r.text))
    ctx = TranslationContext(content_hint="kiếm hiệp")
    w.translate(1, "Who goes there, stranger?", "en", "mock", ctx)
    w.translate(2, "Answer me, or leave this place.", "en", "mock", ctx)
    assert spy.ctxs[0].recent_lines == []
    assert spy.ctxs[1].recent_lines == [
        "Who goes there, stranger? => [vi] Who goes there, stranger?"
    ]
    assert spy.ctxs[1].content_hint == "kiếm hiệp" and ctx.recent_lines == []
    assert len(done) == 2


def test_window_scanner_sends_previous_dialogue(qapp):
    import threading

    from dichtat.core.service import TranslationService
    from dichtat.storage.db import Database
    from tests.test_window_mode import make_scanner

    spy = Spy()
    scanner, *_ = make_scanner([], spy)
    service = TranslationService(spy, Database(":memory:"))
    ctx = TranslationContext()
    scanner.recent.add("Who goes there, stranger?", "Kẻ nào đó, lạ mặt?")
    seg = Segment(7, 1, "Answer me, or leave this place.")
    scanner._ready_segments = lambda now: ([seg], {(seg.region_id, seg.version)}, None)
    scanner._is_current = lambda s: True
    scanner._translate_step(service, ctx, threading.Event())
    assert spy.ctxs[-1].recent_lines == ["Who goes there, stranger? => Kẻ nào đó, lạ mặt?"]
    assert scanner.recent.lines()[-1].startswith("Answer me, or leave this place. =>")


def test_window_scanner_sends_speaker_name_on_screen(qapp):
    from dichtat.core.models import Rect
    from tests.test_window_mode import Scene, make_scanner, texts, wait

    scene = Scene()
    name, line1, line2 = "Aria", "Stay behind me, it is not safe.", "I said stay behind me!"
    far = "Quest: find the lost key"
    scene.set(
        {
            far: Rect(400, 10, 200, 20),
            name: Rect(20, 130, 80, 24),
            line1: Rect(20, 200, 420, 30),
        }
    )
    spy = Spy()
    scanner, _ = make_scanner(scene, spy)
    scanner.start(42, "en", "mock")
    try:
        assert wait(qapp, lambda: f"[vi] {line1}" in texts(scanner))
        assert spy.ctxs[0].screen_lines == []  # cả ba cùng gửi một lượt: không cần nhắc lại
        scene.set(
            {
                far: Rect(400, 10, 200, 20),
                name: Rect(20, 130, 80, 24),
                line2: Rect(20, 200, 420, 30),
            }
        )
        assert wait(qapp, lambda: f"[vi] {line2}" in texts(scanner))
        last = spy.ctxs[-1]
        assert [s.text for s in spy.calls[-1]] == [line2]
        # tên người nói không đổi nên không gửi lại, nhưng đi kèm làm ngữ cảnh, đứng gần nhất
        assert last.screen_lines[0] == "Aria => [vi] Aria"
        assert all(not s.startswith(line2) for s in last.screen_lines)
        assert f"{line1} => [vi] {line1}" in last.recent_lines
    finally:
        scanner.stop()


def test_user_message_mentions_on_screen_only_when_present():
    from dichtat.context.prompt import build_user_message

    seg = [Segment(1, 1, "I said stay behind me!")]
    plain = build_user_message(seg, TranslationContext())
    assert "on_screen" not in plain
    msg = build_user_message(seg, TranslationContext(screen_lines=["Aria => Aria"]))
    assert '"on_screen": ["Aria => Aria"]' in msg and "ai đang nói" in msg


def test_user_message_carries_known_idioms():
    from dichtat.context.idioms import IDIOMS_ZH, find_idioms
    from dichtat.context.prompt import build_user_message

    assert all(v and k for k, v in IDIOMS_ZH.items())
    assert find_idioms(["你这么做简直是对牛弹琴。"]) == ["对牛弹琴 => đàn gảy tai trâu"]
    assert find_idioms(["這招真是一石二鳥，也是錦上添花"]) == [
        "一石二鳥 => một mũi tên trúng hai đích",
        "錦上添花 => thêu hoa trên gấm",
    ]
    assert find_idioms(["Hello there", "你好"]) == []
    # hai nửa một câu tục ngữ: một mục; giản thể và phồn thể đều nhận
    assert find_idioms(["近朱者赤，近墨者黑啊"]) == [
        "近朱者赤 => gần mực thì đen, gần đèn thì sáng"
    ]
    assert find_idioms(["三十六計，走為上計！"]) == [
        "走為上計 => ba mươi sáu kế, chuồn là thượng sách"
    ]
    assert len(set(IDIOMS_ZH.values())) >= 40
    msg = build_user_message([Segment(1, 1, "简直是对牛弹琴")], TranslationContext())
    assert '"idioms": ["对牛弹琴 => đàn gảy tai trâu"]' in msg and "thành ngữ" in msg
    plain = build_user_message([Segment(1, 1, "你好")], TranslationContext())
    assert "idioms" not in plain


def test_user_message_carries_known_terms():
    from dichtat.context.prompt import build_user_message
    from dichtat.context.terms import TERMS_EN, TERMS_ZH, find_terms

    assert all(v and k for k, v in {**TERMS_ZH, **TERMS_EN}.items())
    assert find_terms(["Senior Brother, the sect master wants the Tang Clan dead."]) == [
        "Senior Brother => sư huynh",
        "Sect Master => chưởng môn",
        "Tang Clan => Đường Môn",
    ]
    assert find_terms(["師妹，掌门在等你"]) == ["師妹 => sư muội", "掌门 => chưởng môn"]
    # nguyên từ, số nhiều, xuống dòng giữa cụm từ
    assert find_terms(["Ten spirit stones", "a senior\nbrother"]) == [
        "Senior Brother => sư huynh",
        "Spirit Stone => linh thạch",
    ]
    assert find_terms(["Wudangs", "Shaolinesque", "the sectmaster", "Emeinent"]) == [
        "Wudang => Võ Đang"
    ]
    assert find_terms(["Hello there", "你好", "", "  "]) == []
    # từ điển của hồ sơ thắng: không gửi thuật ngữ trùng khóa
    assert find_terms(["Senior Brother!"], skip=["senior brother "]) == []
    assert len(find_terms(["".join(TERMS_ZH)])) == 8

    msg = build_user_message([Segment(1, 1, "Junior Sister, run!")], TranslationContext())
    assert '"terms": ["Junior Sister => sư muội"]' in msg and "kiếm hiệp" in msg
    glossary = TranslationContext(glossary={"Junior Sister": "tiểu sư muội"})
    assert "terms" not in build_user_message([Segment(1, 1, "Junior Sister, run!")], glossary)
    assert "terms" not in build_user_message(
        [Segment(1, 1, "Junior Sister, run!")], TranslationContext(target_lang="en")
    )
    plain = build_user_message([Segment(1, 1, "Hello there")], TranslationContext())
    assert "terms" not in plain and "kiếm hiệp" not in plain
