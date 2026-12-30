"""Câu trả lời cụt tiếng Anh dịch theo câu ngay trước ("Tôi có." thành "Rồi.")."""

import pytest

from dichtat.context.short_answer import Exchange, is_short_reply, short_answer
from dichtat.core.models import Rect, Segment, TranslationContext
from dichtat.core.service import TranslationService
from dichtat.engines.translate.mock import MockTranslator
from dichtat.storage.db import Database


@pytest.mark.parametrize(
    ("before", "before_vi", "reply", "answer"),
    [
        ("Have you woken the others?", "Cô gọi mọi người dậy chưa?", "I have.", "Rồi."),
        ("Did you receive the letter?", "Bạn nhận được thư chưa?", "We did not.", "Chưa."),
        ("Are you going tonight?", "Tối nay cậu đi à?", "Yes I am.", "Đúng vậy."),
        ("Captain, did you hear that?", "Đội trưởng nghe thấy không?", "I did.", "Có."),
        ("Is the king dead?", "Vua chết rồi sao?", "He is.", "Đúng vậy."),
        ("Can I have it?", "Tôi lấy nó được không?", "No, you can’t.", "Không được."),
        ("Can you hear me?", "Anh có thể nghe thấy tôi không?", "I can.", "Có."),
        ("Should we wait?", "Chúng ta có nên đợi không?", "We should.", "Nên vậy."),
        ("Have you eaten?", "Con ăn chưa?", "No.", "Chưa."),
        ("Has someone seen to it?", "Có ai lo chuyện đó chưa?", "Yes, sir!", "Rồi, thưa ngài!"),
        ("Don't you trust us?", "Các ngươi không tin sao?", "We do.", "Có chứ."),
        ("Aren't you Charles?", "Cậu không phải Charles sao?", "Yes I am.", "Đúng vậy."),
        ("Same thing, isn't it?", "Cũng vậy thôi, phải không?", "Yes, it is.", "Đúng vậy."),
        ("It was a stupid thing to do.", "Thật ngu ngốc.", "It was.", "Đúng vậy."),
        ("I can't make it.", "Tôi không làm được.", "Yes you can.", "Có chứ."),
        ("I am not!", "Tôi không!", "You are.", "Có chứ."),
        ("You're hung up again.", "Cậu lại thế rồi.", "I am not!", "Không đâu!"),
        ("You sing all the time.", "Ngươi hát suốt.", "I do not.", "Không đâu."),
        ("Don't ever let go.", "Đừng buông tay.", "I won't.", "Không đâu."),
        ("Get into bed.", "Lên giường đi.", "I will.", "Được."),
        ("You're right, Joe.", "Anh đúng, Joe.", "Of course I am.", "Tất nhiên rồi."),
    ],
)
def test_cut_reply_is_answered_by_the_line_before(before, before_vi, reply, answer):
    assert is_short_reply(reply)
    assert short_answer(reply, before, before_vi) == answer


@pytest.mark.parametrize(
    ("before", "before_vi", "reply"),
    [
        ("Do you want tea or coffee?", "Anh uống trà hay cà phê?", "I do."),  # câu hỏi chọn
        ("Who did this?", "Ai làm việc này?", "I did."),  # hỏi ai
        ("How do you define it?", "Bạn định nghĩa thế nào?", "I don't."),
        ("She can't swim.", "Cô ấy không biết bơi.", "I can."),  # người khác: "Tôi thì được."
        ("I hope I helped you out.", "Mong là giúp được cậu.", "You did."),
        ("Did he call?", "Anh ấy gọi chưa?", "I have."),  # khác trợ động từ, khác người
        ("Have you met Tom?", "Bạn gặp Tom", "I have."),  # bản dịch không ra câu hỏi
        ("Don't you trust us?", "Các ngươi không tin sao?", "No."),
        ("Did you do it?", "Cậu làm à?", "No, I will."),
        ("You wouldn't.", "Anh sẽ không.", "I wouldn't."),
        ("", "", "I have."),
        ("Have you eaten?", "Con ăn chưa?", "I have a sword."),
        ("Have you eaten?", "Con ăn chưa?", "I have eaten."),
    ],
)
def test_unsure_replies_are_left_to_the_model(before, before_vi, reply):
    assert short_answer(reply, before, before_vi) is None


def test_exchange_pairs_lines_in_the_same_place():
    now = [0.0]
    talk = Exchange(clock=lambda: now[0])
    box, corner = Rect(400, 800, 600, 40), Rect(1500, 100, 200, 30)
    talk.note("Have you eaten?", "Con ăn chưa?", box)
    talk.note("Quest updated.", "Đã cập nhật nhiệm vụ.", corner)
    reply = Rect(650, 800, 80, 40)
    assert talk.before("I have.", reply) == ("Have you eaten?", "Con ăn chưa?")
    talk.note("I have.", "Rồi.", reply)
    talk.note("Good.", "Tốt.", box)
    # đọc lại câu cũ: vẫn ghép với câu hỏi cũ, không theo câu mới hơn
    assert talk.before("I have.", reply) == ("Have you eaten?", "Con ăn chưa?")
    now[0] = 60.0
    assert talk.before("I did.", reply) is None
    talk.clear()
    assert talk.before("I have.", reply) is None


def test_service_answers_without_calling_the_model(tmp_path):
    db = Database(tmp_path / "a.db")
    service = TranslationService(MockTranslator(), db)
    ctx = TranslationContext(source_lang="en")
    alone = Segment(1, 1, "I have.")
    first = service.translate([alone], ctx)[0].text  # chưa biết câu trước: để model dịch
    asked = ("Have you eaten?", "Con ăn chưa?")
    calls = service.stats["model_segments"]
    out = service.translate([Segment(1, 2, "I have.", before=asked)], ctx)
    assert [t.text for t in out] == ["Rồi."]  # không lấy bản đã lưu của câu đứng một mình
    assert service.stats["model_segments"] == calls
    assert service.translate([Segment(1, 3, "I have.")], ctx)[0].text == first


def test_reply_translated_in_context_is_not_reused_elsewhere(tmp_path):
    """Bản dịch "Không, tôi không viết." chỉ đúng khi câu trước hỏi về lá thư."""
    service = TranslationService(MockTranslator(), Database(tmp_path / "a.db"))
    letter = TranslationContext(source_lang="en", recent_lines=["Did you write it? => Cậu viết à?"])
    line = Segment(1, 1, "No, I didn't.")
    service.translate([line], letter)
    assert service.lookup([line], letter)[1] == [line]
    whole = Segment(2, 1, "No, I didn't see the captain there.")
    service.translate([whole], letter)
    assert service.lookup([whole], letter)[1] == []
