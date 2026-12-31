"""Tiếng gọi trong bản nháp Hàn, Nhật đi qua tiếng Anh: đúng vai, không đụng chỗ khác."""

import pytest

from dichtat.context.calling import find_call, fix_called
from dichtat.engines.translate.pivot_calls import clear_calls, plain_calls


@pytest.mark.parametrize(
    ("lang", "source", "english", "better"),
    [
        ("ko", "여보, 괜찮아?", "Honey, are you okay?", "Babe, are you okay?"),
        ("ko", "괜찮아, 여보.", "It's okay, honey.", "It's okay, babe."),
        ("ko", "- 얘야, 이리 와", "- Honey, come here.", "- Sweetie, come here."),
        ("ko", "사장님, 잠시만요", "Mr. President, wait.", "Chief, wait."),
        ("ko", "회장님, 접니다", "Sir, it's me.", "Chairman, it's me."),
        ("ko", "대장, 생각해봐요", "Captain, think.", "Commander, think."),
        ("ja", "弟よ、ついて来い", "My brother, follow me.", "Little brother, follow me."),
        ("ja", "社長、お電話です", "Mr. President, phone.", "Chief, phone."),
    ],
)
def test_call_gets_the_word_the_second_model_reads_right(lang, source, english, better):
    assert clear_calls(source, english, lang) == better


@pytest.mark.parametrize(
    ("lang", "source", "english"),
    [
        ("ko", "꿀 좀 사 와", "Buy some honey, please."),  # không có tiếng gọi
        ("ko", "여보세요?", "Honey, hello?"),  # "a lô"
        ("ko", "여보, 꿀이 필요해", "I need honey for the tea."),  # mật ong giữa câu
        ("ko", "여보, 얘야 봐", "Honey, honey, look."),  # hai người được gọi
        ("ko", "아가씨, 안녕", "Baby, hello."),  # "cô ơi", không phải trẻ con
        ("ko", "비상대장님께", "Captain, here."),
        ("zh", "老婆，过来", "Honey, come here."),
    ],
)
def test_other_text_is_left_alone(lang, source, english):
    assert clear_calls(source, english, lang) == english


def test_words_without_an_english_match_are_put_right_afterwards():
    assert plain_calls("주인님, 가시죠", "Sư phụ, đi thôi.", "ko") == "Chủ nhân, đi thôi."
    assert plain_calls("대위, 차례요", "Thuyền trưởng, đến lượt anh.", "ko").startswith("Đại úy,")
    assert plain_calls("사부님, 가시죠", "Sư phụ, đi thôi.", "ko") == "Sư phụ, đi thôi."


@pytest.mark.parametrize(
    ("source", "raw", "shown"),
    [
        ("I'm proud of you, son.", "Tôi tự hào về bạn, con trai.", "Ta tự hào về con, con trai."),
        ("儿子，我有话要跟你说。", "Con trai, ta có lời muốn nói với ngươi.",
         "Con trai, ta có lời muốn nói với con."),
        ("师妹，我来救你了。", "Sư muội, ta tới cứu ngươi đây.", "Sư muội, ta tới cứu muội đây."),
        ("동생아, 내가 지켜줄게", "Em trai, tôi sẽ bảo vệ bạn.", "Em trai, tôi sẽ bảo vệ em."),
    ],
)  # fmt: skip
def test_elder_calling_a_younger_one(source, raw, shown):
    assert fix_called(source, raw) == shown


@pytest.mark.parametrize(
    "source", ["My son is ten.", "Son of a gun!", "他的儿子，很聪明吗", "아들은 어디 있어?"]
)
def test_talking_about_a_child_is_not_a_call(source):
    assert find_call(source) is None
