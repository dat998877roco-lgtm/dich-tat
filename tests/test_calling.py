"""Xưng hô theo tiếng gọi có sẵn trong câu."""

import pytest

from dichtat.context.calling import as_child, find_call, fix_called, from_child


@pytest.mark.parametrize(
    ("source", "you", "me"),
    [
        ("Dad, what are you doing?", "bố", "con"),
        ("Hey, Mom, can we talk?", "mẹ", "con"),
        ("I didn't do it, uncle.", "chú", "cháu"),
        ("お兄ちゃん、助けて！", "anh", "em"),
        ("ごめんね、お姉ちゃん。", "chị", "em"),
        ("「先輩、逃げて！」", "tiền bối", "em"),
        ("ユキ：お兄ちゃん、起きて！", "anh", "em"),
        ("오빠, 나 잊었어?", "anh", "em"),
        ("오빠 나 이거 봤어", "anh", "em"),
        ("미안해요 언니", "chị", "em"),
        ("师父，请您教我剑法！", "sư phụ", "con"),
        ("快走啊，哥！", "anh", "em"),
    ],
)
def test_finds_who_is_called(source: str, you: str, me: str) -> None:
    call = find_call(source)
    assert call is not None
    assert (call.you, call.me) == (you, me)
    assert source[call.start : call.end] == call.word


@pytest.mark.parametrize(
    "source",
    [
        "My dad is a doctor.",
        "Father: Come here.",
        "Dad told me to go.",
        "Mom, Dad, I'm home!",
        "お兄ちゃんは学校に行きました。",
        "姉さんの作った料理が一番好きだ。",
        "오빠 친구가 왔어요",
        "우리 오빠",
        "형사가 왔다",
        "哥哥的房间很大。",
        "娘子军连",
        '"Dad," he said, "I am leaving."',
        "Settings",
        "",
    ],
)
def test_talking_about_someone_is_not_a_call(source: str) -> None:
    assert find_call(source) is None


@pytest.mark.parametrize(
    ("source", "text", "fixed"),
    [
        ("Dad... I can't...", "Bố... Tôi không thể...", "Bố... Con không thể..."),
        ("I'm sorry, Father.", "Tôi xin lỗi, thưa Cha.", "Con xin lỗi, thưa Cha."),
        ("お兄ちゃん、助けて！", "anh trai, cứu tôi với!", "anh trai, cứu em với!"),
        ("哥，你忘了我吗？", "Ca, ngươi quên ta rồi sao?", "Anh ơi, anh quên em rồi sao?"),
        ("爸，我不想走。", "Ba, ta không muốn đi, ngươi hiểu không?", None),
        ("师兄，我来帮你。", "Sư huynh, để ta giúp ngươi.", "Sư huynh, để ta giúp huynh."),
        ("아직 모르겠어요, 과장님", "Tôi... Tôi chưa biết, sếp.", "Em... Em chưa biết, sếp."),
        # không có tiếng gọi: để nguyên
        ("I'm sorry.", "Tôi xin lỗi.", "Tôi xin lỗi."),
        ("你忘了我吗？", "Ngươi quên ta rồi sao?", "Ngươi quên ta rồi sao?"),
        # "chúng tôi", "chúng ta" không phải một mình người nói
        ("Mom, we are home!", "Mẹ, chúng tôi về rồi!", "Mẹ, chúng tôi về rồi!"),
        ("大哥，我们走吧。", "Đại ca, chúng ta đi thôi.", "Anh ơi, chúng ta đi thôi."),
        # câu trước tiếng gọi ở cuối có thể là của người kia
        (
            "I'm touched. You're welcome, Dad.",
            "Tôi rất xúc động. Không có gì, bố.",
            "Tôi rất xúc động. Không có gì, bố.",
        ),
    ],
)
def test_neutral_words_become_the_right_role(source: str, text: str, fixed: str | None) -> None:
    fixed = fixed or "Ba, con không muốn đi, ba hiểu không?"
    assert fix_called(source, text) == fixed
    assert fix_called(source, fixed) == fixed  # sửa lại lần nữa thì không đổi


def test_draft_goes_through_a_child_talking_to_a_father() -> None:
    assert as_child("お兄ちゃん、助けて！") == "お父さん、助けて！"
    assert from_child("お兄ちゃん、助けて！", "Bố, cứu con!") == "Anh ơi, cứu em!"
    assert as_child("미안해, 누나.") == "미안해, 아빠."
    assert from_child("미안해, 누나.", "Con xin lỗi bố.") == "Em xin lỗi chị."


def test_draft_is_left_alone_when_the_swap_is_unsafe() -> None:
    assert as_child("お母さん、助けて！") is None  # model tự dịch đúng
    assert as_child("お兄ちゃん、父さんはどこ？") is None  # câu đã nhắc tới bố
    assert as_child("助けて！") is None
    assert from_child("お兄ちゃん、これ見て！", "Hãy xem cái này!") is None
    assert from_child("お兄ちゃん、いる？", "Bố mẹ có nhà không?") is None


def test_classifier_con_is_not_the_speaker() -> None:
    got = from_child("오빠, 내가 만든 새 봤어?", "Bố, bố có thấy con chim con đã làm không?")
    assert got == "Anh ơi, anh có thấy con chim em đã làm không?"
