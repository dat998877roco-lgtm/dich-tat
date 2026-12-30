"""Bản dịch nháp hiểu từ trong game theo nghĩa của game, không sửa câu đời thường."""

import pytest

from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.firefox_mt import FirefoxDraftTranslator
from dichtat.engines.translate.game_sense import (
    clear_english,
    clear_source,
    fix_all,
    fix_vietnamese,
)


# Vế giữa là bản dịch thật của model Firefox (đo 31/12/2026).
@pytest.mark.parametrize(
    ("english", "draft", "right"),
    [
        (
            "Do you want to quit without saving?",
            "Bạn có muốn nghỉ việc mà không tiết kiệm?",
            "Bạn có muốn thoát mà không lưu?",
        ),
        ("Save & Quit", "Tiết kiệm & bỏ", "Lưu & bỏ"),
        ("The boss drops rare loot.", "Ông chủ thả chiến lợi phẩm.", "Trùm thả chiến lợi phẩm."),
        (
            "Attack the opponent's life points directly.",
            "Tấn công trực tiếp điểm cuộc sống của đối phương.",
            "Tấn công trực tiếp điểm sinh mệnh của đối phương.",
        ),
        (
            "Discard one card from your hand.",
            "Loại bỏ một thẻ từ bàn tay của bạn.",
            "Loại bỏ một lá bài từ trên tay bạn.",
        ),
        ("Reload your magazine.", "Nạp lại tạp chí của bạn.", "Nạp lại băng đạn của bạn."),
        (
            "That chest is a mimic!",
            "Cái ngực đó là một sự bắt chước!",
            "Rương đó là một sự bắt chước!",
        ),
        ("Leg Splash Damage", "Chân Splash Thiệt Hại", "Chân Splash Sát Thương"),
        ("Deals 5 magic damage.", "Giao dịch thiệt hại ma thuật 5.", "Gây sát thương ma thuật 5."),
        ("Gold per turn", "Vàng mỗi lần lượt", "Vàng mỗi lượt"),
        ("QUEST ACCEPTED", "QUEST CHẤP NHẬN", "NHIỆM VỤ CHẤP NHẬN"),
        (
            "Increase critical hit rate by 10%.",
            "Tăng tỷ lệ trúng đầu 10%.",
            "Tăng tỷ lệ chí mạng 10%.",
        ),
    ],
)
def test_game_words_get_their_game_meaning(english, draft, right):
    assert fix_vietnamese(english, draft) == right


@pytest.mark.parametrize(
    ("english", "vietnamese"),
    [
        ("Save money on your power bill.", "Tiết kiệm tiền hóa đơn điện."),
        (
            "I'll save all my small change to buy a new game.",
            "Tôi sẽ tiết kiệm tiền lẻ để mua game.",
        ),
        ("The last thing he saved was the dog.", "Thứ cuối cùng anh ấy cứu là con chó."),
        ("My boss told me about the last quest.", "Ông chủ của tôi kể về nhiệm vụ cuối."),
        ("The storm did 50 million damage.", "Cơn bão gây thiệt hại 50 triệu."),
        ("He opened his shirt, his chest was bare.", "Anh mở áo, ngực anh để trần."),
        ("I read an article about guns in a magazine.", "Tôi đọc bài về súng trong tạp chí."),
        ("Hold the key to success.", "Giữ chìa khóa thành công."),
        ("Pay with your bank card.", "Trả bằng thẻ ngân hàng."),
        ("Break the seal on the envelope.", "Phá con dấu trên phong bì."),
        ("Public health is 30% better.", "Sức khỏe cộng đồng tốt hơn 30%."),
        ("The next wave hit the boat.", "Con sóng tiếp theo đánh vào thuyền."),
    ],
)
def test_ordinary_sentences_stay(english, vietnamese):
    assert clear_english(english) == english
    assert fix_vietnamese(english, vietnamese) == vietnamese


def test_source_word_decides_when_english_is_vague():
    vi = "Anh muốn cứu không?"
    assert fix_vietnamese("Do you want to save him?", vi, "彼を救いたい？") == vi
    assert fix_vietnamese("Auto-save", "Tự động tiết kiệm", "자동 저장 중") == "Tự động lưu"
    boss = "Đánh bại ông chủ!"
    assert fix_vietnamese("Defeat the boss!", boss, "ボスを倒せ！") == "Đánh bại trùm!"
    saves = "30 pha cứu thua."
    assert fix_vietnamese("30 saves.", saves, "３０セーブをあげた。") == saves


def test_words_with_two_meanings_are_replaced_before_translating():
    assert clear_source("パーティーがいっぱいです。", "ja") == "チームは満員です。"
    assert clear_source("誕生日パーティーに行く。", "ja") == "誕生日パーティーに行く。"
    assert clear_source("手札を1枚捨てる。", "ja") == "手札からカードを1枚捨てる。"
    assert clear_source("파티원을 초대하세요.", "ko") == "팀원을 초대하세요."
    assert clear_source("생일 파티가 즐거웠어.", "ko") == "생일 파티가 즐거웠어."
    assert clear_source("상패를 2장 받았다.", "ko") == "상패를 2장 받았다."
    assert clear_source("セーブ", "zh") == "セーブ"
    assert clear_english("Clear the stage to win.") == "Complete the level to win."
    assert clear_english("Your party is full.") == "Your team is full."
    assert clear_english("Join the party?") == "Join the party?"
    assert clear_english("The skills are in cool time.") == "The skills are on cooldown."


def test_fix_all_keeps_order_and_empty_lines():
    assert fix_all(["Save", "", "Gold per turn"], ["Tiết kiệm", "", "Vàng mỗi lần lượt"]) == [
        "Lưu",
        "",
        "Vàng mỗi lượt",
    ]


class _Model:
    def __init__(self, table):
        self.table, self.seen = table, []

    def translate(self, texts):
        self.seen += texts
        return [self.table.get(t, t) for t in texts]


# Vòng 79: vế giữa là bản dịch thật của model Firefox.
@pytest.mark.parametrize(
    ("english", "source", "draft", "right"),
    [
        (
            "Increases evasion rate by 10%.",
            "",
            "Tăng tỷ lệ trốn tránh thêm 10%.",
            "Tăng tỷ lệ né tránh thêm 10%.",
        ),
        ("Your inventory is full.", "", "Hàng tồn kho của cô đã đầy.", "Túi đồ của cô đã đầy."),
        (
            "Enemies spawn near the core.",
            "",
            "Kẻ thù sinh sản gần lõi.",
            "Kẻ thù xuất hiện gần lõi.",
        ),
        (
            "I don't have enough MPs.",
            "MPが足りません。",
            "Tôi không có đủ nghị sĩ.",
            "Tôi không có đủ MP.",
        ),
        (
            "The damage increases.",
            "ダメージが上昇する。",
            "Thiệt hại tăng lên.",
            "Sát thương tăng lên.",
        ),
        (
            "This item can be bought.",
            "このアイテムは店で購入できる。",
            "Mặt hàng này có thể được mua.",
            "Vật phẩm này có thể được mua.",
        ),
        ("Defeat the raid boss.", "레이드 보스를 처치하세요.", "Đánh bại sếp.", "Đánh bại trùm."),
    ],
)
def test_terms_from_real_drafts(english, source, draft, right):
    assert fix_vietnamese(english, draft, source) == right


# Câu phụ đề, câu Tatoeba mà bản luật đầu tiên đã sửa nhầm khi đo.
@pytest.mark.parametrize(
    ("english", "source", "draft"),
    [
        ("Good morning, boss.", "좋은 아침입니다, 보스", "Chào buổi sáng, sếp."),
        ("Who's the boss?", "보스가 누구냐?", "Ai là ông chủ?"),
        ("The damaged region of Wasior", "피해를 입은 와시오르 지역", "khu vực Wasior bị hư hỏng"),
        ("Tax evasion is a crime.", "", "Trốn thuế là tội phạm."),
        ("Salmon spawn in the river.", "", "Cá hồi sinh sản trên sông."),
        ("The store checks its inventory.", "", "Cửa hàng kiểm kê hàng tồn kho."),
        ("Several MPs resigned.", "数人の議員が辞めた。", "Nhiều nghị sĩ từ chức."),
        (
            "The storm damaged crops.",
            "台風で作物がダメージを受けた。",
            "Bão gây thiệt hại mùa màng.",
        ),
    ],
)
def test_ordinary_sentences_stay_with_new_terms(english, source, draft):
    assert clear_english(english, source) == english
    assert fix_vietnamese(english, draft, source) == draft


def test_middle_step_words_are_put_right_by_the_source():
    ko = "이 아이템은 거래할 수 없습니다."
    assert clear_english("This system cannot be traded.", ko) == "This item cannot be traded."
    assert clear_english("This system is old.", "이 시스템은 오래됐다.") == "This system is old."
    ja = "実績を解除しました。"
    assert clear_english("Performance removed.", ja) == "Achievement unlocked."
    assert clear_english("You cleared the stage!") == "You completed the level!"  # "completeed"
    assert clear_english("I was absent from the party.") == "I was absent from the party."
    assert clear_source("안도감을 느낄 거야.", "ko") == "안도감을 느낄 거야."  # không phải 도감


def test_draft_translator_uses_the_game_meaning(tmp_path):
    draft = FirefoxDraftTranslator(tmp_path / "vi", download=False, source="ja")
    pivot = _Model({"チームは満員です。": "The party is full.", "セーブしますか？": "Save it?"})
    final = _Model({"The team is full.": "Đội đã đầy.", "Save it?": "Cứu nó?"})
    draft.load_pivot = lambda: pivot
    draft.load = lambda: final
    out = draft.translate(
        [Segment(1, 1, "パーティーがいっぱいです。"), Segment(2, 1, "セーブしますか？")],
        TranslationContext(source_lang="ja"),
    )
    assert out == {1: "Đội đã đầy.", 2: "Lưu nó?"}
    assert pivot.seen[0] == "チームは満員です。"
    assert "The team is full." in final.seen
