"""Cụm danh từ trên lá bài ghép đúng trật tự quanh bộ dịch nhanh."""

from __future__ import annotations

import re

import pytest

from dichtat.app.card_phrases import translate_phrases


def _echo(text):
    return text


@pytest.mark.parametrize(
    ("source", "vi"),
    [
        ('1 face-up "Gusto" monster you control', '1 quái thú "Gusto" ngửa bạn điều khiển'),
        ("1 Level 4 or lower LIGHT Machine monster", "1 quái thú Machine hệ LIGHT Cấp 4 trở xuống"),
        ("all monsters your opponent controls", "Tất cả quái thú đối thủ điều khiển"),
        ('up to 2 "X" cards in your GY', 'Tối đa 2 lá bài "X" trong Mộ của bạn'),
        ("this card from your hand", "Lá bài này từ tay bạn"),
    ],
)
def test_noun_phrases(source, vi):
    assert translate_phrases(source, _echo) == vi


def test_lines_and_bullets_are_kept_and_codes_never_reach_the_model_output():
    text = "Activate 1 of these effects;\n● Destroy 1 monster.\n● Draw 1 card."
    out = translate_phrases(text, _echo)
    assert out.count("\n● ") == 2 and not re.search(r"X\d+Z", out)


def test_dropped_code_falls_back_without_showing_codes():
    asked = []

    def drop(text):
        asked.append(text)
        return re.sub(r"X\d+Z", "", text) if "X2Z" in text else text

    out = translate_phrases('Add 1 "A" card from your Deck to your hand.', drop)
    assert '"A"' in out and not re.search(r"X\d+Z", out)
    assert len(asked) == 2


def test_wording_after_the_model():
    said = {"Draw until you banish half.": "Vẽ cho đến khi cậu trục xuất nó."}
    assert translate_phrases("Draw until you banish half.", said.get) == (
        "Rút cho đến khi bạn loại khỏi trận nó."
    )
    assert translate_phrases("Draw until you banish half.", lambda t: "") == ""


def test_battle_positions_keep_vietnamese_order():
    done = translate_phrases("Change it to face-down Defense Position.", lambda s: s)
    assert done == "Change it to thế thủ úp."


def test_zones_spell_kinds_counts_and_token_stats():
    def same(text):
        return translate_phrases(text, lambda s: s)

    assert same("Move it to a Monster Zone.") == "Move it to a Ô Quái Thú."
    assert same("Add 1 Field Spell from your Deck.") == "Add 1 Phép Môi Trường từ Deck của bạn."
    assert same('If you have 3 or more "Batteryman" monsters.') == (
        'If you have từ 3 quái thú "Batteryman" trở lên.'
    )
    assert "(Fiend/DARK/Level 1/ATK 0/DEF 0)" in same(
        'Get 1 "Metal Fiend Token" (Fiend/DARK/Level 1/ATK 0/DEF 0) now.'
    )


def _echo(text: str) -> str:
    return text


@pytest.mark.parametrize(
    ("english", "vietnamese"),
    [
        ("banish cards from their field face-down until", "Loại úp lá bài khỏi sân của họ until"),
        ("If you control no cards,", "If bạn không điều khiển lá bài nào,"),
        (
            "Target 1 monster your opponent controls;",
            "Chọn 1 quái thú đối thủ điều khiển làm mục tiêu;",
        ),
        ("if you do", "Nếu làm vậy"),
        ("At resolution,", "Khi hiệu ứng được xử lý,"),
        ("Activate 1 of these effects;", "Kích hoạt 1 trong các hiệu ứng sau;"),
        ("1000 or less ATK", "ATK từ 1000 trở xuống"),
    ],
)
def test_verbs_and_set_phrases(english: str, vietnamese: str) -> None:
    assert translate_phrases(english, _echo) == vietnamese


@pytest.mark.parametrize(
    ("english", "vietnamese"),
    [
        (
            "banish 1 card from your hand and/or face-up from your field.",
            "Loại 1 lá bài khỏi tay và/hoặc sân (lá ngửa) của bạn.",
        ),
        ("banish a Link-4 or higher monster.", "Loại khỏi trận 1 quái thú Link-4 trở lên."),
        (
            "Your opponent must banish cards from their field face-down",
            "Đối thủ phải loại úp lá bài khỏi sân của họ",
        ),
        ("your Life Points are 2000 or less", "LP của bạn từ 2000 trở xuống"),
        ("was banished from the field", "Bị loại khỏi sân"),
        ("draw 1 card.", "Rút 1 lá bài."),
    ],
)
def test_real_card_lines(english: str, vietnamese: str) -> None:
    assert translate_phrases(english, _echo) == vietnamese


@pytest.mark.parametrize(
    ("english", "vietnamese"),
    [
        ("Shuffle that monster(s) into", "Xáo quái thú đó into"),
        ("your Main Phase 2", "Main Phase 2 của bạn"),
        ("Set that target", "Úp mục tiêu đó"),
        ("an Equip Card", "1 Bài Trang bị"),
        ("banish 1 card from their hand face-up.", "Loại ngửa 1 lá bài khỏi tay của họ."),
    ],
)
def test_more_real_card_lines(english: str, vietnamese: str) -> None:
    assert translate_phrases(english, _echo) == vietnamese


def test_effect_of_a_monster_is_not_an_effect_on_a_monster():
    def same(text):
        return translate_phrases(text, lambda s: s)

    assert same("If it activates a monster effect:") == "If it activates 1 hiệu ứng quái thú:"
    both = same("If it activates a Spell/Trap Card, or monster effect:")
    assert both == "If it activates 1 Phép/Bẫy, or hiệu ứng quái thú:"
    assert same("It is destroyed by card effects.") == "It is destroyed bởi hiệu ứng lá bài."


@pytest.mark.parametrize(
    ("source", "phrase"),
    [
        ("Tribute 1 monster this card points to now", "1 quái thú mà lá bài này chỉ tới"),
        (
            "Tribute any number of your monsters this card points to now",
            "số lượng tuỳ ý quái thú của bạn mà lá bài này chỉ tới",
        ),
        ("summon it to your zone that target points to now", "ô của bạn mà mục tiêu đó chỉ tới"),
        (
            "took damage by battle or an opponent's card effect this turn now",
            "do giao chiến hoặc hiệu ứng lá bài của đối thủ trong lượt này",
        ),
    ],
)
def test_link_arrows_and_damage_causes_stay_in_one_piece(source, phrase):
    assert phrase in translate_phrases(source, lambda masked: masked)


@pytest.mark.parametrize(
    ("source", "phrase"),
    [
        ("Must first be Fusion Summoned now", "Trước tiên phải được Triệu hồi Fusion"),
        ("Must be Ritual Summoned now", "Phải được Triệu hồi Ritual"),
        ("a monster(s) would be Special Summoned now", "1 quái thú sẽ được Triệu hồi đặc biệt"),
        ("x; negate that effect now", "vô hiệu hiệu ứng đó"),
        ("This card's original Rank is now", "Rank gốc của lá bài này"),
        ("one from either GY now", "từ Mộ của một trong hai bên"),
        ("This effect's activation and effect cannot be negated now", "kích hoạt và hiệu ứng này"),
        ("Take 1000 damage now", "Chịu 1000 sát thương"),
        ("in the Spell & Trap Zone now", "Ô Phép & Bẫy"),
        ("If this Set card is now", "lá bài úp này"),
        ("activate it the turn it was Set now", "ngay trong lượt nó được úp"),
        ("Summon 1 declared Normal Monster now", "1 quái thú Normal đã khai báo"),
        ("effects of Special Summoned monsters now", "uái thú được Triệu hồi đặc biệt"),
    ],
)
def test_sentences_found_wrong_in_the_game(source, phrase):
    assert phrase in translate_phrases(source, lambda masked: masked)


def _same(text):
    return translate_phrases(text, lambda line: line)


@pytest.mark.parametrize(
    ("english", "vietnamese"),
    [
        ("1 Level 3 or lower Fiend Tuner", "1 Tuner Fiend Cấp 3 trở xuống"),
        ("1 Link-3 or lower Cyberse Link Monster", "1 quái thú Cyberse Link-3 trở xuống"),
        (
            "1 Level 7 or lower Fish, Sea Serpent, or Aqua monster",
            "1 quái thú Fish, Sea Serpent hoặc Aqua Cấp 7 trở xuống",
        ),
        (
            "Target 1 Level 7 or Rank 7 monster you control;",
            "Chọn 1 quái thú Cấp 7 hoặc Rank 7 bạn điều khiển làm mục tiêu;",
        ),
        ("1 EARTH or WIND monster", "1 quái thú hệ EARTH hoặc WIND"),
        ("1 face-up non-Link Monster", "1 quái thú không phải Link ngửa"),
        ("3 or more Kaiju Counters", "Từ 3 Kaiju Counter trở lên"),
        ("1 Spell Counter", "1 Spell Counter"),
        ("1 Set Spell/Trap", "1 Phép/Bẫy úp"),
        (
            "Target up to 3 of your banished Normal Monsters;",
            "Chọn tối đa 3 quái thú Normal bị loại của bạn làm mục tiêu;",
        ),
        ("target 1 of them;", "Chọn 1 trong số đó làm mục tiêu;"),
        ("During your opponent's turn", "Trong lượt của đối thủ"),
        ("Remove 1 card from play", "Loại khỏi trận 1 lá bài"),
        ("in either GY", "Trong Mộ của một trong hai bên"),
        ("You cannot conduct your Battle Phase", "Bạn không thể tiến hành Battle Phase"),
    ],
)
def test_faults_from_1500_random_cards(english, vietnamese):
    assert _same(english) == vietnamese


def test_mixed_kinds_are_left_to_the_model():
    assert "Fusion or DARK" in _same("1 Fusion or DARK monster")
    assert "Fusion or DARK" in _same("Target 1 Fusion or DARK monster;")


def test_quoted_effects_are_translated_but_names_are_kept():
    text = 'it becomes "Your opponent discards 1 card", except "There Can Be Only One"'
    seen = []
    out = translate_phrases(text, lambda line: seen.append(line) or line)
    assert any("discards" in line and "becomes" not in line for line in seen)
    assert '"There Can Be Only One"' in out
    assert "1 lá bài" in out
    assert "Q1" not in out


@pytest.mark.parametrize(
    ("english", "vietnamese"),
    [
        (
            "all your opponent's Attack Position monsters",
            "Tất cả quái thú ở thế công của đối thủ",
        ),
        ("2 other cards from your hand and/or field", "2 lá bài khác từ tay và/hoặc sân của bạn"),
        ("1 card from your hand or GY", "1 lá bài từ tay hoặc Mộ của bạn"),
        ("twice each, this turn", "Mỗi quái thú hai lần trong lượt này"),
        ("● DARK & EARTH", "● DARK & EARTH"),
        ('3 "Noble" and/or "Arms" cards', '3 lá bài "Noble" và/hoặc "Arms"'),
        ('1 "Aa", "Bb", or "Cc"', '1 "Aa", "Bb" hoặc "Cc"'),
        ("3 Warrior and/or DARK monsters", "3 quái thú Warrior và/hoặc hệ DARK"),
        ("2 EARTH and/or Dragon-Type monsters", "2 quái thú hệ EARTH và/hoặc Dragon"),
        ("2 LIGHT and/or DARK monsters", "2 quái thú hệ LIGHT và/hoặc DARK"),
        ('linked "Codebreaker" monsters', 'Quái thú "Codebreaker" đang Link'),
        ("on the field or in either GY", "Trên sân hoặc trong Mộ của một trong hai bên"),
    ],
)
def test_faults_seen_in_the_game_on_2_january(english, vietnamese):
    assert _same(english) == vietnamese


def test_word_repeated_at_a_phrase_border_is_dropped():
    out = translate_phrases("return that card to the hand", lambda s: s.replace("return", "trả về"))
    assert "về về" not in out


@pytest.mark.parametrize(
    ("source", "vi"),
    [
        (
            "unaffected by your opponent's activated effects",
            "Không bị ảnh hưởng bởi hiệu ứng đối thủ kích hoạt",
        ),
        (
            "unaffected by other monsters' effects",
            "Không bị ảnh hưởng bởi hiệu ứng của quái thú khác",
        ),
        ("your opponent's Main Phase", "Main Phase của đối thủ"),
        ("1 Level/Rank 2 monster in your hand", "1 quái thú Cấp/Rank 2 trên tay bạn"),
        (
            "1 monster in the GYs and/or face-up banishment",
            "1 quái thú trong Mộ và/hoặc vùng bị loại (lá ngửa)",
        ),
        (
            "1 face-up monster your opponent controls this card points to",
            "1 quái thú ngửa đối thủ điều khiển mà lá bài này chỉ tới",
        ),
        (
            "The next battle or effect damage you take this turn",
            "Sát thương chiến đấu hoặc hiệu ứng tiếp theo bạn phải chịu trong lượt này",
        ),
        (
            "Your opponent takes any battle damage you would have taken",
            "Đối thủ chịu mọi sát thương chiến đấu mà đáng lẽ bạn phải chịu",
        ),
        ("1 non-Continuous Trap", "1 Bẫy không phải Duy trì"),
        ("by a card effect", "Bởi hiệu ứng lá bài"),
    ],
)
def test_phrases_seen_in_a_duel(source, vi):
    assert translate_phrases(source, _echo) == vi


@pytest.mark.parametrize(
    "source",
    [
        "Neither player takes any battle damage",
        "neither player takes battle damage",
        "neither player take any effect damage",
        "neither player takes damage",
        "neither player can",
        "takes no battle damage",
    ],
)
def test_no_damage_never_becomes_all_damage(source):
    done = translate_phrases(source, lambda text: text.replace("Neither", "").replace("no ", ""))
    assert "không" in done.lower() and "mọi" not in done


@pytest.mark.parametrize(
    ("source", "vi"),
    [
        ('1 "World Legacy - "World Crown""', '1 "World Legacy - "World Crown""'),
        (
            '1 "A" monster from your hand or face-up field',
            '1 quái thú "A" từ tay hoặc từ các lá ngửa trên sân của bạn',
        ),
        ("make up to 2 attacks on monsters", "Tấn công quái thú tối đa 2 lần"),
        ("make a second attack", "Tấn công thêm lần thứ hai"),
        ("during each Battle Phase this turn", "Trong mỗi Battle Phase của lượt này"),
        ("in response to this card's activation", "Để đáp lại việc kích hoạt lá bài này"),
        ("gains this effect", "Nhận hiệu ứng này"),
        ("(max. 9)", "(tối đa 9)"),
        ("[ Pendulum Effect ]", "[ Hiệu ứng Pendulum ]"),
    ],
)
def test_phrases_from_the_second_card_sweep(source, vi):
    assert translate_phrases(source, _echo) == vi


def test_wording_from_the_second_card_sweep():
    said = {
        "Its original power, also it stays until the end of turn.": (
            "Sức mạnh ban đầu của nó, cũng ở lại cho đến khi kết thúc lượt này."
        )
    }
    assert translate_phrases(next(iter(said)), said.get) == (
        "Sức mạnh gốc của nó, đồng thời ở lại cho đến hết lượt này."
    )


@pytest.mark.parametrize(
    ("source", "said", "vi"),
    [
        # "by 1" là thêm hay bớt 1, không phải còn 1.
        ("increase its Level by 2.", "Tăng mức của nó lên 2.", "Tăng Cấp của nó thêm 2."),
        ("reduce its Level by 1.", "Giảm mức của nó xuống 1.", "Giảm Cấp của nó đi 1."),
        ("reduce its Level by 1.", "Giảm mức của nó bằng 1.", "Giảm Cấp của nó đi 1."),
        (
            "Increase its ATK by 500 and reduce its DEF by 400.",
            "Tăng ATK của nó lên 500 và giảm DEF của nó thêm 400.",
            "Tăng ATK của nó thêm 500 và giảm DEF của nó đi 400.",
        ),
        (
            "increase or decrease its Level by 1.",
            "Tăng hoặc giảm Cấp của nó bằng 1.",
            "Tăng hoặc giảm Cấp của nó đi 1.",
        ),
        (
            "increase its Level by up to 3.",
            "Tăng mức của nó lên đến 3.",
            "Tăng Cấp của nó thêm tối đa 3.",
        ),
        (
            "its Level is reduced by 1.",
            "Mức của nó được giảm xuống 1.",
            "Cấp của nó được giảm đi 1.",
        ),
        ("take control of it.", "Hãy kiểm soát nó.", "Hãy giành quyền điều khiển nó."),
        # Không có "by": giữ nguyên "xuống 1", "lên 2".
        ("its Level is reduced to 1.", "Cấp của nó giảm xuống 1.", "Cấp của nó giảm xuống 1."),
        # Đầu câu viết hoa không được thành "cho cho đến".
        (
            "until the end of this turn, it stays.",
            "Cho đến khi kết thúc lượt này, nó ở lại.",
            "Cho đến hết lượt này, nó ở lại.",
        ),
        ("stays until the End Phase.", "Ở lại cho đến khi End Phase.", "Ở lại cho đến End Phase."),
        (
            "a Normal Summon/Set happens.",
            "Triệu hồi thường / Đặt xảy ra.",
            "Triệu hồi thường/úp xảy ra.",
        ),
    ],
)
def test_wording_from_the_third_card_sweep(source, said, vi):
    assert translate_phrases(source, lambda _: said) == vi


@pytest.mark.parametrize(
    ("source", "vi"),
    [
        ("1+ non-Tuner WIND monsters", "1+ quái thú non-Tuner hệ WIND"),
        (
            "by your opponent's card effects",
            "Bởi hiệu ứng lá bài của đối thủ",
        ),
        ("a Normal Summoned/Set monster", "1 quái thú được Triệu hồi thường/úp"),
        (
            "the turn this card was Pendulum Summoned",
            "Trong lượt lá bài này được Triệu hồi Pendulum",
        ),
        ("that Type and Attribute", "Loại và Thuộc tính đó"),
        ("Synchro Material", "Nguyên liệu Synchro"),
        ("only your opponent controls", "Chỉ có đối thủ điều khiển"),
        ("only you control", "Chỉ có bạn điều khiển"),
        (
            "negate that opponent's monster's effects",
            "Vô hiệu hiệu ứng của quái thú đó của đối thủ",
        ),
        ("negate that opponent's effect", "Vô hiệu hiệu ứng đó của đối thủ"),
        (
            "negate the targeted card's effects",
            "Vô hiệu hiệu ứng của lá bài được chọn làm mục tiêu",
        ),
        ("your battling monster", "Quái thú đang chiến đấu của bạn"),
        ("any battle damage your opponent takes", "Mọi sát thương chiến đấu đối thủ phải chịu"),
        ("the first damage you take", "Sát thương đầu tiên bạn phải chịu"),
        ("your opponent takes effect damage", "Đối thủ chịu sát thương hiệu ứng"),
        ("your opponent takes no battle damage", "Đối thủ không chịu sát thương chiến đấu"),
    ],
)
def test_phrases_from_the_third_card_sweep(source, vi):
    assert translate_phrases(source, _echo) == vi


def test_bare_plural_in_brackets_does_not_crash():
    assert translate_phrases("banish monster(s) now", _echo) == "Loại khỏi trận quái thú now"


def test_battles_keeps_its_preposition():
    said = {"If X1Z battles X2Z:": "Nếu X1Z chiến X2Z đấu:"}
    source = "If this card battles a LIGHT monster:"
    assert translate_phrases(source, said.get) == (
        "Nếu lá bài này chiến đấu với 1 quái thú hệ LIGHT:"
    )


def test_half_english_answer_is_not_kept():
    # Model chép lại tiếng Anh thì chữ "không" mất theo: dịch lại nguyên câu.
    source = "Destroy a LIGHT monster, and it cannot return."
    answers = {
        "Destroy X1Z, and it cannot return.": "Phá huỷ X1Z and it can trở lại.",
        source: "Phá huỷ 1 quái thú LIGHT và nó không thể trở lại.",
    }
    assert "không" in translate_phrases(source, answers.get)


@pytest.mark.parametrize(
    ("source", "vi"),
    [
        ("an opponent's Level 5 or higher monster", "Quái thú Cấp 5 trở lên của đối thủ"),
        ("that opponent's monster", "Quái thú đó của đối thủ"),
        ("an opponent's monster", "an opponent's monster"),
        ("your opponent's Spell effects", "Hiệu ứng Phép của đối thủ"),
        ("to its owner's hand", "Về tay chủ sở hữu"),
        ("attack twice", "Tấn công hai lần"),
        ("attack your opponent directly", "Tấn công trực tiếp đối thủ"),
        ("on either field", "Trên một trong hai sân"),
        ("to either field", "Lên một trong hai sân"),
        ("in its owner's Monster Zone", "Trong Ô Quái Thú của chủ sở hữu"),
        ('by a "A" monster\'s effect', 'Bởi hiệu ứng của 1 quái thú "A"'),
    ],
)
def test_opponent_cards_stay_in_one_piece(source, vi):
    assert translate_phrases(source, _echo) == vi


def test_cannot_be_targeted_stays_passive():
    said = "Không thể nhắm mục tiêu bởi hiệu ứng."
    assert translate_phrases("Cannot be targeted by effects.", lambda _: said) == (
        "Không thể bị nhắm mục tiêu bởi hiệu ứng."
    )
