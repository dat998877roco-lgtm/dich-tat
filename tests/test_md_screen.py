"""Chữ màn đấu Master Duel."""

from __future__ import annotations

import pytest

from dichtat.app.md_screen import (
    safe_letters,
    same_terms,
    screen_dates,
    screen_line,
    translate_prompt,
)


@pytest.mark.parametrize(
    ("english", "vietnamese"),
    [
        ("Turn 3", "Lượt 3"),
        ("Main1 Phase", "Main Phase 1"),
        ("Going First", "Đi trước"),
        ("Face-Up\nDefense\nPosition", "Thế thủ\nngửa"),
        ("RANK UP!!", "LÊN HẠNG!!"),
        ("1 more Duels until ROOKIE Tier 1", "Còn 1 Duel nữa để lên ROOKIE Bậc 1"),
        ("29 Dec 11:00 - 04 Jan 10:59", "29/12 11:00 - 4/1 10:59"),
        ("Something else entirely", None),
    ],
)
def test_screen_line(english: str, vietnamese: str | None) -> None:
    assert screen_line(english) == vietnamese


def test_dates_need_a_time() -> None:
    assert screen_dates("01 Jan 08:00 - 01 Feb 05:59") == "1/1 08:00 - 1/2 05:59"
    assert screen_dates("Draw 2 May Queens") == "Draw 2 May Queens"


def test_known_prompt_keeps_tags_in_place() -> None:
    found = translate_prompt(
        "Select the <c>card(s)</c> to add from your <c>Deck</c> to your <c>hand</c>.",
        lambda masked: pytest.fail("câu có sẵn không cần model"),
    )
    assert found == "Chọn <c>lá bài</c> để thêm từ <c>Deck</c> của bạn lên <c>tay</c>."


def test_other_prompt_goes_whole_to_the_model() -> None:
    asked = []

    def model(masked: str) -> str:
        asked.append(masked)
        return "Anh có muốn gửi X1Z không?"

    found = translate_prompt("Do you want to send <color=#fff>card(s)</color>?", model)
    assert asked == ["Do you want to send X1Z?"]
    assert found == "Bạn có muốn gửi <color=#fff>lá bài</color> không?"


@pytest.mark.parametrize(
    "text",
    [
        "No tags here.",
        "<c>a <c>card</c></c>",
        "<c>Something unknown</c> happens.",
    ],
)
def test_prompt_gives_up(text: str) -> None:
    assert translate_prompt(text, lambda masked: masked) == ""


def test_prompt_gives_up_when_a_code_is_lost() -> None:
    assert translate_prompt("Pick a <c>card</c>.", lambda masked: "Chọn một lá.") == ""


@pytest.mark.parametrize(
    ("source", "said", "right"),
    [
        ("Edit your Deck.", "Sửa bộ bài của anh.", "Sửa Deck của bạn."),
        ("Send it to the GY.", "Gửi vào Nghĩa địa.", "Gửi vào Mộ."),
        ("Select card(s).", "Chọn Lá bài (s).", "Chọn Lá bài."),
        ("ROOKIE Tier 2", "TÂN BINH tầng 2", "ROOKIE Bậc 2"),
        ("He is here.", "Anh ấy ở đây.", "Anh ấy ở đây."),
        ("You can read English.", "Anh đọc được tiếng Anh.", "Bạn đọc được tiếng Anh."),
    ],
)
def test_same_terms(source: str, said: str, right: str) -> None:
    assert same_terms(source, said) == right


def test_card_name_in_quotes_stays() -> None:
    found = translate_prompt('"<c>Ash Blossom</c>" is <c>activated</c>.', lambda masked: masked)
    assert found == '"<c>Ash Blossom</c>" is <c>được kích hoạt</c>.'


def test_phrases_inside_a_longer_line_are_tidied():
    vi = 'Chỉ trong thời gian ngắn! Kiểm tra "S-Force" là tốt! 2 + 1 URS!'
    out = same_terms("For a limited time! Check out it as well! 2+1 URs!", vi)
    assert out == 'Chỉ trong thời gian ngắn! xem thêm "S-Force" nữa nhé! 2+1 UR!'.replace(
        "xem", "Xem"
    )


def test_guaranteed_urs_and_cut_ins_have_fixed_wording():
    assert screen_line("(2+1 URs guaranteed)") == "(Chắc chắn có 2+1 UR)"
    assert screen_line("Display monster Summon cut-ins.") == "Hiện cảnh Triệu hồi quái thú."


def test_guaranteed_urs_inside_a_longer_line():
    en = 'Happy New Year! "Mikanko" Bundle (2+1 URs guaranteed)'
    vi = 'Chúc mừng năm mới! Gói "Mikanko" (2+1 URs đảm bảo)'
    assert same_terms(en, vi) == 'Chúc mừng năm mới! Gói "Mikanko" (Chắc chắn có 2+1 UR)'


def test_tone_marks_are_placed_one_way():
    vi = "Tuỳ ý hoá giải, Xoá, HUỶ, Huỷ, quý giá, Quỷ, khuỷu, thoại, hoàn toàn, khoẻ, thuý, kỷ niệm"
    assert safe_letters(vi) == (
        "Tùy ý hóa giải, Xóa, HỦY, Hủy, quý giá, Quỉ, khuỉu, thoại, hoàn toàn, khỏe, thúy, kỉ niệm"
    )


@pytest.mark.parametrize(
    ("english", "vietnamese"),
    [
        ("CARD CASE", "HỘP BÀI"),
        ("Deck Slot", "Khe Deck"),
        ("12 Following", "Đang theo dõi 12"),
        ("Receiving Deadline 29 day(s) left", "Hạn nhận: còn 29 ngày"),
        ("Past 6 Ranks", "6 hạng gần nhất"),
        ("Purchased", "Đã mua"),
    ],
)
def test_labels_found_wrong_in_the_game(english, vietnamese):
    assert screen_line(english) == vietnamese


@pytest.mark.parametrize(
    ("source", "vi"),
    [
        ("Main1", "Main 1"),
        ("Main2", "Main 2"),
        ("Main Phase 1", "Main Phase 1"),
        ("Finisher Rank", "Hạng Finisher"),
        ("Aki has selected Going First", "Aki đã chọn đi trước"),
    ],
)
def test_duel_labels(source, vi):
    assert screen_line(source) == vi


def test_space_after_a_quoted_name_and_no_effect_in_unaffected():
    assert same_terms('"A" was selected.', '"A"đã được chọn.') == '"A" đã được chọn.'
    assert "bị ảnh hưởng" in same_terms("Unaffected by effects", "Không bị ảnh hưởng bởi")
