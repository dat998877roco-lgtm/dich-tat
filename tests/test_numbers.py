import pytest

from dichtat.context.numbers import fill_template, make_template, numbers, template_key


@pytest.mark.parametrize(
    ("source", "translation", "new", "expected"),
    [
        ("Gold 3,450", "Vàng 3.450", "Gold 12,800", "Vàng 12.800"),  # đổi dấu như model
        ("HP 120/150", "Máu 120/150", "HP 90/150", "Máu 90/150"),
        ("Time 00:45", "Thời gian 00:45", "Time 00:44", "Thời gian 00:44"),
        (
            "Draw 2 cards, then discard 1 card.",
            "Rút 2 lá, rồi bỏ 1 lá.",
            "Draw 3 cards, then discard 1 card.",
            "Rút 3 lá, rồi bỏ 1 lá.",
        ),
        ("Level 5 x2", "Cấp 5 x2", "Level 7 x3", "Cấp 7 x3"),
        (
            "Deal 300 damage to 2 monsters",
            "Gây 300 sát thương cho 2 quái",
            "Deal 500 damage to 1 monsters",
            "Gây 500 sát thương cho 1 quái",
        ),
    ],
)
def test_template_round_trip(source, translation, new, expected):
    assert template_key(source) == template_key(new)
    template = make_template(source, translation)
    assert template is not None
    assert fill_template(template, new) == expected


def test_template_needs_every_number_and_enough_letters():
    assert make_template("Chapter 12", "Chương mười hai") is None  # số bị viết thành chữ
    assert make_template("Get 5 gems", "Nhận 5 viên, thêm 3") is None  # số lạ trong bản dịch
    assert make_template("Pay 2 to win 2", "Trả 2") is None  # thiếu một con số
    assert make_template("No numbers", "Không có số") is None
    assert template_key("5/5") is None and template_key("x 12") is None
    assert template_key("Plain text") is None
    assert numbers("A 1,200.50 B 3:04") == ["1,200.50", "3:04"]


def test_fill_template_rejects_mismatch():
    template = make_template("Gold 10 Gems 2", "Vàng 10 Đá 2")
    assert template is not None
    assert fill_template(template, "Gold 7") is None
    assert fill_template("không có chỗ trống", "Gold 7") is None
