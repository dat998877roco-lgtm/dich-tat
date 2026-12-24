import pytest

from dichtat.context.headings import cjk_number, heading_translation


@pytest.mark.parametrize(
    ("src", "vi"),
    [
        ("CHAPTER LIII.", "CHƯƠNG LIII."),
        ("CHAPTER XVI.", "CHƯƠNG XVI."),
        ("Chapter 12", "Chương 12"),
        ("Chapter Twenty-One", "Chương 21"),
        ("chapter iv", "chương iv"),
        ("Ch. 5", "Chương 5"),
        ("PART II", "PHẦN II"),
        ("Book 3:", "Quyển 3:"),
        ("Episode 7", "Tập 7"),
        ("PROLOGUE", "MỞ ĐẦU"),
        ("Epilogue.", "Kết."),
        ("THE END", "HẾT"),
        ("Table of Contents", "Mục lục"),
        ("第五十三章", "Chương 53"),
        ("第一百零五章", "Chương 105"),
        ("第3話", "Chương 3"),
        ("第十二回", "Hồi 12"),
        ("第５３章", "Chương 53"),
        ("제3장", "Chương 3"),
        ("15화", "Chương 15"),
    ],
)
def test_heading_rule(src, vi):
    assert heading_translation(src) == vi


@pytest.mark.parametrize(
    "src",
    [
        "Chapter 3: The Ball",  # có tên chương: để model dịch
        "Chapter Mix",  # không phải con số
        "Level 3",  # cấp nhân vật trong game, không phải màn
        "3장",  # 3 lá bài
        "2권",
        "Part Time",
        "Chapter 0",
        "Chapter 123456",
        "第章",
        "",
    ],
)
def test_not_a_heading(src):
    assert heading_translation(src) is None


def test_only_into_vietnamese():
    assert heading_translation("CHAPTER LIII.", "en") is None


def test_cjk_numbers():
    assert cjk_number("十") == 10
    assert cjk_number("十二") == 12
    assert cjk_number("二十") == 20
    assert cjk_number("五十三") == 53
    assert cjk_number("两百") == 200
    assert cjk_number("二〇二四") == 2024
    assert cjk_number("百二三") is None
    assert cjk_number("abc") is None
