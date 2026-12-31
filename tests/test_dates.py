"""Niên hiệu Nhật, năm Dân Quốc, dòng chỉ có ngày tháng (engines/translate/dates.py)."""

import pytest

from dichtat.engines.translate.dates import _ERAS, date_line, plain_years, western_years


@pytest.mark.parametrize(
    ("text", "right"),
    [
        ("昭和60年に生まれました。", "1985年に生まれました。"),
        ("昭和６０年に生まれました。", "1985年に生まれました。"),
        ("令和元年5月1日", "2019年5月1日"),
        ("昭和二十年八月十五日", "1945年八月十五日"),
        ("昭和二〇年", "1945年"),
        ("平成三十一年四月", "2019年四月"),
        ("天正十年、本能寺。", "1582年、本能寺。"),
        ("平成20年度（2008年）の終業式", "2008年度の終業式"),
        ("昭和30年代の東京", "1955年から1964年の東京"),
        ("平成32年まで", "2020年まで"),
    ],
)
def test_japanese_era_year(text, right):
    assert western_years(text, "ja") == right


@pytest.mark.parametrize(
    "text",
    [
        "昭和の歌",
        "明治時代の建物です。",
        "昭和10年は西暦1935年です。",
        "慶応3年生",
        "明治5年間",
        "昭和99年",
        "文化祭は年に一度",
        "1985年",
    ],
)
def test_text_without_an_era_year_is_left_alone(text):
    assert western_years(text, "ja") == text


def test_other_languages():
    assert western_years("民国三十四年的冬天", "zh") == "1945年的冬天"
    assert western_years("民國113年", "zh-tw") == "2024年"
    assert western_years("二〇二四年五月一日", "zh") == "2024年五月一日"
    assert western_years("民国年间", "zh") == "民国年间"
    assert western_years("단기 4278년", "ko") == "1945년"
    assert western_years("昭和60年", "en") == "昭和60年"


def test_eras_are_in_order():
    starts = list(_ERAS.values())
    assert starts == sorted(starts)


@pytest.mark.parametrize(
    ("text", "lang", "said"),
    [
        ("December 24th", "en", "Ngày 24 tháng 12"),
        ("the 3rd of March", "en", "Ngày 3 tháng 3"),
        ("15 August, 1945", "en", "Ngày 15 tháng 8 năm 1945"),
        ("Sept 11", "en", "Ngày 11 tháng 9"),
        ("2085 AD", "en", "Năm 2085"),
        ("300 BC", "en", "Năm 300 trước Công nguyên"),
        ("4월 1일", "ko", "Ngày 1 tháng 4"),
        ("1985년", "ko", "Năm 1985"),
        ("昭和二十年八月十五日", "ja", "Ngày 15 tháng 8 năm 1945"),
        ("十二月二十四日", "ja", "Ngày 24 tháng 12"),
    ],
)
def test_line_with_only_a_date(text, lang, said):
    assert date_line(text, lang) == said


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("May 32", "en"),
        ("May 2005", "en"),
        ("March", "en"),
        ("1998", "en"),
        ("12 decisions", "en"),
        ("mayday 5", "en"),
        ("13月1日", "ja"),
        ("4월", "ko"),
        ("Level 5", "en"),
        ("", "en"),
    ],
)
def test_not_a_date(text, lang):
    assert date_line(text, lang) is None


def test_year_is_not_a_decade():
    assert plain_years("1867s in Kyoto", "1867年の京都") == "1867 in Kyoto"
    assert plain_years("1970s music", "1970년대 음악") == "1970s music"
