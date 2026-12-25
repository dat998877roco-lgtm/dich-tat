"""Danh sách gạch đầu dòng, bảng kỹ năng "Cooldown: 12s", tên món dưới các ô cạnh nhau."""

from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect
from dichtat.core.page_layout import text_units

H = 20


def _line(text, x, y, w=None):
    return OcrLine(text, Rect(x, y, w or round(text_units(text) * H), H))


def _texts(lines, lang="en"):
    return [b.text for b in group_lines(lines, lang=lang, ink=lambda ln: (240, 240, 240))]


def test_each_bullet_is_its_own_block():
    lines = [
        _line("Version 2.4 Update", 60, 30),
        _line("• Added a new dungeon beneath the capital with three", 60, 62),
        _line("difficulty levels.", 80, 90),
        _line("• Lowered the price of all mounts.", 60, 118),
        _line("• Improved loading times", 60, 146),
    ]
    assert _texts(lines) == [
        "Version 2.4 Update",
        "• Added a new dungeon beneath the capital with three difficulty levels.",
        "• Lowered the price of all mounts.",
        "• Improved loading times",
    ]


def test_bullet_missed_by_ocr_still_opens_an_item():
    lines = [
        _line("· 在王都地下新增了一座拥有三种难度的地下城。", 60, 30),
        _line("修复了箭矢会穿过盾牌的问题。", 80, 58),
        _line("降低了城市集市中所有坐骑的价格。", 80, 86),
    ]
    assert len(_texts(lines, "zh")) == 3


def test_numbered_steps_are_split_only_when_they_count_up():
    steps = [_line("1. Open the map and pick a town", 60, 30), _line("2. Talk to the", 60, 58)]
    assert len(_texts([*steps, _line("guard at the gate", 60, 86)])) == 2
    prose = [_line("He was born in the year of", 60, 30), _line("12. That was long ago", 60, 58)]
    assert len(_texts(prose)) == 1


def test_a_dash_in_the_middle_of_a_sentence_does_not_split():
    lines = [_line("I waited for you all night", 60, 30), _line("- and you never came.", 60, 58)]
    assert len(_texts(lines)) == 1


def test_centred_two_speaker_subtitle_stays_whole():
    lines = [_line("- Where have you been all this time?", 60, 30), _line("- Outside.", 200, 58)]
    assert len(_texts(lines)) == 1


def test_value_line_with_a_colon_is_not_part_of_the_description():
    lines = [
        _line("冷却时间：12秒", 60, 30),
        _line("消耗法力：40", 60, 58),
        _line("召唤燃烧的陨石，对范围内所有敌人造成伤害，", 60, 86),
        _line("并使其减速三秒。", 60, 114),
    ]
    assert _texts(lines, "zh") == [
        "冷却时间：12秒",
        "消耗法力：40",
        "召唤燃烧的陨石，对范围内所有敌人造成伤害，并使其减速三秒。",
    ]


def test_names_under_neighbouring_cells_stay_apart():
    names = [_line("Iron Sword", 90, 40, 100), _line("Healing Potion", 210, 40, 130)]
    prices = [_line("1,200", 115, 68, 50), _line("45", 265, 68, 20)]
    texts = _texts(names + prices)
    assert not any("Sword" in t and "Potion" in t for t in texts)
    # Không có giá: ba tên cách đều tâm cũng đủ.
    names.append(_line("Oak Shield", 350, 40, 100))
    three = [names[0], _line("Fire Scroll", 215, 40, 110), names[2]]
    assert sorted(_texts(three)) == ["Fire Scroll", "Iron Sword", "Oak Shield"]


def test_one_sentence_cut_into_pieces_is_still_joined():
    pieces = [_line("Hello there,", 60, 40, 120), _line("traveler.", 200, 40, 90)]
    assert _texts(pieces) == ["Hello there, traveler."]


def test_mail_columns_are_not_taken_for_cells():
    from dichtat.core.columns import grid_cells

    rows = [
        _line(t, x, y, 100)
        for y, row in ((40, ("Mira", "The raid", "2h ago")), (70, ("Tom", "Thanks", "1d ago")))
        for x, t in zip((60, 180, 300), row, strict=True)
    ]
    assert grid_cells(rows) == set()


def test_mail_list_keeps_sender_subject_and_date_apart():
    lines = []
    for y, sender, date, subject in (
        (40, "军需官", "5分钟前", "你订的货已经到了"),
        (100, "活动", "8小时前", "冬季庆典奖励"),
    ):
        lines += [
            _line(sender, 60, y),
            _line(date, 400, y),
            _line(subject, 60, y + 28),
        ]
    assert _texts(lines, "zh") == [
        "军需官",
        "5分钟前",
        "你订的货已经到了",
        "活动",
        "8小时前",
        "冬季庆典奖励",
    ]


def test_long_mail_subject_still_wraps():
    lines = [_line("Lena", 60, 40), _line("2d ago", 500, 40), _line("Can you lend me", 60, 68)]
    lines += [_line("a horse?", 60, 96), _line("Tom", 60, 136), _line("3d ago", 500, 136)]
    assert "Can you lend me a horse?" in _texts(lines)


def test_one_clock_does_not_make_a_mail_list():
    from dichtat.core.columns import dated_rows

    assert dated_rows([_line("Whispering Forest", 60, 40), _line("21:05", 500, 40)]) == set()


def test_a_clock_time_does_not_split_a_sentence():
    lines = [_line("I was on the phone", 60, 30), _line("around 9:30 with my wife.", 60, 58)]
    assert len(_texts(lines)) == 1
    assert len(_texts([_line("The clock says", 60, 30), _line("exactly 4:02", 60, 58)])) == 1
