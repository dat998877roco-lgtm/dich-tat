"""Nhật ký hội thoại: tên bên trái, lời bên phải; mỗi lời một đoạn. Hàng nút dưới lời hướng dẫn."""

from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect
from dichtat.core.page_layout import text_units

H = 20


def _line(text, x, y):
    return OcrLine(text, Rect(x, y, round(text_units(text) * H), H))


def _texts(lines, lang="en"):
    return [b.text for b in group_lines(lines, lang=lang, ink=lambda ln: (240, 240, 240))]


def test_each_speech_is_its_own_block():
    lines = [
        _line("Mira", 60, 40),
        _line("You should not have come here alone.", 210, 40),
        _line("Old Tom", 60, 68),
        _line("I had no choice. The bridge was gone by the time", 210, 68),
        _line("we reached the river.", 210, 96),
        _line("???", 60, 124),
        _line("Quiet!", 210, 124),
    ]
    assert sorted(_texts(lines)) == sorted(
        [
            "Mira",
            "You should not have come here alone.",
            "Old Tom",
            "I had no choice. The bridge was gone by the time we reached the river.",
            "???",
            "Quiet!",
        ]
    )


def test_name_almost_touching_the_speech_column():
    lines = [
        _line("船长", 60, 40),
        _line("起锚，天亮就走。", 170, 40),
        _line("老水手汤姆", 60, 68),  # chỉ cách cột lời nửa chữ
        _line("可是船长，暴风雨还没过去。", 170, 68),
        _line("船长", 60, 96),
        _line("我说了，天亮就走。", 170, 96),
    ]
    got = _texts(lines, "zh")
    assert got.count("船长") == 2
    assert {"老水手汤姆", "可是船长，暴风雨还没过去。", "我说了，天亮就走。"} <= set(got)


def test_name_and_value_table_is_not_a_dialogue():
    lines = [
        _line("Text speed", 60, 40),
        _line("Fast", 180, 40),
        _line("Subtitles", 60, 68),
        _line("On", 180, 68),
    ]
    assert _texts(lines) == ["Text speed Fast", "Subtitles On"]


def test_one_row_is_not_enough():
    # Chữ ở lề trái chỉ có một hàng: có thể là đồng hồ, số trang cạnh một câu hai dòng.
    lines = [
        _line("Chapter", 60, 40),
        _line("When the war ended nobody", 210, 40),
        _line("came back to the village.", 210, 68),
    ]
    assert "When the war ended nobody came back to the village." in _texts(lines)


def test_button_row_below_a_tutorial_text():
    lines = [
        _line("Press the dodge button just before an attack", 60, 40),
        _line("lands to slow down time", 60, 68),
        _line("Back", 60, 98),
        _line("Next", 360, 98),
    ]
    assert _texts(lines) == [
        "Press the dodge button just before an attack lands to slow down time",
        "Back",
        "Next",
    ]


def test_last_line_next_to_unrelated_text_stays_in_the_sentence():
    lines = [
        _line("Press the dodge button just before an attack", 60, 40),
        _line("lands to slow down time.", 60, 68),
        _line("120 gold", 900, 68),  # HUD ở góc khác, cùng hàng
    ]
    assert "Press the dodge button just before an attack lands to slow down time." in _texts(lines)


def test_paragraphs_of_a_letter():
    lines = [
        _line("The harvest was poor this year, but we", 60, 40),
        _line("managed to save enough grain.", 60, 68),
        _line("If the war ends soon, please come home", 60, 96),
        _line("before the snow blocks the pass.", 60, 124),
    ]
    lines[1] = OcrLine("managed to save it.", Rect(60, 68, 190, H))
    assert len(_texts(lines)) == 2
