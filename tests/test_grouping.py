from dichtat.core.grouping import group_lines, join_lines
from dichtat.core.models import OcrLine, Rect


def line(text, x, y, w=200, h=20):
    return OcrLine(text, Rect(x, y, w, h))


def test_three_lines_become_one_block_in_reading_order():
    lines = [
        line("of the old kingdom.", 100, 148),
        line("Welcome, traveler,", 100, 100),
        line("to the ruins", 100, 124),
    ]
    blocks = group_lines(lines)
    assert len(blocks) == 1
    assert blocks[0].text == "Welcome, traveler, to the ruins of the old kingdom."
    assert blocks[0].rect == Rect(100, 100, 200, 68)


def test_far_apart_lines_are_separate_blocks_sorted_top_left():
    lines = [line("HP 100", 10, 400), line("Quest: Find the key", 10, 10), line("Menu", 500, 10)]
    blocks = group_lines(lines)
    assert [b.text for b in blocks] == ["Quest: Find the key", "Menu", "HP 100"]


def test_title_and_body_with_different_heights_are_split():
    lines = [line("CHAPTER ONE", 100, 100, h=60), line("It was a dark night.", 100, 170, h=20)]
    assert len(group_lines(lines)) == 2


def test_join_cjk_without_spaces_and_keep_line_end_hyphen():
    assert join_lines(["你好", "世界"]) == "你好世界"
    assert join_lines(["こんにちは", "世界"], lang="ja") == "こんにちは世界"
    assert join_lines(["real-", "time combat"]) == "real-time combat"
    assert join_lines(["a -", "b"]) == "a - b"
    assert join_lines(["  ", ""]) == ""


def test_empty_lines_ignored():
    assert group_lines([line("   ", 0, 0)]) == []
