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


def test_merge_row_fragments_joins_wide_spaced_line():
    from dichtat.core.grouping import merge_row_fragments

    # Notepad, font đều nét: OCR cắt "Hello there, traveler." làm hai mẩu cùng hàng
    a = OcrLine("Hello there,", Rect(10, 10, 130, 20))
    b = OcrLine("traveler .", Rect(160, 11, 100, 20))
    far = OcrLine("HP 100", Rect(400, 10, 60, 20))  # cột khác, cách xa: giữ riêng
    below = OcrLine("Quest accepted", Rect(10, 40, 150, 20))
    out = merge_row_fragments([b, far, below, a])
    texts = sorted(ln.text for ln in out)
    assert texts == ["HP 100", "Hello there, traveler.", "Quest accepted"]
    merged = next(ln for ln in out if ln.text.startswith("Hello"))
    assert merged.rect == Rect(10, 10, 250, 21)
    blocks = group_lines([b, a, below])
    assert blocks[0].text == "Hello there, traveler. Quest accepted"


def test_tidy_punctuation():
    from dichtat.core.grouping import tidy_punctuation

    assert tidy_punctuation("traveler . Next , please !") == "traveler. Next, please!"
    assert tidy_punctuation("Wait ... what ?") == "Wait... what?"
    assert tidy_punctuation("x 1.5 and 10 : 30") == "x 1.5 and 10 : 30"  # số giữ nguyên
    assert tidy_punctuation(".start") == ".start"


def _page(rows, x=100, y=100, h=20, pitch=26):
    """Trang truyện kiểu web: dòng sát nhau, không chừa khoảng trống giữa các đoạn.
    rows: (chữ, lề trái thêm, bề rộng)."""
    return [line(text, x + dx, y + i * pitch, w=w, h=h) for i, (text, dx, w) in enumerate(rows)]


def test_reading_page_splits_paragraphs_without_gaps():
    """Laptop 24/12: trang truyện gom cả chục dòng thoại vào một khối, Ollama dịch 10-17 giây.
    Chế độ đọc trang tách theo thụt đầu dòng và dòng cuối đoạn ngắn; kiểu game giữ nguyên."""
    rows = [
        ("It is a truth universally acknowledged, that a single man in", 0, 600),
        ("possession of a good fortune, must be in want of a wife.", 0, 560),
        ("“My dear Mr. Bennet,” said his lady to him one day, “have", 30, 570),
        ("you heard that Netherfield Park is let at last?”", 0, 430),
        ("Mr. Bennet replied that he had not.", 30, 330),
        ("“But it is,” returned she; “for Mrs. Long has just been here,", 30, 570),
        ("and she told me all about it.”", 0, 280),
    ]
    reading = group_lines(_page(rows), reading=True)
    assert [b.text for b in reading] == [
        "It is a truth universally acknowledged, that a single man in possession of a good"
        " fortune, must be in want of a wife.",
        "“My dear Mr. Bennet,” said his lady to him one day, “have you heard that Netherfield"
        " Park is let at last?”",
        "Mr. Bennet replied that he had not.",
        "“But it is,” returned she; “for Mrs. Long has just been here, and she told me all"
        " about it.”",
    ]
    assert len(group_lines(_page(rows))) == 1  # game, hộp thoại: không đổi


def test_reading_page_keeps_wrapped_sentence_and_cuts_long_blocks():
    """Dòng ngắn giữa câu (lề phải không thẳng) vẫn chung đoạn; đoạn dài tách ở cuối câu sau
    4 dòng, câu không dứt thì cắt hẳn ở 10 dòng."""
    ragged = [
        ("The rain had not stopped for", 0, 400),
        ("three days and the road was gone.", 0, 600),
    ]
    assert len(group_lines(_page(ragged), reading=True)) == 1
    long_par = [(f"Line {i} of a long paragraph goes on.", 0, 600) for i in range(6)]
    assert [len(b.lines) for b in group_lines(_page(long_par), reading=True)] == [4, 2]
    run_on = [(f"words and more words {i}", 0, 600) for i in range(12)]
    assert [len(b.lines) for b in group_lines(_page(run_on), reading=True)] == [10, 2]
    cjk = [("他说：", 0, 120), ("「我们明天走。」", 0, 300), ("她点了点头。", 40, 180)]
    assert [b.text for b in group_lines(_page(cjk), reading=True, lang="zh")] == [
        "他说：",
        "「我们明天走。」",
        "她点了点头。",
    ]


def test_vertical_columns_read_right_to_left_and_skip_furigana():
    """Truyện tranh Nhật: cột phải đọc trước. Trước đây "早く学校に行こう" thành "行こう学校に早く"
    (gộp theo hàng nối các cột từ trái sang). Phiên âm nhỏ (furigana) không tính là lời thoại."""
    cols = [
        line("行こう", 100, 50, w=30, h=90),
        line("学校に", 140, 50, w=30, h=90),
        line("早く", 180, 50, w=30, h=60),
        line("がっこう", 172, 60, w=12, h=50),  # furigana bên phải cột 学校に
    ]
    blocks = group_lines(cols, lang="ja")
    assert [b.text for b in blocks] == ["早く学校に行こう"]
    other = [line("明日も", 400, 50, w=30, h=90), line("来るよ", 360, 50, w=30, h=90)]
    split = group_lines(cols + other, lang="ja")  # hai bong bóng cách xa: hai khối
    assert sorted(b.text for b in split) == ["早く学校に行こう", "明日も来るよ"]
    broken = [
        line("今のうちに", 100, 50, w=30, h=150),
        line("進みましょう。", 100, 205, w=30, h=170),
    ]
    assert [b.text for b in group_lines(broken, lang="ja")] == ["今のうちに進みましょう。"]
    # chữ ngang tiếng Nhật trong game không bị coi là cột dọc
    assert [b.text for b in group_lines([line("こんにちは", 10, 10, w=200, h=24)])] == [
        "こんにちは"
    ]


def test_reading_page_keeps_centered_speech_bubble_together():
    """Truyện tranh trên web (webtoon): lời thoại canh giữa, sau dấu chấm dòng nào cũng như thụt
    vào hoặc ngắn hơn; trước đây bị tách vụn thành từng câu."""
    rows = [("Wait for me!", 200), ("I can't run as fast as", 300), ("you do. Really.", 220)]
    lines = [line(text, 500 - w // 2, 100 + i * 24, w=w, h=18) for i, (text, w) in enumerate(rows)]
    blocks = group_lines(lines, reading=True)
    assert [b.text for b in blocks] == ["Wait for me! I can't run as fast as you do. Really."]
