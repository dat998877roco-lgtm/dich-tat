"""Gom dòng theo cách dàn trang (core/page_layout.py). Khung chữ sát nét như Windows OCR trả về."""

from __future__ import annotations

from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect
from dichtat.core.page_layout import LeadingMemory

H = 16  # chiều cao chữ


def _lines(rows: list[tuple[str, int]], step: int, x: int = 100, y: int = 100) -> list[OcrLine]:
    """rows: (chữ, khoảng trống thêm phía trên). Bề ngang tính theo số chữ, 9 px một chữ."""
    out = []
    for text, extra in rows:
        y += extra
        out.append(OcrLine(text, Rect(x, y, 9 * len(text), H)))
        y += step
    return out


NOVEL = [
    ("The rain had not stopped for three days and the", 0),
    ("road to the village was gone, so the old man sat", 0),
    ("by the window and counted the boats that came in", 0),
    ("from the sea.", 0),
    ("Nobody knew what he was waiting for, and nobody", 20),
    ("asked him, because the last one who did had been", 0),
    ("told a story that took all night.", 0),
]


def _texts(lines: list[OcrLine], **kw) -> list[str]:  # noqa: ANN003
    return [b.text for b in group_lines(lines, reading=True, **kw)]


def test_loosely_set_page_keeps_paragraphs_whole():
    """Giãn dòng gấp đôi: khoảng trống giữa hai dòng bằng 1,25 lần chiều cao chữ, mức chung 0,8
    xé mỗi dòng thành một khối và câu bị dịch từng mẩu."""
    blocks = _texts(_lines(NOVEL, step=36))
    assert len(blocks) == 2
    assert blocks[0].endswith("from the sea.")
    assert blocks[1].startswith("Nobody knew")


def test_game_mode_is_not_changed():
    assert len(group_lines(_lines(NOVEL, step=36))) == 7


def test_leading_is_remembered_for_the_strip_revealed_by_scrolling():
    """Cuộn trang chỉ đọc dải mới lộ ra: hai dòng không đủ để tự đo độ giãn."""
    strip = _lines(NOVEL[:2], step=36)
    assert len(_texts(strip)) == 2
    memory = LeadingMemory()
    _texts(_lines(NOVEL, step=36), leading=memory)
    assert len(_texts(strip, leading=memory)) == 1


def test_title_and_byline_do_not_stick_to_the_text_below():
    title = OcrLine("Harbour Lights", Rect(100, 100, 190, 25))
    byline = OcrLine("By Anna Reed, May 3", Rect(100, 131, 130, 13))
    text = _lines([(t, 0) for t, _ in NOVEL[:4]], step=22, y=150)
    assert [b.split()[0] for b in _texts([title, byline, *text])] == ["Harbour", "By", "The"]


def test_table_of_contents_stays_a_list():
    items = ["The Village", "A Boat From the North", "Storm", "What the Fisherman Said to Her"]
    items += ["Letters", "The Long Way Home"]
    assert _texts(_lines([(t, 0) for t in items], step=24)) == items


def test_lines_beside_a_picture_are_not_cut():
    """Chữ chạy cạnh ảnh dừng trước mép cột vì cột ở đó hẹp, không phải vì hết đoạn."""
    beside = [
        ("He opened the door and saw that", 0),
        ("Mary was standing in the rain,", 0),
        ("Peter behind her with the lamp,", 0),
        ("and neither of them said a word.", 0),
    ]
    blocks = _texts(_lines([*beside, *NOVEL[:4]], step=24))
    assert blocks[0].startswith("He opened") and blocks[0].endswith("said a word.")


def test_japanese_page_with_wide_leading():
    rows = [
        ("雨は三日のあいだ降りつづき村へ行く道はもう", 0),
        ("どこにも見えなかったので老人は窓のそばに座", 0),
        ("って海から帰ってくる船を数えていた。", 0),
        ("誰も何を待っているのか知らなかったし聞こう", 24),
        ("ともしなかった。", 0),
    ]
    y, lines = 100, []
    for text, extra in rows:
        y += extra
        lines.append(OcrLine(text, Rect(80, y, 18 * len(text), 17)))
        y += 36
    assert [len(b.lines) for b in group_lines(lines, reading=True, lang="ja")] == [3, 2]


def test_line_cut_by_the_screen_edge_does_not_join_the_paragraph_above():
    """Trang cuộn: dòng cuối màn hình chỉ thấy nửa trên, khung thấp nên bước dòng tính theo tâm
    ngắn lại và đoạn mới bị nối vào đoạn trên (web_sim 25/12, đoạn cách nhau 1,5 bước dòng)."""
    rows = [
        *NOVEL[:2],
        ("by the window and counted all the boats at sea.", 0),  # hết đoạn, chạy hết dòng
        ("Nobody knew what he was waiting for, and nobody", 9),  # bước 35 = 1,35 lần bước dòng
    ]
    lines = _lines(rows, step=26)
    assert len(_texts(lines)) == 2
    last = lines[-1]
    lines[-1] = OcrLine(last.text, Rect(last.rect.x, last.rect.y, last.rect.w, 9))
    assert len(_texts(lines)) == 2


def test_chapter_heading_stands_alone_between_caption_and_chapter_text():
    """Laptop 25/12, sách Gutenberg: chú thích ảnh canh giữa "He rode a black horse." dính vào
    "CHAPTER III." canh giữa ngay dưới (bước dòng còn trong độ giãn nhớ được của trang), và tiêu đề
    dính vào đoạn đầu chương. Tiêu đề chương luôn đứng riêng."""
    from dichtat.core.page_layout import LeadingMemory

    body = _lines(NOVEL, step=36)
    y = body[-1].rect.y + 56
    caption = OcrLine("He rode a black horse.", Rect(316 - 99, y, 198, H))
    for gap, start in ((30, 102), (40, 102)):
        heading = OcrLine("CHAPTER III.", Rect(316 - 54, y + H + gap, 108, H))
        chapter = _lines(
            [
                ("It was late when the riders came over the hill", 0),
                ("and the dogs began to bark at the gate again.", 0),
            ],
            step=36,
            y=y + start,
        )
        memory = LeadingMemory()
        _texts(body, leading=memory)
        assert _texts([caption, heading, *chapter], leading=memory) == [
            "He rode a black horse.",
            "CHAPTER III.",
            "It was late when the riders came over the hill and the dogs began to bark at the "
            "gate again.",
        ], gap
    # Dòng nguồn ảnh trong ngoặc vuông ngay dưới chú thích: hai khối
    credit = OcrLine("[Copyright 1894 by George Allen.]", Rect(316 - 148, y + H + 14, 297, H))
    memory = LeadingMemory()
    _texts(body, leading=memory)
    assert _texts([caption, credit], leading=memory) == [
        "He rode a black horse.",
        "[Copyright 1894 by George Allen.]",
    ]
