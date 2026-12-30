"""Furigana (kana nhỏ trên chữ Hán) không được thành ô dịch riêng."""

from dichtat.core.furigana import split_furigana
from dichtat.core.grouping import group_lines
from dichtat.core.models import OcrLine, Rect


def _line(text: str, x: int, y: int, w: int, h: int) -> OcrLine:
    return OcrLine(text, Rect(x, y, w, h), lang="ja")


# Khung đo trên ảnh thoại hai dòng, chữ 32 px, furigana 16 px.
SPEECH = [
    _line("せいび", 146, 118, 45, 18),
    _line("しゅうふく", 330, 119, 90, 18),
    _line("タイル整備および道路を修復する。", 36, 135, 497, 33),
    _line("水を電気分解して、水素とオゾンに変換します。略奪された", 38, 70, 828, 30),
    _line("でんきぶんかい", 121, 55, 95, 17),
    _line("みす", 38, 56, 30, 16),
]


def test_readings_are_not_translated_but_are_covered():
    (block,) = group_lines(SPEECH, lang="ja", ink=lambda ln: None)
    assert block.text == (
        "水を電気分解して、水素とオゾンに変換します。略奪されたタイル整備および道路を修復する。"
    )
    assert block.rect.y == 55
    # Khung từng dòng không đổi: cỡ chữ bản dịch đo trên đó.
    assert [ln.rect.h for ln in block.lines] == [30, 33]


def test_wide_leading_left_for_readings_does_not_split_the_sentence():
    lines = [
        _line("フランスはこのような特別案を提示する。新し", 40, 68, 669, 34),
        _line("せんもんか", 107, 118, 80, 19),
        _line("い都市で専門家を自動で割り当て。", 40, 135, 493, 34),
    ]
    assert len(group_lines(lines, lang="ja", ink=lambda ln: None)) == 1
    assert len(group_lines([lines[0], lines[2]], lang="ja", ink=lambda ln: None)) == 2


def test_misread_small_kana_still_count():
    main = _line("宗教のアイコンと名前を設定してください。", 2, 60, 565, 29)
    kept, readings = split_furigana([_line("しゅう0", 2, 47, 50, 14), main])
    assert kept == [main]
    assert readings == [(Rect(2, 47, 50, 14), main.rect)]


def test_a_tall_box_counts_beside_a_sure_reading():
    main = _line("多角形の建設禁止区域の設定。", 40, 530, 376, 30)
    tall = _line("けんせつきんしくいき", 146, 510, 166, 24)
    sure = _line("せってい", 344, 514, 65, 18)
    assert split_furigana([tall, main])[0] == [tall, main]
    assert split_furigana([tall, sure, main])[0] == [main]


def test_text_that_is_not_a_reading_stays():
    main = _line("今日はいい天気ですね。", 40, 60, 330, 30)
    others = [
        _line("さくら", 40, 34, 78, 26),  # tên người nói, cao gần bằng lời
        _line("さくら", 40, 20, 50, 18),  # nhỏ nhưng không chạm dòng dưới
        _line("ですね", 290, 46, 50, 17),  # không nằm trên chữ Hán
        _line("ボス", 40, 46, 40, 17),  # katakana: có thể là tên
        _line("天気", 140, 46, 40, 17),
        _line("つよさ", 400, 46, 40, 17),  # ngoài bề ngang của dòng dưới
    ]
    for other in others:
        assert split_furigana([other, main])[0] == [other, main], other
    # Dòng dưới toàn kana.
    kana = _line("いいてんきですね。", 40, 60, 330, 30)
    small = _line("さくら", 40, 46, 50, 17)
    assert split_furigana([small, kana])[0] == [small, kana]
