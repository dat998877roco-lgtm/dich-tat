"""Phụ đề Nhật, Hàn không dấu câu: nhận chỗ hết câu bằng đuôi câu."""

import pytest

from dichtat.core.rolling import CaptionStream, tokens
from dichtat.core.spoken_ends import japanese_ends, korean_ends


def _ja(text):
    words = tokens(text)
    return "".join(w + m for w, m in zip(words, japanese_ends(words), strict=True))


def _ko(text):
    words = text.split()
    return " ".join(w + m for w, m in zip(words, korean_ends(words), strict=True))


@pytest.mark.parametrize(
    ("said", "marked"),
    [
        ("会議を始めますまず確認しましょう次は", "会議を始めます。まず確認しましょう。次は"),
        ("いつ出ますか来月の頭です", "いつ出ますか？来月の頭です"),
        ("寒いですね明日も寒いですよ", "寒いですね。明日も寒いですよ"),
        (
            "嫌いではありませんなぜなら面倒だからですそれでも",
            "嫌いではありません。なぜなら面倒だからです。それでも",
        ),
        ("行きますけど大丈夫", "行きますけど、大丈夫"),
        ("そうですから行きます", "そうですから、行きます"),
        ("始めますと言いました次に", "始めますと言いました。次に"),
    ],
)
def test_japanese_sentence_endings(said, marked):
    assert _ja(said) == marked


@pytest.mark.parametrize(
    ("said", "marked"),
    [
        (
            "회의를 시작하겠습니다 먼저 확인해 볼까요 네",
            "회의를 시작하겠습니다. 먼저 확인해 볼까요? 네",
        ),
        ("언제 합니까 내일 해요", "언제 합니까? 내일 해요."),
        ("비가 오니까 우산이 필요 없어요", "비가 오니까, 우산이 필요 없어요."),
        ("저보다 바다 가 좋아요", "저보다 바다 가 좋아요."),
    ],
)
def test_korean_sentence_endings(said, marked):
    assert _ko(said) == marked


def test_japanese_captions_are_cut_at_the_endings():
    said = tokens(
        "私たちは技術を使っています技術が好きなわけではありませんなぜなら面倒だからですそれでも使う理由があります"
    )
    stream, seen = CaptionStream(japanese_ends), []
    for t, n in enumerate(range(4, len(said) + 4, 4)):
        rows = ["".join(said[i : i + 18]) for i in range(0, min(n, len(said)), 18)][-2:]
        rows[-1] = rows[-1][: (min(n, len(said)) - 1) % 18 + 1]
        stream.feed(rows, float(t))
        if unit := stream.unit(float(t)):
            seen.append(unit.text)
    assert "私たちは技術を使っています。" in seen
    assert "技術が好きなわけではありません。" in seen


def test_long_japanese_without_endings_is_not_cut_inside_a_word():
    said = tokens(
        "世界中のウィルス感染を追跡する研究所のシステムに接続して毎日たくさんのマルウェアを見つける仕事の話"
    )
    stream, seen = CaptionStream(japanese_ends), []
    for t, n in enumerate(range(18, len(said) + 18, 18)):
        rows = ["".join(said[i : i + 18]) for i in range(0, min(n, len(said)), 18)][-2:]
        stream.feed(rows, float(t))
        if unit := stream.unit(float(t)):
            seen.append(unit)
    done = [u.text for u in seen if not u.partial]
    assert done and all("\u3041" <= text[-1] <= "\u3096" for text in done)
