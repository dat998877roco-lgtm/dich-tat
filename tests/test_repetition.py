import pytest

from dichtat.context.repetition import collapse_repeats, longest_run, trim_repetition


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Tôi không biết, tôi không biết, tôi không biết, tôi không biết, tôi không biết.",
            "Tôi không biết.",
        ),
        ("Thank you. Thank you. Thank you. Thank you. Thank you.", "Thank you."),
        ("I said no, no, no, no, no, no! Then left.\nOK", "I said no! Then left.\nOK"),
        ("Dòng một\nhaha haha haha haha haha\nDòng ba", "Dòng một\nhaha\nDòng ba"),
        (
            "ありがとうございます。ありがとうございます。ありがとうございます。ありがとうございます。",
            "ありがとうございます。",
        ),
    ],
)
def test_collapse_repeats_keeps_one_and_the_real_ending(text, expected):
    assert collapse_repeats(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Run, run, run!",  # nhấn mạnh 3 lần là lời thật
        "Đi thôi!\nNhanh lên, nhanh lên, nhanh lên!",
        "Get to the bridge before the guards arrive!",
        "",
        "   ",
        "a b a b c a b",
    ],
)
def test_collapse_repeats_leaves_normal_text_untouched(text):
    assert collapse_repeats(text) is text


def test_collapse_repeats_validates_arguments():
    with pytest.raises(ValueError):
        collapse_repeats("x", min_run=3, keep=3)
    with pytest.raises(ValueError):
        collapse_repeats("x", min_run=1)


def test_longest_run_counts_words_and_characters():
    assert longest_run("no no no no no") == 5
    assert longest_run("Tôi không biết, tôi không biết.") == 2
    assert longest_run("哈哈哈") == 3
    assert longest_run("One line only.") == 1


def test_trim_repetition_follows_the_source():
    loop = "Tôi không biết. " * 8
    assert trim_repetition("I don't know.", loop) == "Tôi không biết."
    # chữ gốc lặp 3 lần thì bản dịch giữ 3 lần
    assert trim_repetition("哈哈哈", "Ha ha ha ha ha ha ha ha ha") == "Ha ha ha"
    # chữ gốc lặp 5 lần thì bản dịch lặp 5 lần là đúng
    text = "Không không không không không"
    assert trim_repetition("No no no no no", text) == text
    assert trim_repetition("Hello", "") == ""
