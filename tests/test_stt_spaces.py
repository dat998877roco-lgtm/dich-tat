"""Chữ Nhật, Trung nghe được không giữ dấu cách giữa các từ."""

import pytest

from dichtat.engines.stt.base import Transcript, clean_transcript


@pytest.mark.parametrize(
    ("heard", "kept"),
    [
        ("装備 を 着用 した 警官 たち が 入り。", "装備を着用した警官たちが入り。"),
        ("第 6 話は PC で 見た", "第 6 話は PC で見た"),
        ("나는 학교에 갔다", "나는 학교에 갔다"),
        ("see you at noon", "see you at noon"),
    ],
)
def test_spaces_between_japanese_and_chinese_are_dropped(heard: str, kept: str) -> None:
    got = clean_transcript(Transcript(heard, "ja", 0.0, -0.1, 1.0))
    assert got is not None and got.text == kept
