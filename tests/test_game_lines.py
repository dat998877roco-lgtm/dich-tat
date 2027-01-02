"""Câu hệ thống của game."""

from __future__ import annotations

import pytest

from dichtat.app.game_lines import system_line


@pytest.mark.parametrize(
    ("text", "lang", "vi"),
    [
        ("아이템을 획득했습니다!", "ko", "Nhận được vật phẩm!"),
        ("회복약을 획득했습니다!", "ko", "Nhận được 회복약!"),
        ("ここから先は通さない！", "ja", "Không cho qua đâu!"),
        ("セーブしますか？", "ja", "Bạn muốn lưu không?"),
        ("You obtained Iron Sword!", "en", "Nhận được Iron Sword!"),
        ("升到了12级", "zh", "Lên cấp 12!"),
        ("HP가 모두 회복되었습니다.", "ko", "HP đã hồi đầy."),
        ("Alice joined the party.", "en-US", "Alice đã gia nhập đội!"),
        ("セーブしますかと彼は聞いた。", "ja", None),
        ("You obtained it. Now go.", "en", None),
        ("Level up", "fr", None),
    ],
)
def test_system_line(text: str, lang: str, vi: str | None) -> None:
    assert system_line(text, lang) == vi


@pytest.mark.parametrize(
    ("text", "lang", "vi"),
    [
        ("남은 적 {0}", "ko", "Còn {0} con"),
        ("{0}을(를) 획득했습니다!", "ko", "Nhận được {0}!"),
        ("골드가 부족합니다.", "ko", "Không đủ tiền."),
        ("生命值 120/300", "zh", "HP 120/300"),
        ("暴击！", "zh", "Đòn chí mạng!"),
        ("残り{0}体", "ja", "Còn {0} con"),
    ],
)
def test_unity_game_lines(text: str, lang: str, vi: str) -> None:
    assert system_line(text, lang) == vi
