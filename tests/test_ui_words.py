"""Chữ giao diện game đứng một mình dịch bằng bảng, không gọi model."""

import pytest

from dichtat.context.ui_words import UI_WORDS, ui_word_translation
from dichtat.context.ui_words_table import TABLE


@pytest.mark.parametrize(
    ("text", "source", "vi"),
    [
        ("Save", "en", "Lưu"),
        ("SETTINGS", "en", "CÀI ĐẶT"),
        ("Inventory", None, "Túi đồ"),
        ("はじめから", "ja", "Trò chơi mới"),
        ("ロード", "ja", "Tải"),
        ("スタン", None, "Bị choáng"),
        ("SHOP", "ja", "CỬA HÀNG"),  # game Nhật hay để nút tiếng Anh
        ("인벤토리", "ko", "Túi đồ"),
        ("장착 해제", "ko-KR", "Tháo ra"),
        ("装备", "zh", "Trang bị"),
        ("裝備", "zh-TW", "Trang bị"),
        ("Now Loading...", "en", "Đang tải..."),
        ("Find Match", "en", "Tìm trận"),  # model nhỏ: "Tìm kiếm sự tương thích"
        ("DRAW PHASE", "en", "GIAI ĐOẠN RÚT BÀI"),  # "Giai đoạn vẽ"
        ("降参", "ja", "Bỏ cuộc"),  # "giảm tham gia"
        ("消費MP", "ja", "Mana tiêu hao"),
        ("창 모드", "ko", "Chế độ cửa sổ"),  # "chế độ sáng"
        ("首通奖励", "zh", "Thưởng qua màn lần đầu"),
        ("ロード中…", "ja", "Đang tải..."),
        ("Light attack", "en", "Đánh nhẹ"),  # "Tấn công ánh sáng"
        ("약공격", "ko", "Đánh nhẹ"),  # "Tấn công ma túy"
        ("Party leader", "en", "Đội trưởng"),  # "Lãnh đạo đảng"
        ("Quest log", "en", "Nhật ký nhiệm vụ"),  # "Đăng nhập Nhiệm vụ"
    ],
)
def test_translates_a_word_standing_alone(text, source, vi):
    assert ui_word_translation(text, source) == vi


@pytest.mark.parametrize(
    ("text", "source"),
    [
        ("Help!", "en"),
        ("Attack...", "en"),  # lời thoại bỏ lửng
        ("設定を変える", "ja"),
        ("Save the world", "en"),
        ("Right", "en"),  # "phải" hay "đúng rồi"
        ("ミス", "ja"),  # "đánh hụt" hay "cô"
        ("Draw", "en"),  # "rút bài", "hòa" hay "vẽ"
        ("Pity", "en"),
        ("队长", "zh"),  # gọi "Đội trưởng!" trong lời thoại, để model dịch
        ("충전", "ko"),  # "nạp tiền" hay "sạc pin"
        ("除外", "ja"),
        ("Options", "fr"),
        ("", None),
        ("-", None),
        ("...", None),
    ],
)
def test_leaves_other_text_to_the_model(text, source):
    assert ui_word_translation(text, source) is None


def test_other_target_language_and_user_glossary_win():
    assert ui_word_translation("Save", "en", "en") is None
    assert ui_word_translation("装備", "ja", glossary={"装備": "Đồ mặc"}) is None


def test_table_is_well_formed():
    seen: dict[str, str] = {}
    for line in TABLE.strip().splitlines():
        if line.startswith("#"):
            continue
        cells = [c.strip() for c in line.split(" | ")]
        assert len(cells) == 5 and all(cells), line
        for word in (w.strip() for c in cells[1:] for w in c.split(";")):
            if word == "-":
                continue
            assert word and word == word.lower(), line  # tra theo chữ thường
            assert seen.setdefault(word, cells[0]) == cells[0], f"{word}: hai nghĩa"
    assert seen == UI_WORDS
