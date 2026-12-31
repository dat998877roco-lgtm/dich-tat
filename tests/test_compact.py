"""Câu dịch dài hơn khung chữ gốc được nói ngắn lại, nghĩa giữ nguyên."""

import pytest
from PySide6.QtGui import QFont

from dichtat.render.compact import shorter
from dichtat.render.overlay import OverlayItem, layout_replace_all


@pytest.mark.parametrize(
    ("full", "short"),
    [
        ("Nhiệm vụ đã được cập nhật.", "Nhiệm vụ đã cập nhật."),
        ("Sử dụng thẻ kinh nghiệm gấp đôi.", "Dùng thẻ kinh nghiệm gấp đôi."),
        ("Khiến kẻ địch rơi vào trạng thái choáng.", "Khiến địch bị choáng."),
        ("Chiêu chiến: Gây 2 điểm sát thương.", "Chiêu chiến: Gây 2 sát thương."),
        ("Nhận được 500 kinh nghiệm.", "Nhận 500 EXP."),
        ("Vui lòng thử lại. Vui lòng chờ một chút.", "Thử lại. Chờ chút."),
        ("Xin hãy nói chậm lại.", "Xin nói chậm lại."),
        ("Tuy nhiên, nó đã hỏng.", "Nhưng nó đã hỏng."),
        ("SỬ DỤNG VẬT PHẨM", "DÙNG VẬT PHẨM"),
        ("Đăng xuất ngay lập tức.", "Đăng xuất ngay."),
        ("Tất cả các phòng đều đầy.", "Mọi phòng đều đầy."),
        ("Bán được 5 triệu đô la Mỹ.", "Bán được 5 triệu đô."),
    ],
)
def test_same_meaning_in_fewer_words(full, short):
    assert shorter(full) == short


@pytest.mark.parametrize(
    "text",
    [
        "Tôi không nhận được thư.",  # "không nhận thư" là từ chối
        "Anh có nhận được việc không?",
        "Chưa giành được cúp.",
        "Anh ấy đã được cứu.",  # "đã cứu" là cứu người khác
        "Tất cả các bạn đều thắng.",
        "Hãy để tôi yên.",
        "Hãy đừng đi.",
        "Tôi không thể chấp nhận được.",
        "Không giống anh.",
        "Đó là, một cách.",
        "Khi còn trẻ, anh không tử tế như bây giờ.",
        "Bán được 5 triệu đô.",
        "Bắt đầu",
        "",
    ],
)
def test_leaves_words_that_carry_meaning(text):
    assert shorter(text) == text


def _lay(text: str, width: float):
    item = OverlayItem(0, 0, width, 34, text, (0, 0, 0), (255, 255, 255), src_px=26)
    return layout_replace_all([item], QFont("Noto Sans"), 60)[0]


def test_shortens_only_when_the_box_is_too_narrow(qapp):
    full = "Khiến kẻ địch rơi vào trạng thái choáng."
    tight, roomy = _lay(full, 260), _lay(full, 900)
    assert tight.text.replace("\n", " ") == "Khiến địch bị choáng."
    assert roomy.text == full


def test_text_with_nothing_to_drop_is_unchanged(qapp):
    lay = _lay("Tỷ lệ chí mạng tăng 15%.", 200)
    assert lay.text.replace("\n", " ") == "Tỷ lệ chí mạng tăng 15%."


def test_items_of_the_window_keep_the_full_text(qapp):
    item = OverlayItem(0, 0, 200, 34, "Nhiệm vụ đã được cập nhật.", src_px=26)
    items = [item]
    layout_replace_all(items, QFont("Noto Sans"), 60)
    assert items[0] is item and item.text == "Nhiệm vụ đã được cập nhật."
