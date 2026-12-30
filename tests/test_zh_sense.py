"""Bản nháp tiếng Trung dùng chữ người Việt hiểu, không sửa nhầm truyện và tin tức."""

import pytest

from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.hachimi_mt import HachimiDraftTranslator
from dichtat.engines.translate.zh_sense import fix_chinese


# Vế giữa là bản dịch thật của HachimiMT (đo 31/12/2026).
@pytest.mark.parametrize(
    ("chinese", "draft", "right"),
    [
        ("敌方回合结束。", "Hiệp của địch kết thúc.", "Lượt của địch kết thúc."),
        ("轮到你的回合了。", "Đến lượt ngươi rồi.", "Đến lượt bạn rồi."),
        ("首次通关奖励", "Phần thưởng thông quan lần đầu", "Phần thưởng vượt ải lần đầu"),
        (
            "地下城难度提升了。",
            "Độ khó của địa hạ thành đã tăng lên.",
            "Độ khó của hầm ngục đã tăng lên.",
        ),
        (
            "造成200%倍率的伤害。",
            "Gây ra sát thương bội suất 200%.",
            "Gây ra sát thương hệ số 200%.",
        ),
        ("已复制到剪贴板。", "Đã sao chép đến tấm dán.", "Đã sao chép đến bộ nhớ tạm."),
        (
            "复制链接到剪贴板",
            "Sao chép liên kết đến tấm dán cắt",
            "Sao chép liên kết đến bộ nhớ tạm",
        ),
        ("返回主界面。", "Trở về chủ giới diện.", "Trở về màn hình chính."),
        ("存档文件已损坏。", "Văn kiện lưu trữ đã hư hỏng.", "Bản lưu đã hư hỏng."),
        ("皮肤已解锁。", "Da đã mở khóa.", "Trang phục đã mở khóa."),
        ("你已在服务器中。", "Ngươi đã ở trong máy chủ.", "Bạn đã ở trong máy chủ."),
        (
            "谁最先发现就赏他金币十枚",
            "Ai phát hiện đầu tiên thì thưởng cho hắn mười đồng kim tệ",
            "Ai phát hiện đầu tiên thì thưởng cho hắn mười đồng vàng",
        ),
        (
            "你确定要删除此图像吗？",
            "Ngươi xác định muốn xóa bỏ hình ảnh này sao?",
            "Bạn có chắc muốn xóa bỏ hình ảnh này không?",
        ),
    ],
)
def test_hard_words_become_plain_vietnamese(chinese, draft, right):
    assert fix_chinese(chinese, draft) == right


def test_raised_by_is_not_raised_to():
    by = "Tỷ lệ bạo kích tăng lên 15%."
    assert fix_chinese("暴击率提升15%。", by) == "Tỷ lệ bạo kích tăng 15%."
    assert fix_chinese("暴击率提升至15%。", by) == by  # tăng tới mức 15 %
    assert fix_chinese("商品贸易预计将下降6%", "dự kiến giảm xuống 6%") == "dự kiến giảm 6%"


@pytest.mark.parametrize(
    ("chinese", "vietnamese"),
    [
        ("两人大战三百回合。", "Hai người đại chiến ba trăm hiệp."),
        ("货物通关手续", "Thủ tục thông quan hàng hóa"),
        ("我只想打通关系", "Ta chỉ muốn đả thông quan hệ"),
        ("她的皮肤很白。", "Da của nàng rất trắng."),
        ("他是著名的建筑师。", "Hắn là kiến trúc sư nổi tiếng."),
        ("律师公会会长", "Hội trưởng công hội luật sư"),
        ("这是电影道具", "Đây là đạo cụ điện ảnh"),
        ("政府签署了文件。", "Chính phủ đã ký văn kiện."),
        ("你来了？我等你很久了。", "Ngươi đến rồi? Ta đợi ngươi rất lâu rồi."),
        ("我把装备给你。", "Ta đưa trang bị cho ngươi."),  # nhân vật nói với nhau
    ],
)
def test_ordinary_sentences_stay_the_same(chinese, vietnamese):
    assert fix_chinese(chinese, vietnamese) == vietnamese


def _draft(translate):
    draft = HachimiDraftTranslator(download=False)
    draft._model = type("Model", (), {"translate": staticmethod(translate)})()
    return draft


def test_draft_translator_reads_traditional_text_broken_by_ocr():
    draft = _draft(lambda texts: ["Tiến vào địa lao" for _ in texts])
    line = Segment(1, 1, "進入地\n牢")
    ctx = TranslationContext(source_lang="zh")
    assert draft.translate([line], ctx) == {1: "Tiến vào hầm ngục"}


def test_the_users_own_words_are_kept():
    """Hồ sơ ghi 公会 là "Công hội" thì không đổi thành "bang hội"."""
    draft = _draft(lambda texts: [t.replace("加入", "Gia nhập ") for t in texts])
    ctx = TranslationContext(source_lang="zh", glossary={"公会": "Công hội"})
    assert "Công hội" in draft.translate([Segment(1, 1, "加入公会")], ctx)[1]
