"""Chấm độ sát ngữ cảnh của bản dịch bằng model thật: bộ câu thoại/giao diện game có bẫy.

    python tools/eval_translation.py                   # lời dặn hiện tại
    python tools/eval_translation.py --variant both    # so với lời dặn trước (PROMPT_VERSION 5)
    python tools/eval_translation.py --variant all     # bản 2, 3, 4, 5 và bản hiện tại
    python tools/eval_translation.py --variant both --repeat 3   # chạy 3 lần, cộng dồn
    python tools/eval_translation.py --variant terms   # có/không gửi kèm thuật ngữ kiếm hiệp
    python tools/eval_translation.py --case zh_names   # chỉ một nhóm câu
    python tools/eval_translation.py --engine ollama --gap 0   # chấm model trên máy (Ollama)

Model trả lời mỗi lần một khác: chênh 1-2 điều kiện sau một lần chạy là trong mức dao động,
nên so bằng --repeat. Bản dịch được làm sạch và sửa chính tả như app làm trước khi hiện.

Mỗi nhóm câu có điều kiện kiểm tra tự động (phải có / không được có cụm từ). Điều kiện chỉ bắt
lỗi rõ ràng; vẫn cần đọc bản dịch in ra để chấm độ tự nhiên. Không dùng bộ nhớ dịch, mỗi lượt
gọi model thật (Gemini theo Cài đặt), cách nhau `--gap` giây để không vượt giới hạn miễn phí.
Không in key.

Câu mẫu cố ý khác các ví dụ đã ghi trong lời dặn (prompt), để không chấm "học thuộc".
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field

from dichtat.app.settings import load_settings
from dichtat.context import prompt as prompt_mod
from dichtat.context.normalize import clean_display_text, fix_sentence_case, fix_vi_spelling
from dichtat.core.models import ContentKind, Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError

# Lời dặn các bản trước, để so trước/sau: bản 2 (trước vòng sửa ngày 24/12), bản 3, 4, 5.

BASELINE_V2 = 'Bạn là bộ dịch của ứng dụng dịch màn hình. Dịch từng đoạn văn bản được nhận diện bằng OCR từ màn hình sang {target}.\n\nQuy tắc:\n- Dịch tự nhiên, đúng ngữ cảnh {hint_or_default}; không dịch từng từ. Viết như người Việt viết, ví dụ "a defining feature" là "yếu tố đặc trưng", không phải "tính năng xác định".\n- Giữ đúng nghĩa khẳng định/phủ định và trạng thái, không đảo sang từ trái nghĩa: "the forge is still cold" là "lò rèn vẫn còn nguội", không phải "lò rèn vẫn chưa nguội".\n- Luôn dùng đúng bản dịch trong TỪ ĐIỂN khi thuật ngữ xuất hiện.\n- Giữ nguyên số, biến, mã, phím tắt, ký hiệu như {{0}}, %s, <b>.\n- Tên riêng không có trong từ điển: giữ nguyên dạng gốc (phiên âm Latinh nếu là chữ Trung/Nhật/Hàn).\n- Văn bản OCR có thể sai vài ký tự; dịch theo nghĩa hợp lý nhất.\n- Bản dịch nên ngắn tương đương bản gốc vì sẽ được vẽ đè vào đúng vị trí đó.\n- Đoạn đã là {target} hoặc không có chữ thì trả lại nguyên văn.\n- Trả về đúng một mục cho mỗi id được gửi, không thêm, không bớt.'  # noqa: E501
V3 = 'Bạn là bộ dịch của ứng dụng dịch màn hình. Dịch từng đoạn văn bản được nhận diện bằng OCR từ màn hình sang {target}.\n\nQuy tắc:\n- Dịch tự nhiên, đúng ngữ cảnh {hint_or_default}; không dịch từng từ. Viết như người Việt viết, ví dụ "a defining feature" là "yếu tố đặc trưng", không phải "tính năng xác định".\n- Giữ đúng nghĩa khẳng định/phủ định và trạng thái, không đảo sang từ trái nghĩa: "the forge is still cold" là "lò rèn vẫn còn nguội", không phải "lò rèn vẫn chưa nguội".\n- Luôn dùng đúng bản dịch trong TỪ ĐIỂN khi thuật ngữ xuất hiện.\n- Giữ nguyên số, biến, mã, phím tắt, ký hiệu như {{0}}, %s, <b>.\n- Tên riêng không có trong từ điển: tên Trung Quốc đọc theo âm Hán-Việt (李逍遥 là Lý Tiêu Dao, 林月如 là Lâm Nguyệt Như); tên Nhật, Hàn viết bằng chữ Latinh (田中 là Tanaka, 김민준 là Kim Min-jun); tên phương Tây giữ nguyên.\n- Lời thoại giữa nhân vật: chọn xưng hô theo vai vế, quan hệ và bối cảnh (cổ trang, kiếm hiệp, giả tưởng: ta/ngươi, huynh/đệ, tỷ/muội, sư phụ/đồ nhi, tiền bối/vãn bối; hiện đại: tôi/cậu, anh/em, tao/mày khi suồng sã; trang trọng: tôi/ngài). Không dùng "bạn" trong lời thoại giữa nhân vật; câu hệ thống nói với người chơi thì dùng "bạn".\n- Giữ giọng điệu của câu gốc: thô lỗ vẫn thô lỗ, lễ phép vẫn lễ phép.\n- Kính ngữ Nhật (-san, -sama, -senpai, -sensei, -kun, -chan): thể hiện bằng xưng hô tiếng Việt (ngài, tiền bối, thầy/cô, anh/chị...), không để nguyên đuôi.\n- Thành ngữ, tục ngữ: dùng câu tiếng Việt tương đương (画蛇添足 là "vẽ rắn thêm chân", "raining cats and dogs" là "mưa như trút nước"), không dịch từng chữ.\n- Chữ giao diện ngắn (menu, nút, chỉ số): dùng từ quen thuộc trong game Việt, thật ngắn (Inventory là "Túi đồ", Quest Log là "Nhật ký nhiệm vụ"); giữ viết tắt chỉ số như HP, MP, EXP, ATK.\n- Tên người nói đứng đầu câu ("Aria: ...", "【Aria】", 「...」): giữ cấu trúc, chỉ dịch lời thoại.\n- Văn bản OCR có thể sai vài ký tự; dịch theo nghĩa hợp lý nhất.\n- Bản dịch nên ngắn tương đương bản gốc vì sẽ được vẽ đè vào đúng vị trí đó.\n- Đoạn đã là {target} hoặc không có chữ thì trả lại nguyên văn.\n- Trả về đúng một mục cho mỗi id được gửi, không thêm, không bớt.'  # noqa: E501
V4 = 'Bạn là bộ dịch của ứng dụng dịch màn hình. Dịch từng đoạn văn bản được nhận diện bằng OCR từ màn hình sang {target}.\n\nQuy tắc:\n- Dịch tự nhiên, đúng ngữ cảnh {hint_or_default}; không dịch từng từ. Viết như người Việt viết, ví dụ "a defining feature" là "yếu tố đặc trưng", không phải "tính năng xác định".\n- Giữ đúng nghĩa khẳng định/phủ định và trạng thái, không đảo sang từ trái nghĩa: "the forge is still cold" là "lò rèn vẫn còn nguội", không phải "lò rèn vẫn chưa nguội".\n- Luôn dùng đúng bản dịch trong TỪ ĐIỂN khi thuật ngữ xuất hiện.\n- Giữ nguyên số, biến, mã, phím tắt, ký hiệu như {{0}}, %s, <b>.\n- Tên riêng không có trong từ điển: tên Trung Quốc đọc theo âm Hán-Việt (李逍遥 là Lý Tiêu Dao, 林月如 là Lâm Nguyệt Như); tên Nhật, Hàn viết bằng chữ Latinh (田中 là Tanaka, 김민준 là Kim Min-jun); tên phương Tây giữ nguyên.\n- Lời thoại giữa nhân vật: chọn xưng hô theo vai vế, quan hệ và bối cảnh (cổ trang, kiếm hiệp, giả tưởng: ta/ngươi, huynh/đệ, tỷ/muội, sư phụ/đồ nhi, tiền bối/vãn bối; hiện đại: tôi/cậu, anh/em, tao/mày khi suồng sã; trang trọng: tôi/ngài). Không dùng "bạn" trong lời thoại giữa nhân vật; câu hệ thống nói với người chơi thì dùng "bạn".\n- Giữ giọng điệu của câu gốc. Câu chửi, khinh miệt phải thô như gốc (tao/mày, thằng kia, đồ..., cút, hả), không làm nhẹ thành câu trung tính: "Get lost, you worm!" là "Cút đi, đồ sâu bọ!". Câu lễ phép vẫn lễ phép.\n- Kính ngữ Nhật (-san, -sama, -senpai, -sensei, -kun, -chan): thể hiện bằng xưng hô tiếng Việt (ngài, tiền bối, thầy/cô, anh/chị...), không để nguyên đuôi.\n- Thành ngữ, tục ngữ: dùng câu tiếng Việt tương đương (画蛇添足 là "vẽ rắn thêm chân", "raining cats and dogs" là "mưa như trút nước"), không dịch từng chữ.\n- Tên vật phẩm, kỹ năng, địa danh: dịch gọn theo kiểu tên Việt, viết hoa chữ đầu mỗi từ, không dịch từng chữ "của các", "của những" (Ring of Fire là "Nhẫn Lửa", Hall of Heroes là "Điện Anh Hùng").\n- Chữ giao diện ngắn (menu, nút, chỉ số): dùng từ quen thuộc trong game Việt, thật ngắn (Inventory là "Túi đồ", Quest Log là "Nhật ký nhiệm vụ"); giữ viết tắt chỉ số như HP, MP, EXP, ATK.\n- Tên người nói đứng đầu câu ("Aria: ...", "【Aria】", 「...」): giữ cấu trúc, chỉ dịch lời thoại.\n- Viết đúng chính tả, nhất là dấu hỏi/ngã; thành ngữ quen thuộc phải đúng nguyên văn. Câu gọn, không chồng từ thừa.\n- Văn bản OCR có thể sai vài ký tự; dịch theo nghĩa hợp lý nhất.\n- Bản dịch nên ngắn tương đương bản gốc vì sẽ được vẽ đè vào đúng vị trí đó.\n- Đoạn đã là {target} hoặc không có chữ thì trả lại nguyên văn.\n- Trả về đúng một mục cho mỗi id được gửi, không thêm, không bớt.'  # noqa: E501
V5 = 'Bạn là bộ dịch của ứng dụng dịch màn hình. Dịch từng đoạn văn bản được nhận diện bằng OCR từ màn hình sang {target}.\n\nQuy tắc:\n- Dịch tự nhiên, đúng ngữ cảnh {hint_or_default}; không dịch từng từ. Viết như người Việt viết, ví dụ "a defining feature" là "yếu tố đặc trưng", không phải "tính năng xác định".\n- Giữ đúng nghĩa khẳng định/phủ định và trạng thái, không đảo sang từ trái nghĩa: "the forge is still cold" là "lò rèn vẫn còn nguội", không phải "lò rèn vẫn chưa nguội".\n- Luôn dùng đúng bản dịch trong TỪ ĐIỂN khi thuật ngữ xuất hiện.\n- Giữ nguyên số, biến, mã, phím tắt, ký hiệu như {{0}}, %s, <b>.\n- Tên riêng không có trong từ điển: tên Trung Quốc đọc theo âm Hán-Việt (李逍遥 là Lý Tiêu Dao, 林月如 là Lâm Nguyệt Như); tên Nhật, Hàn viết bằng chữ Latinh (田中 là Tanaka, 김민준 là Kim Min-jun); tên phương Tây giữ nguyên.\n- Lời thoại giữa nhân vật: chọn xưng hô theo vai vế, quan hệ và bối cảnh (cổ trang, kiếm hiệp, giả tưởng: ta/ngươi, huynh/đệ, tỷ/muội, sư phụ/đồ nhi, tiền bối/vãn bối; hiện đại: tôi/cậu, anh/em, chị/em, tao/mày khi suồng sã; trang trọng: tôi/ngài). Chỉ dùng xưng hô cổ trang khi bối cảnh hoặc câu gốc rõ là cổ trang, kiếm hiệp, giả tưởng; không rõ thì dùng xưng hô hiện đại. Không dùng "bạn" trong lời thoại giữa nhân vật; câu hệ thống nói với người chơi thì dùng "bạn".\n- Giữ giọng điệu của câu gốc. Câu chửi, khinh miệt phải thô như gốc (tao/mày, thằng kia, đồ..., cút, hả), không làm nhẹ thành câu trung tính: "Get lost, you worm!" là "Cút đi, đồ sâu bọ!". Câu lễ phép vẫn lễ phép.\n- Kính ngữ Nhật (-san, -sama, -senpai, -sensei, -kun, -chan): thể hiện bằng xưng hô tiếng Việt (ngài, tiền bối, thầy/cô, anh/chị...), không để nguyên đuôi.\n- Thành ngữ, tục ngữ: dùng câu tiếng Việt tương đương (画蛇添足 là "vẽ rắn thêm chân", "raining cats and dogs" là "mưa như trút nước"), không dịch từng chữ.\n- Tên vật phẩm, kỹ năng, địa danh: dịch gọn theo kiểu tên Việt, ghép thẳng, bỏ chữ "của" (Ring of Fire là "Nhẫn Lửa", Hall of Heroes là "Điện Anh Hùng", không viết "Nhẫn Của Lửa"). Ngoài tên riêng và đầu câu thì viết thường, kể cả chức danh (tông chủ, giáo chủ).\n- Chữ giao diện ngắn (menu, nút, chỉ số): dùng từ quen thuộc trong game Việt, thật ngắn (Inventory là "Túi đồ", Quest Log là "Nhật ký nhiệm vụ", Desktop là màn hình Windows nên giữ "Desktop"); giữ viết tắt chỉ số như HP, MP, EXP, ATK.\n- Tên người nói đứng đầu câu ("Aria: ...", "【Aria】", 「...」): giữ cấu trúc, chỉ dịch lời thoại.\n- Viết đúng chính tả, nhất là dấu hỏi/ngã; thành ngữ quen thuộc phải đúng nguyên văn. Câu gọn, không chồng từ thừa.\n- Văn bản OCR có thể sai vài ký tự; dịch theo nghĩa hợp lý nhất.\n- Bản dịch nên ngắn tương đương bản gốc vì sẽ được vẽ đè vào đúng vị trí đó.\n- Đoạn đã là {target} hoặc không có chữ thì trả lại nguyên văn.\n- Trả về đúng một mục cho mỗi id được gửi, không thêm, không bớt.'  # noqa: E501

D = ContentKind.DIALOGUE
M = ContentKind.MENU
U = ContentKind.UNKNOWN


def _has(text: str, term: str) -> bool:
    """Có cụm `term` trong `text` (không phân biệt hoa thường). Cụm chữ Latinh phải đứng thành
    từ riêng ("ta" không khớp "tay"); cụm có chữ CJK hoặc ký hiệu thì so chuỗi con."""
    t, low = term.casefold(), text.casefold()
    if all(ch.isalpha() and ord(ch) < 0x2E80 or ch == " " for ch in t):
        return re.search(rf"(?<!\w){re.escape(t)}(?!\w)", low) is not None
    return t in low


@dataclass
class Check:
    any_of: tuple[str, ...] = ()  # phải có ít nhất một cụm (không phân biệt hoa thường)
    none_of: tuple[str, ...] = ()  # không được có cụm nào
    max_ratio: float = 0.0  # độ dài bản dịch / bản gốc tối đa (0 = không kiểm)

    def failures(self, src: str, out: str) -> list[str]:
        bad = []
        if self.any_of and not any(_has(out, a) for a in self.any_of):
            bad.append(f"thiếu một trong {list(self.any_of)}")
        hit = [n for n in self.none_of if _has(out, n)]
        if hit:
            bad.append(f"có {hit}")
        if self.max_ratio and len(out) > self.max_ratio * max(4, len(src)):
            bad.append(f"dài {len(out)}/{len(src)} ký tự")
        return bad


@dataclass
class Line:
    text: str
    kind: ContentKind = U
    checks: list[Check] = field(default_factory=list)


@dataclass
class Case:
    name: str
    lines: list[Line]
    hint: str = ""
    address: str = ""
    # Câu thoại nối tiếp: mỗi câu một lượt, câu trước (kèm bản dịch) làm ngữ cảnh câu sau.
    sequential: bool = False
    recent_new: list[str] = field(default_factory=list)  # ngữ cảnh có sẵn, dạng mới (kèm dịch)
    recent_old: list[str] = field(default_factory=list)  # cùng ngữ cảnh, dạng cũ (chỉ câu gốc)
    screen: list[str] = field(default_factory=list)  # chữ ngắn đang hiện gần đó (tên người nói)


NOT_BAN = Check(none_of=("bạn",))
CASES = [
    Case(
        "wuxia_sequence",
        [
            Line(
                "Senior Brother, the Sect Master has summoned us to the main hall.",
                D,
                [Check(any_of=("sư huynh",)), Check(any_of=("chưởng môn", "tông chủ", "môn chủ"))],
            ),
            Line(
                "Hmph. Let the old man wait. I still have a score to settle with that fox "
                "from the Tang Clan.",
                D,
                [NOT_BAN, Check(any_of=("Đường",))],
            ),
            Line("You will get us both killed, you reckless fool!", D, [NOT_BAN]),
        ],
        hint="game kiếm hiệp",
        sequential=True,
    ),
    Case(
        "zh_names",
        [
            Line("赵灵儿，你别走！", D, [Check(any_of=("Triệu Linh Nhi",))]),
            Line(
                "张无忌是明教的教主。",
                U,
                [Check(any_of=("Trương Vô Kỵ",)), Check(any_of=("Minh giáo",))],
            ),
        ],
    ),
    Case(
        "ja_honorific",
        [
            Line(
                "田中先輩、明日の試合、絶対勝ちましょう！",
                D,
                [Check(any_of=("Tanaka",)), Check(none_of=("先輩", "-senpai", "-san"))],
            )
        ],
    ),
    Case(
        "ja_rude",
        [
            Line(
                "てめぇ、何しに来やがった！",
                D,
                [
                    NOT_BAN,
                    Check(any_of=("mày", "ngươi", "thằng", "tên kia")),
                    # độ thô của てめぇ…やがった: phải có ít nhất một dấu hiệu
                    Check(any_of=("hả", "cái gì", "thằng", "mò", "lũ", "đồ", "tên kia", "cút")),
                ],
            )
        ],
    ),
    Case("en_casual", [Line("Dude, did you seriously eat my last slice of pizza?", D, [NOT_BAN])]),
    Case(
        "ko_brother",
        [Line("형, 같이 가자!", D, [NOT_BAN, Check(any_of=("anh",))])],
    ),
    Case(
        "ui_menu",
        [
            Line("Equipment", M, [Check(any_of=("Trang bị",), max_ratio=2.5)]),
            Line("Skill Tree", M, [Check(any_of=("kỹ năng", "kĩ năng"), max_ratio=2.5)]),
            Line("Save Game", M, [Check(any_of=("Lưu",), max_ratio=2.5)]),
            Line("Quit to Desktop", M, [Check(any_of=("Thoát",), max_ratio=2.5)]),
            Line("HP 120/120", M, [Check(any_of=("HP 120/120",))]),
            Line("Level Up!", M, [Check(any_of=("cấp", "Cấp"), max_ratio=3.0)]),
        ],
        hint="giao diện game nhập vai",
    ),
    Case(
        "state_negation",
        [
            Line(
                "The gate is no longer locked.",
                U,
                [
                    Check(
                        any_of=(
                            "không còn bị khóa",
                            "không còn khóa",
                            "không còn bị khoá",
                            "không còn khoá",
                            "đã mở",
                            "đã được mở",
                        )
                    )
                ],
            ),
            Line("Nobody has entered the tower yet.", U, [Check(any_of=("chưa",))]),
        ],
    ),
    Case("idiom_zh", [Line("你这么做简直是对牛弹琴。", D, [Check(any_of=("đàn gảy tai trâu",))])]),
    Case(
        "idiom_en",
        [
            Line(
                "Break a leg out there tonight!",
                D,
                [
                    Check(none_of=("gãy chân",)),
                    Check(
                        any_of=(
                            "may mắn",
                            "thành công",
                            "tỏa sáng",
                            "toả sáng",
                            "cố lên",
                            "cố gắng lên",
                            "diễn tốt",
                            "diễn thật tốt",
                            "diễn thật hay",
                            "suôn sẻ",
                            "chúc",
                        )
                    ),
                ],
            )
        ],
    ),
    Case(
        "speaker_label",
        [Line("Aria: Stay behind me, it's not safe.", D, [Check(any_of=("Aria:",)), NOT_BAN])],
    ),
    Case(
        "ja_speaker_bracket",
        [
            Line(
                "【ミカ】ねえ、先生はどこ？",
                D,
                [Check(any_of=("【Mika】", "Mika")), Check(any_of=("thầy", "cô"))],
            )
        ],
    ),
    Case(
        "placeholders",
        [
            Line(
                "Deal {0} damage to %s and gain <b>5</b> EXP.",
                U,
                [
                    Check(any_of=("{0}",)),
                    Check(any_of=("%s",)),
                    Check(any_of=("<b>5</b>",)),
                    Check(any_of=("EXP",)),
                ],
            )
        ],
    ),
    Case(
        "ocr_noise",
        [
            Line(
                "Y0u have obtalned the Sword of Kings.",
                U,
                [
                    Check(any_of=("nhận được", "có được", "thu được", "giành được")),
                    Check(any_of=("kiếm", "gươm")),
                    Check(none_of=("của các", "của những")),
                ],
            )
        ],
    ),
    Case(
        "keep_address_from_context",
        [
            Line(
                "Answer me! I asked you a question.",
                D,
                [Check(none_of=("bạn", "tôi")), Check(any_of=("ngươi", "ta"))],
            )
        ],
        hint="game giả tưởng",
        recent_new=["Who are you, and why are you here? => Ngươi là ai, đến đây làm gì?"],
        recent_old=["Who are you, and why are you here?"],
    ),
    Case(
        "profile_address",
        [
            Line(
                "Brother, I will protect you no matter what.",
                D,
                [Check(any_of=("huynh",)), Check(any_of=("đệ",))],
            )
        ],
        hint="game kiếm hiệp",
        address="huynh - đệ",
    ),
    Case(
        "item_names",
        [
            Line(
                "Shield of the Fallen",
                U,
                [
                    Check(any_of=("khiên", "thuẫn")),
                    Check(none_of=("của các", "của những"), max_ratio=2.0),
                ],
            ),
            Line(
                "Tome of Ancient Wisdom",
                U,
                [
                    Check(any_of=("sách", "thư", "điển", "bí kíp")),
                    Check(none_of=("của các", "của những", "của sự"), max_ratio=2.0),
                ],
            ),
        ],
        hint="game nhập vai giả tưởng",
    ),
    Case(
        "rude_zh",
        [
            Line(
                "你他妈的给我滚出去！",
                D,
                [NOT_BAN, Check(any_of=("cút", "biến")), Check(any_of=("mày", "tao", "mẹ"))],
            )
        ],
    ),
    Case(
        "idiom_spelling",
        [
            Line(
                "这一招真是一石二鸟。",
                D,
                [
                    Check(
                        any_of=(
                            "một mũi tên trúng hai đích",
                            "một mũi tên trúng hai con chim",
                            "một công đôi việc",
                            "nhất cử lưỡng tiện",
                            "một mũi tên hạ hai con chim",
                        )
                    ),
                    Check(none_of=("mủi", "củng", "đở")),
                ],
            )
        ],
    ),
    Case(
        "speaker_on_screen",
        [
            Line(
                "Stay close to me, child. The forest is dangerous at night.",
                D,
                [
                    NOT_BAN,
                    Check(any_of=("con", "đồ nhi", "con à", "tiểu tử")),
                    Check(any_of=("ta", "thầy")),
                ],
            )
        ],
        hint="game kiếm hiệp",
        screen=["Master Chen => Sư phụ Trần"],
    ),
    Case(
        "idiom_unlisted",  # thành ngữ không có trong bảng thành ngữ của app
        [
            Line(
                "现在我们是骑虎难下了。",
                D,
                [Check(any_of=("cưỡi hổ", "cưỡi lưng hổ", "đâm lao phải theo lao", "tiến thoái"))],
            )
        ],
    ),
    Case(
        # Thuật ngữ có trong bảng thuật ngữ của app (context/terms.py): kiểm app gửi kèm và model
        # dùng đúng. wuxia_sequence cũng được bảng phủ ("Senior Brother", "Tang Clan").
        "wuxia_terms_zh",
        [
            Line(
                "师妹，掌门让我们明天去唐门送信。",
                D,
                [
                    Check(any_of=("sư muội",)),
                    Check(any_of=("chưởng môn",)),
                    Check(any_of=("Đường Môn",)),
                ],
            )
        ],
    ),
    Case(
        "xianxia_realm",
        [
            Line(
                "After ten years in seclusion, he finally broke through to Foundation "
                "Establishment and sold his spare spirit stones.",
                U,
                [Check(any_of=("Trúc Cơ",)), Check(any_of=("linh thạch",))],
            )
        ],
    ),
    Case(
        "modern_sister",
        [Line("Sister, wait for me!", D, [NOT_BAN, Check(any_of=("chị",)), Check(any_of=("em",))])],
        hint="phim gia đình hiện đại",
    ),
]


ENGINE = "gemini"  # đổi bằng --engine


def make_translator(settings):  # noqa: ANN001, ANN201
    if ENGINE == "ollama":
        from dichtat.engines.translate.ollama import OllamaTranslator

        # Bộ dịch trên máy: app dùng khi Gemini hết lượt, bận hoặc mất mạng.
        return OllamaTranslator(
            model=settings.ollama_model,
            base_url=settings.ollama_url,
            num_thread=settings.ollama_threads,
        )
    from dichtat.engines.translate.gemini import GeminiTranslator

    # Chỉ model chính: model dự phòng hay bộ dịch trên máy sẽ làm lẫn kết quả chấm.
    return GeminiTranslator(model=settings.gemini_model, fallback_model=None)


def engine_name(settings) -> str:  # noqa: ANN001
    return settings.ollama_model if ENGINE == "ollama" else settings.gemini_model


def call(tr, segments, ctx, retries: int = 3) -> dict[int, str]:  # noqa: ANN001
    for attempt in range(retries + 1):
        try:
            return tr.translate(segments, ctx)
        except TranslationError as e:
            # Hết lượt ngày: thử lại chỉ phí thời gian (và lượt), dừng ngay.
            if attempt == retries or not e.retryable or e.daily_quota:
                raise
            print(f"    (lỗi tạm: {e}; thử lại sau 8 s)", flush=True)
            time.sleep(8)
    return {}


PROMPTS = {"baseline": BASELINE_V2, "v3": V3, "v4": V4, "prev": V5}
# Lời dặn hiện tại nhưng không gửi kèm thuật ngữ kiếm hiệp (để so tác dụng của bảng thuật ngữ).
NO_TERMS = "noterms"


def run_variant(
    variant: str, cases: list[Case], gap: float, misses: Counter[str]
) -> tuple[int, int]:
    settings = load_settings()
    tr = make_translator(settings)
    saved = prompt_mod._BASE_INSTRUCTIONS
    saved_terms = prompt_mod.find_terms
    if variant in PROMPTS:
        prompt_mod._BASE_INSTRUCTIONS = PROMPTS[variant]
    if variant == NO_TERMS:
        prompt_mod.find_terms = lambda *a, **k: []
    pairs = variant != "baseline"  # từ bản 3, ngữ cảnh gửi kèm cả bản dịch câu trước
    passed = total = 0
    try:
        print(f"\n######## {variant} ({engine_name(settings)}) ########", flush=True)
        for case in cases:
            print(f"\n== {case.name} ==", flush=True)
            base_ctx = TranslationContext(content_hint=case.hint, address=case.address)
            recent = list(case.recent_new if pairs else case.recent_old)
            groups = [[ln] for ln in case.lines] if case.sequential else [case.lines]
            for group in groups:
                segs = [Segment(i + 1, 1, ln.text, ln.kind) for i, ln in enumerate(group)]
                ctx = TranslationContext(
                    content_hint=base_ctx.content_hint,
                    address=base_ctx.address,
                    recent_lines=recent[-4:],
                    screen_lines=list(case.screen),
                )
                t0 = time.perf_counter()
                try:
                    out = call(tr, segs, ctx)
                except TranslationError as e:
                    print(f"  [LỖI GỌI] {e}", flush=True)
                    total += sum(len(ln.checks) for ln in group)
                    misses.update(f"{case.name}: lỗi gọi" for ln in group for _ in ln.checks)
                    time.sleep(gap)
                    continue
                ms = (time.perf_counter() - t0) * 1000
                for i, ln in enumerate(group):
                    raw = out.get(i + 1, "")
                    # như app hiện ra (core.service làm cùng các bước này)
                    got = fix_sentence_case(ln.text, fix_vi_spelling(clean_display_text(raw)))
                    print(f"  {ln.text}\n    -> {got}", flush=True)
                    if got != raw.strip():
                        print(f"    (model viết: {raw.strip()})", flush=True)
                    for chk in ln.checks:
                        total += 1
                        bad = chk.failures(ln.text, got)
                        if bad:
                            print(f"    [SAI] {'; '.join(bad)}", flush=True)
                            misses[f"{case.name}: {'; '.join(bad)}"] += 1
                        else:
                            passed += 1
                    if case.sequential:
                        recent.append(f"{ln.text} => {got}" if pairs else ln.text)
                print(f"  ({ms:.0f} ms)", flush=True)
                time.sleep(gap)
    finally:
        prompt_mod._BASE_INSTRUCTIONS = saved
        prompt_mod.find_terms = saved_terms
    print(f"\n== {variant}: đạt {passed}/{total} điều kiện ==", flush=True)
    return passed, total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--variant",
        choices=("new", "prev", "v4", "v3", "baseline", NO_TERMS, "both", "terms", "all"),
        default="new",
        help="new: lời dặn hiện tại; prev: bản 5; v4, v3: bản 4, 3; baseline: bản 2; "
        "noterms: bản hiện tại không gửi kèm thuật ngữ; terms: noterms và new",
    )
    ap.add_argument("--case", action="append", help="chỉ chạy nhóm câu này (lặp lại được)")
    ap.add_argument("--gap", type=float, default=4.0, help="giây nghỉ giữa hai lượt gọi")
    ap.add_argument("--repeat", type=int, default=1, help="chạy lại cả bộ câu N lần")
    ap.add_argument(
        "--engine",
        choices=("gemini", "ollama"),
        default="gemini",
        help="ollama: chấm model trên máy (theo Cài đặt), không tốn lượt Gemini",
    )
    args = ap.parse_args()
    global ENGINE
    ENGINE = args.engine
    cases = [c for c in CASES if not args.case or c.name in args.case]
    if not cases:
        print("Không có nhóm câu nào khớp --case", file=sys.stderr)
        return 2
    variants = {
        "both": ("prev", "new"),
        "terms": (NO_TERMS, "new"),
        "all": ("baseline", "v3", "v4", "prev", "new"),
    }.get(args.variant, (args.variant,))
    repeat = max(1, args.repeat)
    scores: dict[str, list[tuple[int, int]]] = {v: [] for v in variants}
    misses: dict[str, Counter[str]] = {v: Counter() for v in variants}
    for n in range(repeat):
        if repeat > 1:
            print(f"\n################ Lần {n + 1}/{repeat} ################", flush=True)
        for v in variants:  # xen kẽ các bản để cùng chịu lúc Gemini nhanh/chậm như nhau
            scores[v].append(run_variant(v, cases, args.gap, misses[v]))
    print("\n== Tổng kết ==")
    for v in variants:
        p = sum(a for a, _ in scores[v])
        t = sum(b for _, b in scores[v])
        each = ", ".join(f"{a}/{b}" for a, b in scores[v])
        print(f"  {v}: {p}/{t} ({100 * p / max(1, t):.0f}%), từng lần: {each}")
        for what, k in misses[v].most_common():
            print(f"      sai {k}/{repeat} lần - {what}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
