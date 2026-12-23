"""Chấm độ sát ngữ cảnh của bản dịch bằng model thật: bộ câu thoại/giao diện game có bẫy.

    python tools/eval_translation.py                   # lời dặn hiện tại
    python tools/eval_translation.py --variant both    # so với lời dặn cũ (PROMPT_VERSION 2)
    python tools/eval_translation.py --case zh_names   # chỉ một nhóm câu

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
from dataclasses import dataclass, field

from dichtat.app.settings import load_settings
from dichtat.context import prompt as prompt_mod
from dichtat.core.models import ContentKind, Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError

# Lời dặn trước vòng sửa ngày 24/12 (PROMPT_VERSION 2), để so trước/sau.
BASELINE_V2 = 'Bạn là bộ dịch của ứng dụng dịch màn hình. Dịch từng đoạn văn bản được nhận diện bằng OCR từ màn hình sang {target}.\n\nQuy tắc:\n- Dịch tự nhiên, đúng ngữ cảnh {hint_or_default}; không dịch từng từ. Viết như người Việt viết, ví dụ "a defining feature" là "yếu tố đặc trưng", không phải "tính năng xác định".\n- Giữ đúng nghĩa khẳng định/phủ định và trạng thái, không đảo sang từ trái nghĩa: "the forge is still cold" là "lò rèn vẫn còn nguội", không phải "lò rèn vẫn chưa nguội".\n- Luôn dùng đúng bản dịch trong TỪ ĐIỂN khi thuật ngữ xuất hiện.\n- Giữ nguyên số, biến, mã, phím tắt, ký hiệu như {{0}}, %s, <b>.\n- Tên riêng không có trong từ điển: giữ nguyên dạng gốc (phiên âm Latinh nếu là chữ Trung/Nhật/Hàn).\n- Văn bản OCR có thể sai vài ký tự; dịch theo nghĩa hợp lý nhất.\n- Bản dịch nên ngắn tương đương bản gốc vì sẽ được vẽ đè vào đúng vị trí đó.\n- Đoạn đã là {target} hoặc không có chữ thì trả lại nguyên văn.\n- Trả về đúng một mục cho mỗi id được gửi, không thêm, không bớt.'  # noqa: E501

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
                [NOT_BAN, Check(any_of=("mày", "ngươi", "thằng", "tên kia"))],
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
                    Check(any_of=("may mắn", "thành công", "tỏa sáng", "toả sáng", "cố lên")),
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
                    Check(any_of=("kiếm",)),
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
]


def make_translator(settings):  # noqa: ANN001, ANN201
    from dichtat.engines.translate.gemini import GeminiTranslator

    # Chỉ model chính: model dự phòng hay bộ dịch trên máy sẽ làm lẫn kết quả chấm.
    return GeminiTranslator(model=settings.gemini_model, fallback_model=None)


def call(tr, segments, ctx, retries: int = 3) -> dict[int, str]:  # noqa: ANN001
    for attempt in range(retries + 1):
        try:
            return tr.translate(segments, ctx)
        except TranslationError as e:
            if attempt == retries or not getattr(e, "retryable", False):
                raise
            print(f"    (lỗi tạm: {e}; thử lại sau 8 s)", flush=True)
            time.sleep(8)
    return {}


def run_variant(variant: str, cases: list[Case], gap: float) -> tuple[int, int]:
    settings = load_settings()
    tr = make_translator(settings)
    saved = prompt_mod._BASE_INSTRUCTIONS
    if variant == "baseline":
        prompt_mod._BASE_INSTRUCTIONS = BASELINE_V2
    passed = total = 0
    try:
        print(f"\n######## {variant} ({settings.gemini_model}) ########", flush=True)
        for case in cases:
            print(f"\n== {case.name} ==", flush=True)
            base_ctx = TranslationContext(content_hint=case.hint, address=case.address)
            recent = list(case.recent_new if variant == "new" else case.recent_old)
            groups = [[ln] for ln in case.lines] if case.sequential else [case.lines]
            for group in groups:
                segs = [Segment(i + 1, 1, ln.text, ln.kind) for i, ln in enumerate(group)]
                ctx = TranslationContext(
                    content_hint=base_ctx.content_hint,
                    address=base_ctx.address,
                    recent_lines=recent[-4:],
                )
                t0 = time.perf_counter()
                try:
                    out = call(tr, segs, ctx)
                except TranslationError as e:
                    print(f"  [LỖI GỌI] {e}", flush=True)
                    total += sum(len(ln.checks) for ln in group)
                    time.sleep(gap)
                    continue
                ms = (time.perf_counter() - t0) * 1000
                for i, ln in enumerate(group):
                    got = out.get(i + 1, "")
                    print(f"  {ln.text}\n    -> {got}", flush=True)
                    for chk in ln.checks:
                        total += 1
                        bad = chk.failures(ln.text, got)
                        if bad:
                            print(f"    [SAI] {'; '.join(bad)}", flush=True)
                        else:
                            passed += 1
                    if case.sequential:
                        recent.append(f"{ln.text} => {got}" if variant == "new" else ln.text)
                print(f"  ({ms:.0f} ms)", flush=True)
                time.sleep(gap)
    finally:
        prompt_mod._BASE_INSTRUCTIONS = saved
    print(f"\n== {variant}: đạt {passed}/{total} điều kiện ==", flush=True)
    return passed, total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--variant", choices=("new", "baseline", "both"), default="new")
    ap.add_argument("--case", action="append", help="chỉ chạy nhóm câu này (lặp lại được)")
    ap.add_argument("--gap", type=float, default=4.0, help="giây nghỉ giữa hai lượt gọi")
    args = ap.parse_args()
    cases = [c for c in CASES if not args.case or c.name in args.case]
    if not cases:
        print("Không có nhóm câu nào khớp --case", file=sys.stderr)
        return 2
    variants = ("baseline", "new") if args.variant == "both" else (args.variant,)
    results = {v: run_variant(v, cases, args.gap) for v in variants}
    print("\n== Tổng kết ==")
    for v, (p, t) in results.items():
        print(f"  {v}: {p}/{t}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
