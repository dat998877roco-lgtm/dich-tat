"""Câu khuôn trên lá bài Yu-Gi-Oh dịch bằng luật: đúng thuật ngữ và không phải đợi model.

Các câu như "You can only use this effect of "X" once per turn." lặp lại trên hàng nghìn lá. Câu
khớp luật được dịch ngay; các câu còn lại liền nhau được gửi model chung một lượt.
"""

from __future__ import annotations

import re
from collections.abc import Callable

N = r'("[^"\n]+"|“[^”\n]+”)'  # tên lá hay nhóm bài, giữ nguyên
_YOU = r"You can only"
_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), out)
    for pattern, out in (
        (
            rf"{_YOU} use this effect of {N} once per (turn|Duel)\.",
            r"Bạn chỉ có thể dùng hiệu ứng này của \1 một lần mỗi \2.",
        ),
        (
            rf"{_YOU} use the effect of {N} once per (turn|Duel)\.",
            r"Bạn chỉ có thể dùng hiệu ứng của \1 một lần mỗi \2.",
        ),
        (
            rf"{_YOU} use each effect of {N} once per (turn|Duel)\.",
            r"Bạn chỉ có thể dùng mỗi hiệu ứng của \1 một lần mỗi \2.",
        ),
        (
            rf"{_YOU} use each of (?:the following|these) effects of {N} once per (turn|Duel)\.",
            r"Bạn chỉ có thể dùng mỗi hiệu ứng sau của \1 một lần mỗi \2.",
        ),
        (
            rf"{_YOU} use (\d+) {N} effect per turn, and only once that turn\.",
            r"Mỗi lượt bạn chỉ có thể dùng \1 hiệu ứng \2, và chỉ một lần trong lượt đó.",
        ),
        (
            rf"{_YOU} use (\d+) of the following effects of {N} per turn, "
            r"and only once that turn\.",
            r"Mỗi lượt bạn chỉ có thể dùng \1 trong các hiệu ứng sau của \2, "
            r"và chỉ một lần trong lượt đó.",
        ),
        (rf"{_YOU} activate (\d+) {N} per turn\.", r"Mỗi lượt bạn chỉ có thể kích hoạt \1 lá \2."),
        (
            rf"{_YOU} Special Summon {N} once per turn this way\.",
            r"Mỗi lượt bạn chỉ có thể Triệu hồi đặc biệt \1 một lần theo cách này.",
        ),
        (
            rf"{_YOU} Special Summon {N} once per turn\.",
            r"Mỗi lượt bạn chỉ có thể Triệu hồi đặc biệt \1 một lần.",
        ),
        (rf"{_YOU} control (\d+) {N}\.", r"Bạn chỉ có thể điều khiển \1 lá \2."),
        (
            rf"\(This card is always treated as an? {N} card\.\)",
            r"(Lá này luôn được coi là lá \1.)",
        ),
        (
            rf"This card's name becomes {N} while on the field or in the (?:GY|Graveyard)\.",
            r"Tên của lá này được coi là \1 khi ở trên sân hoặc trong Mộ.",
        ),
        # Dòng nguyên liệu ở đầu mô tả quái thú Extra Deck (không có dấu chấm).
        (r"(\d+\+?) Level (\d+) monsters", r"\1 quái thú Cấp \2"),
        (
            r"(\d+) Tuner \+ (\d+\+?) non-Tuner monsters?",
            r"\1 Tuner + \2 quái thú không phải Tuner",
        ),
        (r"(\d+\+?) Effect Monsters", r"\1 quái thú Effect"),
        (r"Cannot be Normal Summoned/Set\.", "Không thể Triệu hồi thường/úp."),
        (
            r"This card cannot be Normal Summoned or Set\.",
            "Lá này không thể được Triệu hồi thường hoặc úp.",
        ),
        (
            r"\* If used for another Token, apply that Token's Type/Attribute/Level/ATK/DEF\.",
            "* Nếu dùng cho Token khác, áp dụng Loại/Thuộc tính/Cấp/ATK/DEF của Token đó.",
        ),
        (r"Cannot be Special Summoned\.", "Không thể Triệu hồi đặc biệt."),
        (r"Cannot be destroyed by battle\.", "Không thể bị phá huỷ bởi giao chiến."),
        (r"Cannot be destroyed by card effects\.", "Không thể bị phá huỷ bởi hiệu ứng lá bài."),
        (r"Must be Fusion Summoned\.", "Phải được Triệu hồi Fusion."),
        (r"Must first be Fusion Summoned\.", "Trước hết phải được Triệu hồi Fusion."),
        (
            r"If this card attacks a Defense Position monster, inflict piercing battle damage"
            r"(?: to your opponent)?\.",
            "Nếu lá này tấn công quái thú ở thế thủ, gây sát thương xuyên giáp cho đối thủ.",
        ),
        (r"This effect cannot be negated\.", "Hiệu ứng này không thể bị vô hiệu."),
        (r"This card can attack directly\.", "Lá này có thể tấn công trực tiếp."),
        (
            r"\(You can only gain this effect once per turn\.\)",
            "(Mỗi lượt chỉ nhận hiệu ứng này một lần.)",
        ),
        (r"(?:You can )?[Aa]ctivate 1 of these effects;", "Kích hoạt 1 trong các hiệu ứng sau;"),
        (
            r"Your opponent cannot activate cards or effects in response to this effect's "
            r"activation\.",
            "Đối thủ không thể kích hoạt lá bài hay hiệu ứng để đáp lại việc kích hoạt "
            "hiệu ứng này.",
        ),
        (
            r"This effect can only be used once while this card is face-up on the field\.",
            "Hiệu ứng này chỉ dùng được một lần khi lá này đang ngửa trên sân.",
        ),
    )
)
# Chữ ngắn trên màn hình Master Duel mà model nhanh dịch sai ("Draw" thành "Vẽ", "Cards in Deck"
# thành "Lá bài trong boong", "Counter" thành "Quầy"). Tộc và hệ giữ tiếng Anh như người chơi gọi.
MD_WORDS = {
    "Draw": "Rút",
    "Game Start": "Bắt đầu",
    "Log": "Nhật ký",
    "Auto": "Tự động",
    "Duel Live": "Duel Live",
    "Friend": "Bạn bè",
    "Submenu": "Menu phụ",
    "Item Obtained": "Vật phẩm nhận được",
    "Cards Obtained": "Lá bài nhận được",
    "Draw a Pack": "Mở gói",
    "Show Number Owned": "Hiện số lá đang có",
    "Card Pack Open Results": "Kết quả mở gói",
    "Odds": "Tỉ lệ ra bài",
    "Issues": "Sự cố",
    "Campaign": "Sự kiện",
    "Spell": "Phép",
    "Trap": "Bẫy",
    "All New!": "Hoàn toàn mới!",
    "New season!": "Mùa giải mới!",
    "The new season is here": "Mùa giải mới đã bắt đầu",
    "Check out the deals!": "Xem các ưu đãi!",
    "Limited Time Offer :": "Ưu đãi có thời hạn:",
    "New Accessories Added!": "Đã thêm phụ kiện mới!",
    "New Selection Pack": "Selection Pack mới",
    "A new Selection Pack is here!": "Đã có Selection Pack mới!",
    "New Cards are available at the Shop!": "Đã có lá bài mới trong Cửa hàng!",
    "New Accessories are available at the Shop!": "Đã có phụ kiện mới trong Cửa hàng!",
    "Alternate art cards are here!": "Đã có lá bài tranh minh hoạ khác!",
    "Uncover the stories behind the cards!": "Khám phá câu chuyện đằng sau các lá bài!",
    "Create powerful Decks and Cards.": "Tạo Deck và lá bài mạnh.",
    "Collect new Cards and Items.": "Thu thập lá bài và vật phẩm mới.",
    "Protector": "Bọc bài",
    "[Spell Card]": "[Bài Phép]",
    "[Trap Card]": "[Bài Bẫy]",
    "Tryout Duels": "Duel dùng thử",
    "Compete in a Duel": "Tham gia Duel",
    "Featured Item!": "Vật phẩm nổi bật!",
    "Icon": "Biểu tượng",
    "Set": "Úp",
    "Cards in Deck": "Số lá trong Deck",
    "Deck Edit": "Sửa Deck",
    "Edit Deck": "Sửa Deck",
    "Deck": "Deck",
    "Main Deck": "Main Deck",
    "Extra Deck": "Extra Deck",
    "Deck List": "Danh sách Deck",
    "Card Crafting": "Chế tạo lá bài",
    "Casual Duel": "Duel thường",
    "Rank Duel": "Duel xếp hạng",
    "Room Match": "Đấu theo phòng",
    "Go first": "Đi trước",
    "Go second": "Đi sau",
    "Structure Deck Giveaway!": "Tặng Structure Deck!",
    "Rookie and Returner Mutual Follower CP": (
        "Sự kiện theo dõi nhau cho người mới và người quay lại"
    ),
    "Continuous": "Duy trì",
    "Quick-Play": "Nhanh",
    "Normal Monster": "Quái thú Normal",
    "Spell Card": "Bài Phép",
    "Trap Card": "Bài Bẫy",
    "Normal Spell": "Phép Thường",
    "Continuous Spell": "Phép Duy trì",
    "Quick-Play Spell": "Phép Nhanh",
    "Equip Spell": "Phép Trang bị",
    "Field Spell": "Phép Môi Trường",
    "Ritual Spell": "Phép Ritual",
    "Normal Trap": "Bẫy Thường",
    "Continuous Trap": "Bẫy Duy trì",
    "Counter Trap": "Bẫy Counter",
    "Starting Deck": "Deck khởi đầu",
    "Deck Description": "Mô tả Deck",
    "Copy Deck": "Sao chép Deck",
    **{
        name: name
        for name in (
            # Deck có sẵn của game: tên riêng, để nguyên.
            "Konami Digital Entertainment",
            "Link Generation",
            "Gem-Knights' Resolution",
            "Re-Contract Universe",
            "Emergence of the Monarchs",
            "Being Who Sees the End of the World",
            "FLIP",
            "Counter",
            "Earth",
            "Water",
            "Fire",
            "Wind",
            "Light",
            "Dark",
            "Warrior",
            "Spellcaster",
            "Fairy",
            "Fiend",
            "Beast",
            "Winged Beast",
            "Zombie",
            "Machine",
            "Dragon",
        )
    },
}
_LINES = {en.lower(): vi for en, vi in MD_WORDS.items()}
# "【Spell】", "[SPELL CARD    ]", "【Cyberse/Effect】": dòng loại bài, game đệm thêm dấu cách.
_BRACKETS = re.compile(r"([\[【]\s*)([A-Za-z][A-Za-z /-]*?)(\s*[\]】])")
_DAYS_LEFT = re.compile(r"(\d+) day\(s\) left", re.IGNORECASE)


# Dòng có phần tên thay đổi mà model nhanh đảo sai thứ tự hay để nguyên chữ Anh.
_PATTERNS = (
    (re.compile(r'("[^"]+") Structure Deck Giveaway!', re.I), r"Tặng Structure Deck \1!"),
    (re.compile(r'("[^"]+") Pack Ticket', re.I), r"Vé mở gói \1"),
)


def md_line(text: str) -> str | None:
    """Chữ màn hình có sẵn bản dịch, không kể hoa thường. None khi chưa có."""
    if m := _BRACKETS.fullmatch(text):
        if "/" in m[2]:  # tộc và loại quái: giữ nguyên
            return text
        vi = md_line(m[2])
        return None if vi is None else f"{m[1]}{vi}{m[3]}"
    if m := _DAYS_LEFT.fullmatch(text):
        return f"Còn {m[1]} ngày"
    for pattern, out in _PATTERNS:
        if m := pattern.fullmatch(text):
            return m.expand(out)
    vi = _LINES.get(text.lower())
    return vi.upper() if vi and len(text) > 1 and text.isupper() else vi


_UNITS = {"turn": "lượt", "Duel": "trận"}
# Hết câu: dấu chấm (kể cả trong ngoặc đơn) hay ";" rồi tới câu mới, hoặc xuống dòng.
_BREAK = re.compile(r'(\s*\n\s*|(?:(?<=\.)|(?<=\.\))|(?<=;))[ \t]+(?=[A-Z"“●(\[]))')


def rule_sentence(sentence: str) -> str | None:
    """Bản dịch của một câu khuôn, không khớp luật nào thì None."""
    plain = " ".join(sentence.split())
    for pattern, out in _RULES:
        if m := pattern.fullmatch(plain):
            done = m.expand(out)
            if m.lastindex and m[m.lastindex] in _UNITS:
                done = done.removesuffix(f" {m[m.lastindex]}.") + f" {_UNITS[m[m.lastindex]]}."
            return done
    return None


# "[Dragon/Tuner/Effect]" ở đầu mô tả: tộc và loại quái giữ tiếng Anh như người chơi gọi.
_TYPE_LINE = re.compile(r"(?:<[^<>]+>)?[\[【][A-Za-z -]+(?:/[A-Za-z -]+)+[\]】](?:</[^<>]+>)?\s*")


def _split(text: str) -> list[str]:
    """[câu, khoảng giữa, câu, ...]. Dấu chấm trong tên lá ("Dr. X") không tính là hết câu."""
    hidden = re.sub(N, lambda m: "x" * len(m[0]), text)
    parts, start = [], 0
    for m in _BREAK.finditer(hidden):
        parts += [text[start : m.start()], text[m.start() : m.end()]]
        start = m.end()
    return [*parts, text[start:]]


# Model nhỏ đổi từ giữa các lá. (từ có trong câu gốc, cách viết của model, cách viết thống nhất)
_WORDING = (
    (r"\bcontrol", "kiểm soát", "điều khiển"),
    (r"\bopponent", "đối phương", "đối thủ"),
    (r"\bby battle", "bởi trận chiến|bằng trận chiến|trong trận chiến", "bởi giao chiến"),
    (r"\bdestroy", "tiêu diệt|phá hủy", "phá huỷ"),
    (r"\b(?:these|following) effects", "(?:các|những) hiệu ứng này", "các hiệu ứng sau"),
)


def card_wording(source: str, vi: str) -> str:
    """Thống nhất thuật ngữ trong bản dịch hiệu ứng, và bỏ chữ "Main" model tự thêm trước "Deck"."""

    def keep_case(new: str) -> Callable[[re.Match[str]], str]:
        return lambda m: new[:1].upper() + new[1:] if m[0][0].isupper() else new

    for word, found, new in _WORDING:
        if re.search(word, source, re.I):
            vi = re.sub(rf"\b(?:{found})\b", keep_case(new), vi, flags=re.I)
    low = source.lower()
    if "destroy" in low and "negat" not in low:  # "cannot be destroyed" thành "bị vô hiệu"
        vi = re.sub(r"vô hiệu(?: hoá| hóa)?", "phá huỷ", vi)
        if "discard" not in low:
            vi = re.sub(r"(?<!phá )\b(?:huỷ|hủy)(?: bỏ)?\b", keep_case("phá huỷ"), vi, flags=re.I)
    if "main deck" not in low:
        vi = vi.replace("Main Deck", "Deck")
    return vi


def translate_card(text: str, translate: Callable[[str], str]) -> str:
    """Câu khuôn dịch bằng luật, đoạn còn lại đưa cho `translate`. Không câu nào khớp thì
    `translate` nhận nguyên văn. `translate` trả rỗng (dịch lỗi) thì cả kết quả rỗng."""
    if (head := _TYPE_LINE.match(text)) and head.end() < len(text):
        found = translate_card(text[head.end() :], translate)
        return head[0] + found if found else ""
    parts = _split(text)
    done = [rule_sentence(s) for s in parts[::2]]
    if not any(done):
        return translate(text)
    out: list[str] = []
    i = 0
    while i < len(done):
        if i:
            out.append(parts[2 * i - 1])
        if done[i] is not None:
            out.append(done[i])
            i += 1
            continue
        j = i
        while j + 1 < len(done) and done[j + 1] is None:
            j += 1
        chunk = "".join(parts[2 * i : 2 * j + 1])
        found = translate(chunk) if chunk.strip() else chunk
        if chunk.strip() and not found:
            return ""
        out.append(found)
        i = j + 1
    return "".join(out)
