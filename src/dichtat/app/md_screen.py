"""Chữ trên màn đấu và menu Master Duel: câu có sẵn, câu nhắc có thẻ màu, và một cách gọi chung.

Model nhanh dịch nhãn ngắn không có ngữ cảnh ("Turn 3" thành "Bước sang tuổi 3", "Save Duel"
thành "Cứu Duel"), còn câu nhắc bị cắt ở từng thẻ màu thì mỗi mẩu một nghĩa.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from dichtat.app.card_phrases import translate_phrases
from dichtat.app.mod_text import plain_dates

# Tên Phase giữ tiếng Anh như viết trên lá bài.
SCREEN_LINES = {
    "draw phase": "Draw Phase",
    "standby phase": "Standby Phase",
    "main phase 1": "Main Phase 1",
    "main1 phase": "Main Phase 1",
    "battle phase": "Battle Phase",
    "main phase 2": "Main Phase 2",
    "main2 phase": "Main Phase 2",
    "end phase": "End Phase",
    "standby": "Standby",
    "battle": "Battle",
    "end": "End",
    "select phase to change to": "Chọn Phase muốn chuyển đến",
    "going first": "Đi trước",
    "going second": "Đi sau",
    "please choose to go first or second": "Hãy chọn đi trước hoặc đi sau",
    "finisher rank": "Hạng Finisher",
    "quick-play spell or trap": "Phép Nhanh hoặc Bẫy",
    "effect resolution": "Xử lý hiệu ứng",
    "chain": "Chain",
    "pay": "Trả",
    "cost": "Cost",
    "send": "Gửi",
    "battle damage": "Sát thương chiến đấu",
    "activated spell": "Phép được kích hoạt",
    "activated trap": "Bẫy được kích hoạt",
    "face-up attack position": "Thế công ngửa",
    "face-up defense position": "Thế thủ ngửa",
    "face-down defense position": "Thế thủ úp",
    "main1": "Main 1",
    "main 1": "Main 1",
    "main 2": "Main 2",
    "main2": "Main 2",
    "you are going first": "Bạn đi trước",
    "you are going second": "Bạn đi sau",
    "reveal hand": "Cho xem bài trên tay",
    "team battle": "Đấu đội",
    "currently open": "Đang mở",
    "destroy": "Phá huỷ",
    "manga-style card collection bundles": "Bundle bộ sưu tập lá bài kiểu manga",
    "general": "Chung",
    "on": "Bật",
    "off": "Tắt",
    "auto": "Tự động",
    "manual": "Thủ công",
    "self chain": "Tự Chain",
    "activation order settings": "Thứ tự kích hoạt",
    "display face-down cards as transparent": "Hiện lá úp trong suốt",
    "scenario voice": "Giọng nói cốt truyện",
    "animation": "Hiệu ứng động",
    "recommended": "Đề xuất",
    "summon cut-ins": "Cảnh Triệu hồi",
    "right-hand card list": "Danh sách lá bài bên phải",
    "hide": "Ẩn",
    "how to play": "Cách chơi",
    "how to play/settings": "Cách chơi/Cài đặt",
    "record of gems obtained": "Lịch sử nhận Gem",
    "record of items obtained": "Lịch sử nhận vật phẩm",
    "credit": "Credit",
    "credits": "Credits",
    "lifetime": "Trọn đời",
    "activate a spell card": "Kích hoạt 1 Bài Phép",
    "activate a trap card": "Kích hoạt 1 Bài Bẫy",
    "important notes": "Lưu ý",
    "to shop": "Đến Cửa hàng",
    "duel pass (gold)": "Duel Pass (Gold)",
    "duel pass (normal)": "Duel Pass (Normal)",
    "deck menu": "Menu Deck",
    "list of structure decks": "Danh sách Structure Deck",
    "sample 5 card draw": "Rút thử 5 lá",
    "select regulation": "Chọn luật",
    "export": "Xuất",
    "import": "Nhập",
    "solo": "Chơi đơn",
    "solo mode": "Chơi đơn",
    "special summon animation": "Hiệu ứng động khi Triệu hồi đặc biệt",
    "command placement": "Vị trí nút lệnh",
    "display player name": "Hiện tên người chơi",
    "display effect use icon": "Hiện biểu tượng dùng hiệu ứng",
    "duel field background music settings": "Nhạc nền của sân Duel",
    "window mode": "Chế độ cửa sổ",
    "training & challenges": "Luyện tập & thử thách",
    "time": "Thời gian",
    "don't miss out": "Đừng bỏ lỡ",
    "all rarities": "Mọi độ hiếm",
    "ur": "UR",
    "sr": "SR",
    "r": "R",
    "n": "N",
    "related cards": "Lá bài liên quan",
    "structure deck": "Structure Deck",
    "structure decks": "Structure Deck",
    "structure contents": "Nội dung Structure Deck",
    "crimson powerforce": "Crimson Powerforce",
    "master pack": "Master Pack",
    "item exchange": "Đổi vật phẩm",
    "you will automatically receive an activation confirmation at the timing set on any card": (
        "Game sẽ tự hỏi có kích hoạt không, vào thời điểm đã chọn cho từng lá bài"
    ),
    "display monster summon cut-ins": "Hiện cảnh Triệu hồi quái thú",
    "card case": "Hộp bài",
    "mate": "Mate",
    "deck slot": "Khe Deck",
    "deck slots": "Khe Deck",
    "bookmark slot": "Khe đánh dấu",
    "bookmark slots": "Khe đánh dấu",
    "following": "Đang theo dõi",
    "followers": "Người theo dõi",
    "follow me": "Theo dõi tôi",
    "duel links player": "Người chơi Duel Links",
    "equip a card": "Trang bị 1 lá bài",
    "duel in a rating duel. (counted once per season)": (
        "Tham gia Duel tính điểm. (Mỗi mùa tính một lần)"
    ),
    "bundle deal": "Ưu đãi Bundle",
    "bundle deals": "Ưu đãi Bundle",
    "purchased": "Đã mua",
    "bonus pack": "Gói tặng thêm",
    "secret pack": "Secret Pack",
    "secret packs": "Secret Pack",
    "secret card pack": "Gói bài Secret",
    "featured": "Nổi bật",
    "regular": "Thông thường",
    "card/pack selection": "Chọn lá bài/Gói",
    "challenge": "Thử thách",
    "challenges": "Thử thách",
    "tactical-try deck": "Tactical-Try Deck",
    "duel training": "Luyện tập Duel",
    "duel restart": "Bắt đầu lại Duel",
    "number of crafts dismantled": "Số lá bài đã phân giải",
    "number of crafts generated": "Số lá bài đã chế tạo",
    "cumulative total of cards obtained": "Tổng số lá bài đã nhận",
    "most consecutive login days": "Chuỗi ngày đăng nhập dài nhất",
    "participating": "Đang tham gia",
    "edit standard regulation deck": "Sửa Deck luật tiêu chuẩn",
    "receiving deadline": "Hạn nhận",
    "save duel": "Lưu Duel",
    "ranked duel": "Duel xếp hạng",
    "ranked duels": "Duel xếp hạng",
    "do you want to end your turn?": "Kết thúc lượt của bạn?",
    "waiting for your opponent": "Đang chờ đối thủ",
    "select xyz material(s) to be detached": "Chọn nguyên liệu Xyz để tách ra",
    "duel menu": "Menu Duel",
    "free duel": "Duel tự do",
    "event duel": "Duel sự kiện",
    "rating duels": "Duel tính điểm",
    "enter rating duels": "Vào Duel tính điểm",
    "copy from my deck": "Chép từ Deck của tôi",
    "master duel proficiency test": "Bài kiểm tra trình độ Master Duel",
    "rank up": "Lên hạng",
    "grade": "Grade",
    "rookie": "ROOKIE",
    "bronze": "BRONZE",
    "silver": "SILVER",
    "gold": "GOLD",
    "platinum": "PLATINUM",
    "diamond": "DIAMOND",
}
_RANKS = "ROOKIE|BRONZE|SILVER|GOLD|PLATINUM|DIAMOND|MASTER"
_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"Turn (\d+)", re.I), r"Lượt \1"),
    (re.compile(r"(\d+) Following", re.I), r"Đang theo dõi \1"),
    (re.compile(r"(\d+) Followers?", re.I), r"\1 người theo dõi"),
    (re.compile(r"Receiving Deadline:? (\d+) day\(s\) left", re.I), r"Hạn nhận: còn \1 ngày"),
    (re.compile(r"Past (\d+) Ranks", re.I), r"\1 hạng gần nhất"),
    (re.compile(r"Draw (\d+) cards?", re.I), r"Rút \1 lá bài"),
    (
        re.compile(rf"(\d+) more Duels? until ({_RANKS}) Tier (\d+)", re.I),
        r"Còn \1 Duel nữa để lên \2 Bậc \3",
    ),
    (re.compile(rf"NEXT ({_RANKS}) Tier (\d+)", re.I), r"Tiếp theo: \1 Bậc \2"),
    (re.compile(rf"({_RANKS}) Tier (\d+)", re.I), r"\1 Bậc \2"),
    (
        re.compile(r'New (Selection Pack|Structure Deck) (".{2,60}") is here', re.I),
        r"\1 mới \2 đã có mặt",
    ),
    (re.compile(r"In (\d+) ?h ?Unlocked", re.I), r"Mở sau \1 giờ"),
    (re.compile(r"In (\d+) ?d ?Unlocked", re.I), r"Mở sau \1 ngày"),
    (re.compile(r"In (\d+) ?m ?Unlocked", re.I), r"Mở sau \1 phút"),
    (re.compile(r"(\d+\+\d+ URs)"), r"\1"),
    (re.compile(r"Implemented (?:at|on) (.+)", re.I), r"Áp dụng từ \1"),
    (re.compile(r'Check out (".{2,60}") as well', re.I), r"Xem thêm \1 nữa nhé"),
    (re.compile(r"New Year Special Collection (\d+)", re.I), r"Bộ sưu tập đặc biệt Năm mới \1"),
    (
        re.compile(r"At least (\d+) (Super|Ultra) Rare guaranteed in (\d+) Packs", re.I),
        r"Chắc chắn có ít nhất \1 \2 Rare trong \3 Gói",
    ),
    (re.compile(r"\((\d+\+\d+) URs guaranteed\)", re.I), r"(Chắc chắn có \1 UR)"),
    (re.compile(r"(.{1,40}) has selected Going First", re.I), r"\1 đã chọn đi trước"),
    (re.compile(r"(.{1,40}) has selected Going Second", re.I), r"\1 đã chọn đi sau"),
    (re.compile(r"(\d+) LP Held", re.I), r"Đang giữ \1 LP"),
)
_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_MONTH = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"
# "29 Dec 11:00": phải có giờ theo sau, để "2 May" trong câu thường không thành ngày.
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}}) ({_MONTH})[a-z]*\.?(?=,? \d{{1,2}}:\d{{2}})")


def screen_dates(text: str) -> str:
    """ "29 Dec 11:00 - 04 Jan 10:59" -> "29/12 11:00 - 4/1 10:59"."""
    return _DAY_MONTH.sub(lambda m: f"{int(m[1])}/{_MONTHS[m[2].lower()]}", text)


def screen_line(text: str) -> str | None:
    """Bản dịch có sẵn của một nhãn hay một dòng màn hình. None khi chưa có."""
    lines = text.strip().split("\n")
    body = " ".join(x.strip() for x in lines)
    bare = body.rstrip(".!:")
    tail = body[len(bare) :]
    if (vi := SCREEN_LINES.get(bare.lower())) is not None:
        if bare.isupper() and bare.upper() != vi.upper():
            vi = vi.upper()
        # Nhãn xếp nhiều dòng ("Face-Up / Defense / Position"): ngắt đôi cho vừa ô.
        if len(lines) > 1 and " " in vi:
            words = vi.split()
            half = (len(words) + 1) // 2
            vi = " ".join(words[:half]) + "\n" + " ".join(words[half:])
        return vi + tail
    for pattern, out in _PATTERNS:
        if m := pattern.fullmatch(bare):
            return plain_dates(screen_dates(m.expand(out))) + tail
    dated = screen_dates(body)
    if dated != body and not re.search(r"[^\W\d_]", dated):
        return dated
    return None


# ----- câu nhắc có thẻ màu -----
_SPAN = re.compile(r"<(c|color)(=[^<>]*)?>([^<>]*)</\1>")
_ANY_TAG = re.compile(r"</?(?:c|color)(?:=[^<>]*)?>")
_INSIDE = {
    "card": "lá bài",
    "cards": "lá bài",
    "card(s)": "lá bài",
    "monster": "quái thú",
    "monster(s)": "quái thú",
    "xyz material": "nguyên liệu Xyz",
    "xyz material(s)": "nguyên liệu Xyz",
    "graveyard": "Mộ",
    "gy": "Mộ",
    "deck": "Deck",
    "extra deck": "Extra Deck",
    "hand": "tay",
    "field": "sân",
    "activated": "được kích hoạt",
    "activate": "kích hoạt",
    "chain": "Chain",
    "spell": "Phép",
    "trap": "Bẫy",
}
# Câu nhắc gặp thật trong game, dịch bằng tay. X1Z, X2Z là chữ trong thẻ theo thứ tự.
_PROMPTS = {
    "select the x1z to send to the x2z.": "Chọn X1Z để gửi vào X2Z.",
    "select the x1z to add from your x2z to your x3z.": (
        "Chọn X1Z để thêm từ X2Z của bạn lên X3Z."
    ),
    "select x1z to be detached.": "Chọn X1Z để tách ra.",
    "select x1z to be detached": "Chọn X1Z để tách ra.",
}


def _inside(text: str) -> str | None:
    """Cụm tiếng Việt cho chữ trong một thẻ. None khi không chắc."""
    low = text.strip().lower()
    if (vi := _INSIDE.get(low)) is not None:
        return vi
    if text[:1] in '"“' or not re.search(r"[a-z]", text):  # tên lá, số, chữ hoa hết
        return text
    found = translate_phrases(text, lambda masked: masked)
    return found if found.lower() != low else None


# Mọi thẻ TextMesh Pro: <color=#FFF400>, <size=120%>, <style=notice1>, <b>...
_TMP_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
_TMP_RUN = re.compile(r"((?:<[a-zA-Z][^<>]*>)+)([^<>]+)((?:</[^<>]+>)+)")


def _tagged_line(text: str) -> str | None:
    """Câu có sẵn bản dịch nhưng một phần nằm trong thẻ, kể cả nhiều thẻ lồng nhau. Trả thẻ về chỗ
    chữ đó trong bản dịch; không tìm thấy chỗ thì bỏ thẻ, thà mất màu còn hơn sai nghĩa."""
    if not _TMP_TAG.search(text):
        return None
    vi = screen_line(_TMP_TAG.sub("", text))
    runs = _TMP_RUN.findall(text)
    if vi is None or len(runs) != 1:
        return vi
    opening, inner, closing = runs[0]
    if _TMP_TAG.sub("", text).strip() == inner.strip():
        return opening + vi + closing
    part = screen_line(inner) or _inside(inner) or ""
    at = vi.lower().find(part.lower()) if part else -1
    if at < 0:
        return vi
    end = at + len(part)
    return vi[:at] + opening + vi[at:end] + closing + vi[end:]


def translate_prompt(text: str, translate: Callable[[str], str]) -> str:
    """Dịch cả câu nhắc một lượt, chữ trong thẻ màu được che rồi trả về đúng thẻ.

    Rỗng khi không có thẻ, thẻ lồng nhau, chữ trong thẻ chưa biết hay model làm rơi mã: nơi gọi
    dùng cách cũ."""
    if (ready := _tagged_line(text)) is not None:
        return ready
    spans: list[str] = []
    known = True

    def hide(m: re.Match[str]) -> str:
        nonlocal known
        # Chữ trong ngoặc kép là tên lá: giữ nguyên.
        named = text[: m.start()].endswith(('"', "“"))
        vi = m[3] if named else _inside(m[3])
        known = known and vi is not None
        spans.append(f"<{m[1]}{m[2] or ''}>{vi}</{m[1]}>")
        return f"X{len(spans)}Z"

    masked = _SPAN.sub(hide, text)
    if not spans or not known or _ANY_TAG.search(masked):
        return ""
    body = " ".join(masked.split())
    out = _PROMPTS.get(body.lower()) or same_terms(text, translate(masked))
    if sorted(int(n) for n in re.findall(r"X(\d+)Z", out)) != list(range(1, len(spans) + 1)):
        return ""
    # "X is activated": "là được kích hoạt" đọc không ra tiếng Việt.
    for i, span in enumerate(spans, 1):
        if "được kích hoạt" in span:
            out = out.replace(f"là X{i}Z", f"đã X{i}Z")
    return re.sub(r"X(\d+)Z", lambda m: spans[int(m[1]) - 1], out)


# ----- một cách gọi trên mọi màn hình -----
# (có trong câu gốc, model viết, cách viết chung)
_TERMS = tuple(
    (re.compile(source, re.I), re.compile(rf"(?<!\w)(?:{said})(?!\w)", re.I), right)
    for source, said, right in (
        (r"\bdecks?\b", "bộ bài", "Deck"),
        (r"\b(?:graveyard|GY)\b", "nghĩa địa|nghĩa trang", "Mộ"),
        (r"\bduel", "(?:trận |cuộc )?đấu tay đôi|quyết đấu", "Duel"),
        (r"\bfield\b", "lĩnh vực|sân trường|chiến trường|trường(?= Duel)", "sân"),
        (r"\blevel", "cấp độ|mức độ", "Cấp"),
        (r"\bdestroy", "phá hủy", "phá huỷ"),
        (r"\branks?\b", "thứ hạng|cấp bậc|hàng ngũ", "hạng"),
        (r"\banimations?\b.*\bplay\b", "chơi", "phát"),
        (r"\breset\b", "thiết lập lại", "đặt lại"),
        (r"\bSet$", "thiết lập", "Set"),
        (r"\bStructure Deck", "cấu trúc (?:deck|bộ bài)", "Structure Deck"),
        (r"\bManga-Style\b", "manga-stey", "Manga-Style"),
        (r"\bmenu\b", "thực đơn", "Menu"),
        (r"\banimation", "hoạt hình", "hiệu ứng động"),
        (r"\(Gold\)", r"(?<=\()vàng(?=\))", "Gold"),
        (r"\bgrade\b", "lớp", "Grade"),
        (r"\beffects?\b", "(?<!bị )ảnh hưởng|tác dụng", "hiệu ứng"),
    )
)
_YOU = re.compile(r"\byou(?:r|rs|rself)?\b", re.I)
_RANK_VI = {
    "ROOKIE": "tân binh",
    "BRONZE": "đồng",
    "SILVER": "bạc",
    "GOLD": "vàng",
    "PLATINUM": "bạch kim",
    "DIAMOND": "kim cương",
}


# Dấu thanh đặt ở chữ sau ("tuỳ", "hoá") hay chữ trước ("tùy", "hóa") đều gặp trong bản dịch:
# trong game chỉ dùng kiểu đặt trước. "quý" giữ nguyên vì "qu" là phụ âm.
_EARLY_TONE = {
    late: early
    for lates, earlys in (
        ("oà oá oả oã oạ", "òa óa ỏa õa ọa"),
        ("oè oé oẻ oẽ oẹ", "òe óe ỏe õe ọe"),
        ("uỳ uý uỷ uỹ uỵ", "ùy úy ủy ũy ụy"),
    )
    for late, early in zip(lates.split(), earlys.split(), strict=True)
}
_LATE_TONE = re.compile(rf"(?<!q)(?:{'|'.join(_EARLY_TONE)})\b", re.I)


def _early_tone(m: re.Match[str]) -> str:
    early = _EARLY_TONE[m[0].lower()]
    return "".join(e.upper() if c.isupper() else e for c, e in zip(m[0], early, strict=True))


def safe_letters(vi: str) -> str:
    """Bahnschrift thiếu đúng một chữ tiếng Việt là "ỷ" thường, trong game hiện thành ô vuông. Viết
    theo kiểu khác cũng đúng chính tả: phá hủy, quỉ, kỉ niệm, tỉ lệ."""
    return _LATE_TONE.sub(_early_tone, vi).replace("ỷ", "ỉ")


def same_terms(source: str, vi: str) -> str:
    """Thống nhất cách gọi trong bản dịch: Deck, Mộ, Duel, sân, bạn, Cấp, Bậc, tên hạng."""

    def keep_case(right: str) -> Callable[[re.Match[str]], str]:
        return lambda m: right[:1].upper() + right[1:] if m[0][:1].isupper() else right

    for has, said, right in _TERMS:
        if has.search(source):
            vi = said.sub(keep_case(right), vi)
    vi = re.sub(r"(?<=\w) ?\(s\)", "", vi)
    vi = re.sub(r'"(?=đã )', '" ', vi)  # '"Tên lá"đã được chọn'
    vi = re.sub(r"\bKiểm tra (.{2,60}?) là tốt\b", r"Xem thêm \1 nữa nhé", vi)
    vi = re.sub(r"\b(\d) ?\+ ?(\d) URS\b", r"\1+\2 UR", vi)
    vi = re.sub(r"\((\d\+\d) URs? (?:được )?đảm bảo\)", r"(Chắc chắn có \1 UR)", vi)
    if _YOU.search(source):
        # "anh ấy" là người thứ ba, "tiếng Anh" là tiếng.
        vi = re.sub(r"(?<!tiếng )(?<!\w)([Aa]nh|[Cc]ậu)(?!\w)(?! ấy| ta| hùng)",
                    lambda m: "Bạn" if m[1][0].isupper() else "bạn", vi)  # fmt: skip
    if re.search(r"\bTier\b", source, re.I):
        words = "tầng|bậc" if re.search(r"\blevel\b", source, re.I) else "tầng|bậc|cấp"
        vi = re.sub(rf"(?<!\w)(?:{words})(?= \d)", "Bậc", vi, flags=re.I)
    for rank, said in _RANK_VI.items():
        # Chỉ khi câu gốc viết hoa hết: "Gold" đứng riêng còn là vàng thật.
        if re.search(rf"\b{rank}\b", source):
            vi = re.sub(rf"(?<!\w){said}(?!\w)", rank, vi, flags=re.I)
    # Một kiểu đặt dấu: nút "Huỷ" cạnh "Phá huỷ" trên lá bài.
    return vi.replace("hủy", "huỷ").replace("Hủy", "Huỷ").replace("HỦY", "HUỶ")
