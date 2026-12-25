"""Tiếng lóng, chữ viết tắt trong khung chat game.

Model nhỏ chạy trên máy để nguyên hoặc dịch theo mặt chữ (gemma4 E2B, đo 25/12): "brb" thành
"tạm biệt", "he is throwing" thành "anh ấy đang ném", "推塔" (đẩy trụ) thành "Xây tháp". Khi
dòng cần dịch có tiếng lóng, app viết lại cho đầy đủ hoặc gửi kèm nghĩa; dòng chỉ gồm tiếng lóng thì
dịch thẳng bằng bảng.

- SURE: không trùng từ thường, luôn dùng.
- WHOLE: chỉ là tiếng lóng khi đứng một mình cả dòng ("おつ" có trong "おつり").
- CHAT: có nghĩa thường ("throwing", "top"), chỉ dùng khi dòng chắc chắn là chat: có tiếng lóng
  trong SURE, mở đầu bằng tên kênh ("[Team]", "[队伍]"), hoặc có dạng "tên: câu" khi dòng khác
  quanh đó là chat.

Bảng tự soạn. Cách chia câu nguyên và từ trong câu học từ tibrusjer/cs2-chat-translator (MIT),
kho đó cũng gợi ý vài mục tiếng Trung.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

# Mỗi dòng: nghĩa tiếng Việt | các cách viết | cách nói đầy đủ (nếu có). Chữ Latinh so nguyên từ,
# không phân biệt hoa thường. Có cách nói đầy đủ thì app thay vào câu trước khi dịch: model nhỏ hay
# bỏ qua nghĩa gửi kèm ("oom" vẫn để nguyên), còn "out of mana" thì dịch đúng.
SURE = """
trận hay lắm | gg; ggs | good game
trận hay, chơi tốt lắm | gg wp; ggwp; wp gg; gg/wp | good game, well played
trận này dễ ợt | ggez; gg ez | good game, that was too easy
chơi tốt lắm | wp | well played
chúc may mắn, chơi vui | gl hf; glhf | good luck, have fun
rời máy một lát | afk | away from keyboard
quay lại ngay | brb | be right back
đang tới | omw | on my way
đang tìm | lf | looking for
tìm nhóm | lfg | looking for a group for
tìm thêm người | lfm | looking for more players:
muốn mua | wtb | want to buy
muốn bán | wts | want to sell
muốn đổi | wtt | want to trade
hết mana | oom | out of mana
cảm ơn | ty; thx; tyvm; tysm | thank you
cảm ơn | ㄱㅅ; ㄳ | 감사합니다
không có gì | np | no problem
xin lỗi | sry; srry | sorry
làm ơn | pls; plz | please
bó tay | smh
đầu hàng lúc phút | ff at | surrender at minute
gà | noob; n00b
gà | noobs; n00bs
cao thủ dùng nick phụ | smurf | pro player on a second account
phá game | griefing | sabotaging the team
kẻ phá game | griefer | team saboteur
úp sọt | gank; ganks; ganking
bị úp sọt | ganked
người đi rừng | jungler; 打野; 정글러
chào | ㅎㅇ | 안녕하세요
xin lỗi | ㅈㅅ | 죄송해요
vất vả rồi | ㅅㄱ; ㅅㄱㅇ | 수고하셨습니다.
đi thôi | ㄱㄱ; ㄱㄱㄱ | 가자
không | ㄴㄴ | 안 돼
ừ | ㅇㅇ | 응
haha | ㅋㅋ; ㅋㅋㅋ; ㅋㅋㅋㅋ; ㅎㅎ
đánh tổng | 한타
gánh | 버스 태워
tìm nhóm | 求组; 求組
chơi chung nhóm | 开黑; 開黑
đẩy trụ | 推塔
gánh, kéo qua | 带带我; 帶帶我
gian lận | 开挂; 開掛; 外挂; 外掛
người treo máy | 挂机狗
hại đồng đội | 坑队友; 坑隊友
"""

WHOLE = """
vất vả rồi | おつ; 乙; 乙です; おつです; おつおつ
mong giúp đỡ | よろ; よろです
"""

CHAT = """
đường giữa | mid | mid lane
đường trên | top | top lane
đường dưới | bot | bottom lane
đường giữa | 미드; 中路
đường trên | 탑; 上路
đường dưới | 바텀; 下路
rừng | jungle; 정글
nạp mạng cho địch | feeding | dying over and over
nạp mạng cho địch | feed | keep dying
cố tình thua | throwing | losing on purpose
gánh đội | carry; carried; carrying; 캐리
quá mạnh | op | overpowered
địch đang tới | inc | enemies incoming
hồi sinh | res; rez | a resurrection
nhắn riêng | pst; pm me | send me a private message
nhắn riêng | pm | private message
sát thương | dps
hồi máu | heal; heals; 힐; 回復
người hồi máu | healer; 奶妈; 奶媽
đầu hàng | ff | surrender
đẩy đường | push
lật kèo | clutch
giảm sức mạnh | nerf
tối nay | tn | tonight
cây gậy | staff
quá đỉnh | 666; 6666
haha | 草; www; ｗｗｗ
treo máy | 挂机; 掛機; 잠수
đừng nạp mạng nữa | 别送了; 別送了 | 别再送死了
hại đồng đội quá | 太坑了
cao thủ | 大佬
người lạ ghép ngẫu nhiên | 野良
lần đầu chơi | 初見
thoát game | 落ちます
"""

# "[Team] Kira: ..."; không có tên và dấu hai chấm thì có thể là chữ khác trong ngoặc.
_CHANNEL = re.compile(
    r"\s*[\[(【<](?:team|all|party|guild|raid|world|trade|global|general|say|squad|clan|whisper|local|"
    r"队伍|隊伍|世界|公会|公會|附近|综合|全部|팀|전체|파티|길드|일반|チーム|全体|パーティー?|ギルド)[\])】>]"
    r"(?=[^:：]{1,24}[:：])",
    re.IGNORECASE,
)


_NOT_IF = (
    r"(?!\s+(?:i|you|he|she|it|we|they|the|a|an|this|that|these|those|there|my|your|his|her|its|our|"
    r"their|not|only|so|any|anyone|someone|no|nobody|what|all|one|everyone|everything)\b)"
)


def _pattern(word: str) -> re.Pattern[str]:
    body = r"\s+".join(re.escape(w) for w in word.split())
    if word == "lf":  # OCR hay đọc "If you..." thành "lf you..."
        body += _NOT_IF
    if word.isascii() and len(word) == 2:  # "Ty" là tên người, "ty" và "TY" là cảm ơn
        upper = word.upper() + (_NOT_IF if word == "lf" else "")
        return re.compile(rf"(?<![A-Za-z0-9'’])(?:{body}|{upper})(?![A-Za-z0-9'’])")
    if word.isascii():
        return re.compile(rf"(?<![A-Za-z0-9'’]){body}(?![A-Za-z0-9'’])", re.IGNORECASE)
    if re.fullmatch(r"[ㄱ-ㅎㅏ-ㅣ]+", word):  # ㅎㅇ trong ㅎㅇㅋ là chữ khác
        return re.compile(rf"(?<![ㄱ-ㅎㅏ-ㅣ]){body}(?![ㄱ-ㅎㅏ-ㅣ])")
    return re.compile(body)


@dataclass(frozen=True, slots=True)
class _Row:
    src: str
    pattern: re.Pattern[str]
    vi: str
    full: str  # cách nói đầy đủ, "" = chỉ gửi kèm nghĩa


def _read(table: str) -> list[_Row]:
    rows: list[_Row] = []
    for line in table.strip().splitlines():
        vi, words, full, *_ = (*(cell.strip() for cell in line.split(" | ")), "")
        rows += [_Row(w, _pattern(w), vi, full) for w in (x.strip() for x in words.split(";"))]
    return sorted(rows, key=lambda row: -len(row.src))


_SURE = _read(SURE)
_CHAT = _read(CHAT)
# "Bob: he is throwing"
_NAMED = re.compile(r"\s*[^\s:：]{2,20}(?:\s[^\s:：]{1,20})?\s*[:：]\s*\S")
_NOT_ALONE = ("lf", "ff at", "带带我", "帶帶我")
_WHOLE = {row.src: row.vi for row in (*_read(WHOLE), *_SURE) if row.src not in _NOT_ALONE}
_END = re.compile(r"[\s!.~！。～]+$")


def _sure(text: str) -> bool:
    return _CHANNEL.match(text) is not None or any(row.pattern.search(text) for row in _SURE)


def is_chat(text: str, around: Iterable[str] = ()) -> bool:
    """Dòng chắc chắn là chat game. around: các dòng khác vừa hiện quanh đó."""
    return _sure(text) or (_NAMED.match(text) is not None and any(_sure(t) for t in around))


def slang_translation(text: str, glossary: Iterable[str] = ()) -> str | None:
    """Bản dịch của dòng chỉ gồm một câu lóng ("gg wp", "ㅈㅅ"), hoặc None."""
    word = " ".join(_END.sub("", text).split()).lower()
    vi = _WHOLE.get(word)
    if vi is None or word in {g.strip().lower() for g in glossary}:
        return None
    return vi


def explain_slang(
    texts: Sequence[str], around: Iterable[str] = (), skip: Iterable[str] = (), limit: int = 12
) -> tuple[list[str], list[str]]:
    """(các dòng với tiếng lóng viết đầy đủ, nghĩa của phần còn lại dạng "gốc => nghĩa").

    Dòng không phải chat trả lại y nguyên. around: các dòng vừa hiện trước đó. skip: khóa từ điển
    của hồ sơ, những từ đó để từ điển lo.
    """
    skipped = {s.strip().casefold() for s in skip}
    near = [*texts, *around]
    out: list[str] = []
    notes: dict[str, None] = {}
    for text in texts:
        if not is_chat(text, near):
            out.append(text)
            continue
        channel = _CHANNEL.match(text)
        head = channel.group() if channel else ""
        rest = text[len(head) :]
        fulls: list[str] = []
        for row in (*_SURE, *_CHAT):
            if row.src.casefold() in skipped or not row.pattern.search(rest):
                continue
            if row.full:  # đánh dấu chỗ thay, để không tìm tiếng lóng trong chữ vừa thay
                rest = row.pattern.sub(f"\x00{len(fulls)}\x00", rest)
                fulls.append(row.full)
            elif not any(row.src in note.split(" => ")[0] for note in notes):
                notes[f"{row.src} => {row.vi}"] = None
        for i, full in enumerate(fulls):
            rest = rest.replace(f"\x00{i}\x00", full)
        out.append(head + rest)
    return out, list(notes)[:limit]
