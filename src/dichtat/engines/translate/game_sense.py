"""Bản dịch nháp hiểu từ trong game theo nghĩa của game, không theo nghĩa thường ngày.

Bộ dịch nhanh học từ sách báo và web, nên "Do you want to quit without saving?" thành "nghỉ việc
mà không tiết kiệm", "The boss drops rare loot" thành "Ông chủ thả...", "Throw away one hand" (bỏ
một lá bài) thành "vứt đi một tay". Model nhỏ không có ngữ cảnh để tự chọn, nên sửa ở ba chỗ:

1. trước khi dịch: từ Nhật, Hàn nhiều nghĩa đổi sang từ chỉ có một nghĩa (`clear_source`);
2. câu tiếng Anh (câu gốc, hoặc bước giữa của tiếng Nhật, Hàn, Trung): "clear the stage" thành
   "complete the level" (`clear_english`);
3. sau khi dịch: chữ tiếng Việt sai nghĩa đổi thành đúng nghĩa (`fix_vietnamese`), chỉ khi câu
   tiếng Anh có đúng từ đó và có dấu hiệu của game.

Mỗi luật phải có dấu hiệu đi kèm ngay trong câu ("boss" cần "defeat", "raid"...). Từ đứng một mình
hay câu nói được cả hai nghĩa ("Join the party?") thì để nguyên. Bản dịch chính (Gemini, Ollama)
hiểu ngữ cảnh nên không qua đây.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import NamedTuple

from dichtat.engines.translate import game_terms

_I = re.IGNORECASE


class _Fix(NamedTuple):
    english: re.Pattern[str]  # câu tiếng Anh phải khớp
    unless: re.Pattern[str] | None  # khớp cái này thì thôi: câu nói nghĩa thường ngày
    wrong: re.Pattern[str]
    right: str


def _fix(english: str, wrong: str, right: str, unless: str = "") -> _Fix:
    return _Fix(
        re.compile(english, _I),
        re.compile(unless, _I) if unless else None,
        re.compile(rf"(?<!\w)(?:{wrong})(?!\w)", _I),
        right,
    )


# Từ Nhật, Hàn -> cách nói khác cùng nghĩa mà model hiểu đúng.
_SOURCE: dict[str, list[tuple[re.Pattern[str], str]]] = {
    lang: [(re.compile(a), b) for a, b in rules]
    for lang, rules in {
        "ja": [
            (
                r"パーティー?(?=メンバー|リーダー|編成|から(?:抜|外|離)|が全滅|(?:が|は)満員)",
                "チーム",
            ),
            (r"パーティー?(?:が|は)(?:いっぱい|一杯|満杯)", "チームは満員"),
            (r"会心率", "クリティカルヒット率"),
            (r"会心の一撃", "クリティカルヒット"),
            (r"手札を(?=[0-9０-９一二三四五]+枚)", "手札からカードを"),
            (r"手札を(?=捨て)", "手札のカードを"),
        ],
        "ko": [
            (
                r"파티(?=원|장(?![가-힣])| ?(?:멤버|초대|모집|구성)"
                r"|[가는] (?:가득|꽉|전멸)|에서 (?:나|탈퇴|추방))",
                "팀",
            ),
            (r"(?<![가-힣])패를 (?=[0-9]+ ?장)", "손에서 카드를 "),
            (r"(?<![가-힣])패를 (?=버[려리린])", "손에 있는 카드를 "),
            (r"출석 ?보상", "출석 보너스"),
            (r"귀속 ?아이템", "계정에 묶인 아이템"),
        ],
    }.items()
}

for _lang, _rules in game_terms.SOURCE.items():
    _SOURCE[_lang] += [(re.compile(a), b) for a, b in _rules]

# Câu tiếng Anh -> câu tiếng Anh dễ dịch hơn. Tránh đổi khi câu nói về sân khấu, tiệc, đảng thật.
_ENGLISH: list[tuple[re.Pattern[str], str]] = [
    (re.compile(a, _I), b)
    for a, b in [
        (r"\bstage clear(ed)?\b", "level completed"),
        (r"\b(your|the) party(?= (?:is|was) (?:already )?full\b)", r"\1 team"),
        (
            r"\bparty(?= (?:members? (?:has|have) (?:died|fallen|been revived)|finder|chat|"
            r"size)\b)",
            "team",
        ),
        (r"\b(your|the) party(?= (?:has been|was|were) (?:wiped out|defeated)\b)", r"\1 team"),
        (r"\bcritical strike\b", "critical hit"),
        (
            r"\b(skill|ability|spell)(s)? (is|are) (?:cooling down|cool down|in (?:a )?cool ?time|"
            r"waiting for reuse)\b",
            r"\1\2 \3 on cooldown",
        ),
    ]
]

_ORDINARY_SAVE = (
    r"\b(?:money|cash|dollars?|euros?|yen|costs?|time|energy|electricity|water|fuel|gas|power|"
    r"space|bank|savings|"
    r"tax(?:es)?|price|buy|small change|discount|up to|life|lives|world|people|him|her|me|"
    r"us|them|for a|penny)\b"
)
_CARD_GAME = (
    r"\b(?:deck|discard|shuffle|graveyard|trap card|spell card|summon|this card's|"
    r"draw (?:a|an|one|two|three|[0-9]+|another) cards?|"
    r"card(?:s|'s)? effects?|cards? (?:in|from|to) (?:your|the|his|her|their|my) hand)\b"
)
_FIGHT = (
    r"\b(?:defeat|raid|dungeon|loot|spawn(?:s|ed)?|respawn|mini-?boss|boss (?:fight|battle|room|"
    r"level|stage|hp|phase|rush|monster|attack|drops?)|final boss|world boss|(?:first|second|third|"
    r"fourth|last|next|secret|optional) boss|boss of (?:this|the) (?:level|stage|dungeon|floor)|"
    r"hp|monsters?|enem(?:y|ies)|quest|pull the boss)\b"
)

_VIETNAMESE = [
    # Lưu game. "tiết kiệm" chỉ sai khi thứ được "save" là trò chơi, thay đổi, dữ liệu.
    _fix(
        r"\bsav(?:e|es|ed|ing)\b.*\b(?:game|progress|file|data|slot|changes|settings|map|quit|"
        r"exit|menu)\b|\b(?:quit|exit|leav(?:e|ing)|load|last|current|auto|delete)\b.*"
        r"\bsav(?:e|es|ed|ing)\b|\bwithout saving\b|^(?:do you want to |"
        r"would you like to )?save(?: now)?\W*$",
        "tiết kiệm",
        "lưu",
        _ORDINARY_SAVE,
    ),
    # "cứu" (cứu người) cần dấu hiệu chặt hơn: "Your progress has been saved".
    _fix(
        r"\b(?:game|progress|files?|data|settings|changes)\b.{0,20}\bsaved\b|"
        r"\bsav(?:e|ed|ing) (?:the |your |this |my )?(?:game|progress|file|data|settings|"
        r"changes)\b|"
        r"^(?:do you want to |would you like to )?save(?: now)?\W*$",
        "cứu",
        "lưu",
        _ORDINARY_SAVE,
    ),
    _fix(r"\bquit\b.*\bsav(?:e|ing)\b|\bquit (?:the|this) game\b", "nghỉ việc|bỏ việc", "thoát"),
    _fix(
        r"\bboss(?:es)?\b.*" + _FIGHT + "|" + _FIGHT + r".*\bboss(?:es)?\b",
        "(?:tên |các )?(?:ông chủ|sếp|đại ca|ông trùm)",
        "trùm",
        r"\b(?:my|your|his|her|our|their) boss\b|\bboss (?:said|told|asked|says|wants)\b|"
        r"\b(?:office|company|job|salary|fired|mafia)\b",
    ),
    # Máu, sát thương.
    _fix(r"\blife points?\b", "điểm (?:cuộc )?sống|điểm cuộc đời|điểm đời", "điểm sinh mệnh"),
    _fix(
        r"\b(?:health points?|health (?:bar|potion|regen\w*|multiplier)|max(?:imum)? health|"
        r"[0-9]+%? (?:of )?(?:\w+ )?health|"
        r"restores? (?:some |all |full )?health|your health is low|(?:unit|enemy|block|"
        r"boss|city|base)(?:'s)? health)\b",
        "sức khỏe|sức khoẻ|y tế",
        "máu",
        r"\b(?:insurance|care|public|mental|ministry|doctor|benefits?|department)\b",
    ),
    _fix(r"^deals?\b.*\bdamage\b", "(?:các )?giao dịch", "gây"),
    _fix(
        r"\b(?:deal(?:s|t|ing)?|inflict(?:s|ed|ing)?) (?:[\w%+-]+ ){0,4}damage\b|"
        r"\b(?:max|bonus|splash|fall|less|more|increased|reduced|melee|ranged|magic|"
        r"physical|critical|poison|fire|weapon|unit|"
        r"building|attack|base|area) damage\b|\b[0-9]+%? (?:\w+ )?damage\b|"
        r"\bdamage (?:multiplier|boost|resist\w*|reduction|bonus|taken|per (?:second|hit|turn))\b",
        "(?:mức |những |các )?(?:thiệt hại|hư hỏng|hư hại|tổn thương)",
        "sát thương",
        r"\b(?:insurance|repair|storm|flood|earthquake|typhoon|hurricane|lawsuit|court|dollars?|"
        r"deal of|store|car|house|crops?|property|brain|economy|forest)\b|\bfire damage to\b",
    ),
    # Chí mạng, chiêu cuối, hồi chiêu.
    _fix(
        r"\bcritical (?:hit |strike )?(?:rates?|chances?|probability|odds)\b|"
        r"\b(?:rates?|chances?) of (?:a )?critical hits?\b",
        r"(?:(?:tỷ|tỉ) lệ|cơ hội|xác suất|khả năng)(?: cược)?(?: của|"
        r" có)?(?: một)?(?: (?:cú |đòn )?"
        r"(?:hit|đánh|đánh trúng|tấn công|trúng))? (?:quan trọng|nghiêm trọng|tới hạn|"
        r"trúng đầu|đầu)",
        "tỷ lệ chí mạng",
    ),
    _fix(
        r"\bcritical hits?\b",
        "(?:cú |đòn )?(?:hit|đánh|đánh trúng|tấn công|trúng|va chạm) "
        "(?:quan trọng|nghiêm trọng|tới hạn|chỉ trích)",
        "đòn chí mạng",
    ),
    _fix(
        r"\bcritical damage\b.*(?:%|increas|bonus|\bby\b)|(?:%|increas|bonus).*\bcritical damage\b",
        "sát thương (?:quan trọng|nghiêm trọng|tới hạn)",
        "sát thương chí mạng",
    ),
    _fix(
        r"\b(?:your|the|my) ultimate(?=\W*$| (?:is|to|on|now|and|for)\b)|^ultimate (?:is )?ready\b",
        "tối thượng|tối hậu|(?:điều )?cuối cùng",
        "chiêu cuối",
    ),
    _fix(r"\bcooldowns?\b", "hạ nhiệt|làm mát|cooldown|thời gian chờ đợi", "hồi chiêu"),
    # Lá bài.
    _fix(
        _CARD_GAME
        + r".*\bcards?\b|\bcards?\b.*"
        + _CARD_GAME
        + r"|\b(?:throw|remove|take|draw|play)\b.*\bcards?\b.*\bhand\b",
        "tấm thiệp|thiệp|(?:tấm )?thẻ(?: bài)?",
        "lá bài",
        r"\b(?:credit|bank|id|birthday|business|report) cards?\b|\b(?:pen|pencil|paper)\b",
    ),
    _fix(
        r"\b(?:cards?|summon|discard|deck)\b.*\bfrom (?:your|the) hand\b",
        "(?:từ|khỏi) (?:bàn )?tay(?: của)?(?= (?:bạn|anh|cô|mình))",
        "từ trên tay",
    ),
    _fix(
        r"\b(?:shuffle|deck)\b.*\b(?:shuffle|deck|cards?)\b",
        "boong tàu|boong",
        "bộ bài",
        r"\b(?:ship|boat|sea|sail|captain)\b",
    ),
    # Lượt đi: "Gold per turn".
    _fix(r"\b(?:per|this|each|every|next|[0-9]+) turns?\b", "lần lượt", "lượt"),
    # Phong ấn, rương, băng đạn, phím bấm.
    _fix(
        r"\b(?:break|broke|broken|breaking|unlock|undo|untie|release|ancient|magic|demon|evil|"
        r"power)\b.*\bseals?\b|\bseals?\b.*\b(?:broken|unlocked|undone|released|untied|"
        r"lifted|demon|"
        r"evil|power|curse)\b",
        "con dấu",
        "phong ấn",
        r"\b(?:letter|envelope|document|contract|package|bottle|armou?r|wax|company|"
        r"official|tape|lid|jar)\b",
    ),
    _fix(
        r"\b(?:open(?:s|ed|ing)?|treasure|locked|loot|unlock|golden|wooden|search)\b.*\bchests?\b|"
        r"\bchest is (?:locked|empty|a mimic)\b",
        "cái ngực|ngực",
        "rương",
        r"\b(?:pain|heart|hair|muscles?|breath\w*|wound|surgery|doctor|shirt|lungs?|arms|bullet)\b",
    ),
    _fix(
        r"\b(?:reload|ammo|bullets?|rounds?|gun|rifle|pistol|empty|extended)\b.*\bmagazines?\b|"
        r"\bmagazines?\b.*\b(?:ammo|bullets?|rounds|gun|rifle|pistol)\b",
        "tạp chí",
        "băng đạn",
        r"\b(?:read|article|cover|page|issue|editor|interview|publish\w*|about|report\w*|said)\b",
    ),
    _fix(
        r"\b(?:press|hold|push|hit|tap)(?: down)? (?:\w+ ){0,3}keys?\b|\bkeys? (?:binding|bound)\b|"
        r"\barrow keys?\b",
        "(?:cái |chiếc )?chìa khóa|chìa khoá",
        "phím",
        r"\bholds? the key to\b|\bdoor\b",
    ),
    _fix(
        r"\bhold\b.*\bto charge(?: up)?\W*$",
        "sạc(?: pin| điện)?",
        "tích lực",
        r"\b(?:battery|phone|device)\b",
    ),
    # Nhận thưởng, nhiệm vụ, đợt quái, niệm phép, vật phẩm.
    _fix(
        r"\bclaim\b.*\b(?:rewards?|prizes?|bonus(?:es)?|gifts?|loot)\b",
        "yêu cầu|đòi|tuyên bố|khẳng định",
        "nhận",
    ),
    _fix(r"\bquests?\b", "quests?", "nhiệm vụ"),
    _fix(
        r"\b(?:cast(?:s|ing)?\b.*\bspells?|spells?\b.*\bcast(?:s|ing)?|quick cast)\b", "đúc", "niệm"
    ),
    _fix(
        r"\bwave [0-9]+\b|\b(?:enemy|next|final|last|first) waves?\b|\bwaves? of (?:enem|monster|"
        r"zombie|attacker)|\bwaves? (?:countdown|timer|incoming|spawn|cleared|survived)\b",
        "(?:các |làn |con )?sóng",
        "đợt",
        r"\b(?:sea|ocean|beach|surf|radio|sound|water|shore|boat|ship|tsunami)\b",
    ),
    _fix(
        r"\bitems?\b.*\b(?:account|equip\w*|craft\w*|inventory|bag|loot|enem(?:y|ies)|quest|level|"
        r"rare|legendary|upgrade\w*|trad(?:e|ed|ing)|drop(?:s|ped)?|consum\w+|pick(?:ed)? up)\b|"
        r"\b(?:equip\w*|craft\w*|inventory|loot|use|upgrade|identify|drop|"
        r"quest) (?:\w+ ){0,3}items?\b",
        "mặt hàng|món hàng",
        "vật phẩm",
        r"\b(?:price|sale|store|shop|order|customers?|goods|luxury|tax\w*|deliver\w*|import\w*)\b",
    ),
]

# Trong tiếng gốc đã nói rõ, không cần dấu hiệu trong câu tiếng Anh nữa.
_KNOWN = [
    (
        re.compile("セーブ(?!球|王|を(?:あげ|挙げ|記録))|저장"),
        re.compile(r"\bsav(?:e|es|ed|ing)\b", _I),
        "tiết kiệm|cứu",
        "lưu",
    ),
    (
        re.compile("궁극기"),
        re.compile(r"\bultimate\b", _I),
        "tối thượng|tối hậu|cuối cùng",
        "chiêu cuối",
    ),
    (re.compile("封印|봉인"), re.compile(r"\bseal", _I), "con dấu|dấu niêm phong", "phong ấn"),
    (
        re.compile("ボス(?=戦|を?(?:倒|撃破)|が現)|보스(?=전|를 (?:처치|쓰러|물리))"),
        re.compile(r"\bboss", _I),
        "ông chủ|sếp|đại ca",
        "trùm",
    ),
]
_KNOWN_FIXES = [
    (src, _Fix(eng, None, re.compile(rf"(?<!\w)(?:{wrong})(?!\w)", _I), right))
    for src, eng, wrong, right in _KNOWN
]


# Bảng thêm ở vòng 79: cột cuối của mỗi dòng là chữ chặn, rỗng thì không chặn.
_ENGLISH_TERMS = [
    (re.compile(a, _I), new, re.compile(unless, _I) if unless else None)
    for a, new, unless in game_terms.ENGLISH
]
_VIETNAMESE += [_fix(*row) for row in game_terms.VIETNAMESE]
_BY_SOURCE = [_fix(*row) for row in game_terms.KNOWN]
_PIVOT = [
    (
        re.compile(source),
        re.compile(wrong, _I),
        new,
        re.compile(unless) if unless else None,
    )
    for source, wrong, new, unless in game_terms.PIVOT
]


def clear_source(text: str, lang: str) -> str:
    """Câu Nhật, Hàn với từ nhiều nghĩa đã đổi sang từ một nghĩa."""
    for pattern, new in _SOURCE.get(lang, ()):
        text = pattern.sub(new, text)
    return text


def clear_english(text: str, source: str = "") -> str:
    """Câu tiếng Anh với cách nói của game đã đổi sang cách nói thường, giữ chữ hoa đầu câu.

    `source`: câu gốc khi `text` là bước giữa, để sửa từ mà bước giữa đã dịch sai.
    """
    if source:
        for known, wrong, new, unless in _PIVOT:
            if known.search(source) and not (unless and unless.search(source)):
                text = wrong.sub(lambda m, new=new: _like(m.group(), m.expand(new)), text)
    for pattern, new, unless in _ENGLISH_TERMS:
        if pattern.search(text) and not (unless and unless.search(text)):
            text = pattern.sub(lambda m, new=new: _like(m.group(), m.expand(new)), text)
    for pattern, new in _ENGLISH:
        text = pattern.sub(lambda m, new=new: _like(m.group(), m.expand(new)), text)
    return text


def fix_vietnamese(english: str, vietnamese: str, source: str = "") -> str:
    """Bản dịch với chữ hiểu nhầm nghĩa đã thay. `source`: câu gốc khi dịch qua tiếng Anh."""
    for fix in _VIETNAMESE:
        if fix.wrong.search(vietnamese) and fix.english.search(english):
            if fix.unless is None or not fix.unless.search(english):
                vietnamese = _put(fix, vietnamese)
    if source:
        for pattern, fix in _KNOWN_FIXES:
            if pattern.search(source) and fix.english.search(english):
                vietnamese = _put(fix, vietnamese)
        for fix in _BY_SOURCE:  # `english` ở đây là điều kiện trên câu gốc
            if fix.wrong.search(vietnamese) and fix.english.search(source):
                if fix.unless is None or not fix.unless.search(source):
                    vietnamese = _put(fix, vietnamese)
    return vietnamese


def fix_all(
    english: Sequence[str], vietnamese: Sequence[str], sources: Sequence[str] | None = None
) -> list[str]:
    sources = sources or [""] * len(english)
    return [fix_vietnamese(*row) for row in zip(english, vietnamese, sources, strict=True)]


def _put(fix: _Fix, text: str) -> str:
    return fix.wrong.sub(lambda m: _like(m.group(), fix.right), text)


def _like(old: str, new: str) -> str:
    """Viết hoa theo chữ cũ: "SAVE" -> "LƯU", "Save" -> "Lưu"."""
    if len(old) > 1 and old.isupper():
        return new.upper()
    if " " in old and old.istitle():
        return new.title()
    return new[:1].upper() + new[1:] if old[:1].isupper() else new
