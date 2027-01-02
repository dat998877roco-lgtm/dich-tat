"""Hiệu ứng lá bài dịch bằng model nhanh (không cần GPU) mà vẫn đúng trật tự và thuật ngữ.

Model nhanh đảo sai cụm danh từ ("1 face-up "Gusto" monster" thành "1 ngửa "Gusto" quái thú").
Cả cụm được che bằng một mã, model chỉ dịch phần câu còn lại, rồi thay mã bằng cụm tiếng Việt
ghép theo luật. Model làm rơi mã thì dịch lại chỉ che tên trong ngoặc kép.

Dùng cùng card_rules: translate_card(text, lambda chunk: translate_phrases(chunk, fast)).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import zip_longest

# Tên có ngoặc kép bên trong: "World Legacy - "World Crown"", "Therion "King" Regulus".
_NAME = r'(?:"[^"\n]+ - "[^"\n]+""|"Therion "King" Regulus"|"[^"\n]+"|“[^”\n]+”)'
_RACE = (
    "Aqua|Beast-Warrior|Beast|Creator God|Cyberse|Dinosaur|Divine-Beast|Dragon|Fairy|Fiend|Fish|"
    "Illusion|Insect|Machine|Plant|Psychic|Pyro|Reptile|Rock|Sea Serpent|Spellcaster|Thunder|"
    "Warrior|Winged Beast|Wyrm|Zombie"
)
_ATTR = "LIGHT|DARK|EARTH|WATER|FIRE|WIND|DIVINE"
_KIND = (
    rf"non-(?:{_RACE}|{_ATTR}|Effect|Link|Token|Normal|Xyz|Fusion|Synchro|Ritual|"
    "Continuous|Quick-Play|Field|Equip)|"
    "non-Tuner|Tuner|Normal|Effect|Fusion|Synchro|Xyz|Link|Ritual|Pendulum|Gemini|Flip|Toon|Union|"
    "Spirit|Continuous|Field|Equip|Quick-Play|Counter"
)
_HEADS = (
    ("Equip Cards?", "Bài Trang bị"),
    ("Spell & Trap Cards?|Spell and Trap Cards?|Spells?/Traps?(?: Cards?)?", "Phép/Bẫy"),
    ("Spells? and Traps?", "Phép và Bẫy"),
    ("Spell Cards?", "Bài Phép"),
    ("Trap Cards?", "Bài Bẫy"),
    ("Spells?", "Phép"),
    ("Traps?", "Bẫy"),
    ("monsters?(?: cards?)?", "quái thú"),
    ("Monsters?(?: Cards?)?", "quái thú"),
    ("Tokens?", "Token"),
    ("Tuners?", "Tuner"),
    ("cards?", "lá bài"),
)
_HEAD = "|".join(p for p, _ in _HEADS)
_TAILS = (
    ("your opponent controls this card points to", "đối thủ điều khiển mà lá bài này chỉ tới"),
    ("this card points to", "mà lá bài này chỉ tới"),
    ("this monster points to", "mà quái thú này chỉ tới"),
    ("that target points to", "mà mục tiêu đó chỉ tới"),
    ("it points to", "mà nó chỉ tới"),
    ("your opponent currently controls", "đối thủ hiện điều khiển"),
    ("your opponent controls", "đối thủ điều khiển"),
    ("you control", "bạn điều khiển"),
    ("of your opponent's", "của đối thủ"),
    ("they control", "họ điều khiển"),
    ("in your opponent's (?:GY|Graveyard)", "trong Mộ đối thủ"),
    ("in your (?:GY|Graveyard)", "trong Mộ của bạn"),
    ("in either (?:GY|Graveyard)", "trong Mộ của một trong hai bên"),
    ("from either (?:GY|Graveyard)", "từ Mộ của một trong hai bên"),
    ("in the (?:GY|Graveyard)", "trong Mộ"),
    ("from your (?:GY|Graveyard)", "từ Mộ của bạn"),
    ("from the (?:GY|Graveyard)", "từ Mộ"),
    ("in your GY or banishment", "trong Mộ hoặc vùng bị loại của bạn"),
    ("in the GYs? or banishment", "trong Mộ hoặc vùng bị loại"),
    ("in the GYs? and/or face-up banishment", "trong Mộ và/hoặc vùng bị loại (lá ngửa)"),
    ("from your GY or banishment", "từ Mộ hoặc vùng bị loại của bạn"),
    ("from your Deck or banishment", "từ Deck hoặc vùng bị loại của bạn"),
    ("from your hand or banishment", "từ tay hoặc vùng bị loại của bạn"),
    ("in your hand or face-up field", "trên tay hoặc ngửa trên sân của bạn"),
    ("in your hand, Deck, or face-up field", "trên tay, trong Deck hoặc ngửa trên sân của bạn"),
    ("from your hand or face-up field", "từ tay hoặc từ các lá ngửa trên sân của bạn"),
    ("from your GY or face-up field", "từ Mộ hoặc từ các lá ngửa trên sân của bạn"),
    ("from your Deck or face-up field", "từ Deck hoặc từ các lá ngửa trên sân của bạn"),
    (
        "from your hand, Deck, or face-up field",
        "từ tay, Deck hoặc từ các lá ngửa trên sân của bạn",
    ),
    ("from your hand, GY, or face-up field", "từ tay, Mộ hoặc từ các lá ngửa trên sân của bạn"),
    ("from your Deck or face-up Extra Deck", "từ Deck hoặc từ các lá ngửa ở Extra Deck của bạn"),
    ("from your hand or face-up Extra Deck", "từ tay hoặc từ các lá ngửa ở Extra Deck của bạn"),
    ("in your hand", "trên tay bạn"),
    ("from your hand or Deck", "từ tay hoặc Deck của bạn"),
    ("from your hand, Deck,? (?:or|and/or) GY", "từ tay, Deck hoặc Mộ của bạn"),
    ("from your hand and/or field", "từ tay và/hoặc sân của bạn"),
    ("from your hand or field", "từ tay hoặc sân của bạn"),
    ("from your hand and/or GY", "từ tay và/hoặc Mộ của bạn"),
    ("from your hand or GY", "từ tay hoặc Mộ của bạn"),
    ("from your Deck and/or GY", "từ Deck và/hoặc Mộ của bạn"),
    ("from your Deck or GY", "từ Deck hoặc Mộ của bạn"),
    ("from your field and/or GY", "từ sân và/hoặc Mộ của bạn"),
    ("from your field or GY", "từ sân hoặc Mộ của bạn"),
    ("from your hand and/or Deck", "từ tay và/hoặc Deck của bạn"),
    ("from your GY and/or field", "từ Mộ và/hoặc sân của bạn"),
    ("from your GY or field", "từ Mộ hoặc sân của bạn"),
    ("from your hand", "từ tay bạn"),
    ("from your Deck", "từ Deck của bạn"),
    ("in your Deck", "trong Deck của bạn"),
    ("from your Extra Deck", "từ Extra Deck của bạn"),
    ("on the field", "trên sân"),
    ("on your side of the field", "bên sân của bạn"),
)
_QTY = (
    r"[Aa]n opponent's|[Yy]our opponent's|[Tt]hat opponent's|"
    r"[Aa]ny number of(?: your)?(?= )|"
    r"up to \d+|\d+\+|\d+ to \d+|\d+ or more|\d+ or \d+|\d+|"
    r"[Aa]ll(?: of)?(?: the)?|[Aa]n?\b|[Tt]hat|"
    r"[Tt]his|[Tt]hose|"
    r"[Tt]hese|[Ee]ach|[Aa]nother|[Tt]he"
)
# "up to 3 of your banished monsters", "1 of those cards".
_OF = {
    "your": ("", "của bạn"),
    "your opponent's": ("", "của đối thủ"),
    "their": ("", "của họ"),
    "those": ("trong các", "đó"),
    "these": ("trong các", "này"),
}
_STATE = (
    "face-up|face-down|attacking|targeted|above|co-linked|linked|banished|destroyed|equipped|"
    "excavated|other|declared|Tributed|Normal Summoned/Set|"
    "(?:Normal|Special|Ritual|Fusion|Synchro|Xyz|Link|Pendulum|Tribute|Flip) Summoned"
)

_MIXED = "(?:Level|Rank)(?:/(?:Rank|Link))+"
_BOUNDED = r"\d+(?: or (?:lower|higher))?"
_ONE_MOD = "|".join(
    (
        _STATE,
        rf"{_MIXED} {_BOUNDED}",  # "1 Level/Rank 2 monster"
        f"Level {_BOUNDED}",
        f"Rank {_BOUNDED}",
        _ATTR,
        f"(?:{_RACE})(?:-Type)?",
        _KIND,
        r"Link-\d+(?: or (?:lower|higher))?",
        "Attack Position|Defense Position",
        rf"{_NAME}(?: and/or| and| or)?",  # '"A" and "B" monsters'
    )
)
_ZONE_TAIL = re.compile(
    r"from your (?:\(\?:GY\|Graveyard\)|hand|Deck|(?:hand|Deck|GY|field) (?:and/or|or) "
    r"(?:GY|field))"
)
_PHRASE = re.compile(
    rf"(?<![\w-])(?:(?P<qty>{_QTY}) (?:(?:of |(?<=ll ))(?P<of>{'|'.join(_OF)}) )?(?P<set>Set )?)?"
    rf"(?P<mods>(?:(?:{_ONE_MOD}),? (?:or |and |and/or )?)*)"
    rf"(?P<head>(?:{_HEAD})(?:\(s\))?(?![\w-]| Zones?\b)|{_NAME})"
    rf"(?: (?P<tail>{'|'.join(p for p, _ in _TAILS)})(?![\w-]))?"
)
# Cụm động từ che cả câu chữ: che riêng danh từ thì model ghép động từ sai ("thêm loại khỏi trận",
# "nhắm mục ... tiêu nó", "từ sân úp của họ").
# Đuôi "from your hand/GY/Deck" để cho phần vùng của _VERB, còn ghép "and/or from your field".
_VERB_PHRASE = _PHRASE.pattern.replace(
    f"(?P<tail>{'|'.join(p for p, _ in _TAILS)})",
    f"(?P<tail>{'|'.join(p for p, _ in _TAILS if not _ZONE_TAIL.fullmatch(p))})",
)
_VERB = re.compile(
    r"(?<![\w-])(?<!the )(?<!'s )(?:(?P<actor>[Yy]our opponent) (?P<must>must )?)?"
    r"(?P<verb>[Bb]anish(?:es)?|[Tt]arget(?:s|ing)?) "
    rf"(?:(?P<pron>it|them)(?![\w-])|{_VERB_PHRASE})"
    r"(?: from (?P<who>their|your) (?P<zone>field|hand|Deck|GY)"
    r"(?: (?P<join>and/or|or|and)(?P<up> face-up)?(?: from)?(?: (?P<who2>their|your))?"
    r" (?P<zone2>field|hand|Deck|GY))?)?"
    r"(?P<down>,? face-(?:down|up)(?! (?:Defense|Attack)))?"
)
# "3 Kaiju Counters": tên riêng đứng trước, giữ tiếng Anh như "Counter Trap".
_COUNTERS = re.compile(
    r"(?<![\w\"-])(?:(up to \d+|\d+ or more|\d+|[Aa]n?|[Aa]ll|[Ee]ach|[Ee]very) )?"
    r"((?!(?:Place|Remove|All|Each|Every|If|When|The|A|An|With|No) )"
    r"[A-Z][\w'-]*(?: [A-Z][\w'-]*){0,2}) Counters?(?:\(s\))?(?! Trap)(?![\w-])"
)
# Lá bài đời cũ: "remove 1 card from play" là loại khỏi trận.
_FROM_PLAY = re.compile(r"\b([Rr])emov(es?|ed|ing)( (?:(?! from )[^.;:]){1,60}?)? from play\b")
_SMALL_WORDS = frozenset(
    "a an and as at by for from in into is no not of on or that the this to with".split()
)
_BANISH = {"e": "banish", "es": "banishes", "ed": "banished", "ing": "banishing"}
_NONE = re.compile(
    r"(?<![\w-])(?P<owner>[Yy]ou|[Yy]our opponent|[Tt]hey) controls? no " + _PHRASE.pattern
)
# "1000 or less ATK" -> "ATK từ 1000 trở xuống"; "the top 3 cards of your Deck".
_STAT = re.compile(r"(\d+) or (less|lower|more|higher) (ATK|DEF)\b")
_TOP = re.compile(r"the top (?:(\d+) )?cards? of (your|their|your opponent's) Deck")
_DECKS = {"your": "bạn", "their": "họ", "your opponent's": "đối thủ"}
# Ô mà mũi tên Link chỉ tới, và "this turn" dính vào cụm sát thương: model ghép sai trật tự.
_ZONE_AT = re.compile(
    r"(?<![\w-])(?:(your|your opponent's|the|a) )?(?:Main Monster )?zone(?:s|\(s\))? "
    r"(this card|that target|it) points to(?![\w-])"
)
_POINTERS = {"this card": "lá bài này", "that target": "mục tiêu đó", "it": "nó"}
_BY_BATTLE = re.compile(
    r"by battle or (?:an|your) opponent's card effects?(?P<now> this turn)?(?![\w-])"
)


def _effects(m: re.Match[str]) -> str:
    """ "your opponent's activated effects", "other monsters' effects", "other card effects"."""
    whose = (m["whose"] or "").strip()
    kind = _EFFECT_NOUN.get((m["kind"] or "").strip().lower(), "Phép/Bẫy" if m["kind"] else "")
    other = {"other cards'": "của lá bài khác", "other monsters'": "của quái thú khác"}.get(whose)
    mine = whose == "your opponent's"
    act = "đối thủ kích hoạt" if mine and m["act"] else "được kích hoạt" if m["act"] else ""
    words = (
        "hiệu ứng",
        kind,
        "khác" if m["other"] else "",
        act,
        "của đối thủ" if mine and not m["act"] else other,
        "của" if m["of"] else "",
        "trong lượt này" if m["now"] else "",
    )
    return " ".join(x for x in words if x)


_GAINED = {
    "this": "hiệu ứng này",
    "that": "hiệu ứng đó",
    "these": "các hiệu ứng này",
    "the following": "hiệu ứng sau",
}
_DAMAGE = {
    "battle": "chiến đấu",
    "effect": "hiệu ứng",
    "battle or effect": "chiến đấu hoặc hiệu ứng",
}
# Cụm phải che trước cụm danh từ, vì bên trong có "card", "Spell".
_ZONE_NAMES = {"Monster": "Quái Thú", "Spell & Trap": "Phép & Bẫy", "Field": "Môi Trường"}
_EARLY = tuple(
    (re.compile(rf"(?<![\w-])(?:{en})(?![\w-])"), vi)
    for en, vi in (
        (
            "[Tt]his (effect|card)'s activation and effects? cannot be negated",
            lambda m: (
                "việc kích hoạt và hiệu ứng "
                f"{'này' if m[1] == 'effect' else 'của lá bài này'} không thể bị vô hiệu"
            ),
        ),
        (
            "([Tt]his|[Tt]hat) (card|monster|target)'s (original |current )?"
            "(ATK/DEF|ATK|DEF|Rank|Level|Link Rating|name)",
            lambda m: " ".join(
                x
                for x in (
                    {"Level": "Cấp", "name": "tên"}.get(m[4], m[4]),
                    {"original ": "gốc", "current ": "hiện tại", None: ""}[m[3]],
                    "của",
                    {"card": "lá bài", "monster": "quái thú", "target": "mục tiêu"}[m[2]],
                    "này" if m[1].lower() == "this" else "đó",
                )
                if x
            ),
        ),
        (
            r"(?:(?:is|are) )?[Uu]naffected by (?:the )?(?P<whose>your opponent's |other cards' |"
            r"other monsters' )?(?P<act>activated )?(?P<other>other )?"
            r"(?P<kind>card |monster |Spell |Trap |Spell/Trap )?effects?(?P<of> of)?"
            r"(?P<now> this turn)?",
            lambda m: "không bị ảnh hưởng bởi " + _effects(m),
        ),
        (r"(\d+) (?:Monster )?Type(?= and| \(|;| \.|\.)", lambda m: f"{m[1]} Loại quái thú"),
        ("that Type and Attribute", lambda m: "Loại và Thuộc tính đó"),
        ("make it that (?:Monster )?Type", lambda m: "biến nó thành Loại đó"),
        ("[Tt](?:hat|hose) (?:Monster )?Types?(?! and)", lambda m: "Loại đó"),
        (
            "(?:[Dd]uring )?the turn (?:this card|it) (?:was|is) "
            "(Normal|Special|Ritual|Fusion|Synchro|Xyz|Link|Pendulum|Tribute|Flip) Summoned",
            lambda m: f"trong lượt lá bài này {_STATES[m[1] + ' Summoned']}",
        ),
        ("with (?:the )?effects of", lambda m: "bằng hiệu ứng của"),
        (
            "[Tt]he next battle or effect damage you take this turn",
            lambda m: "sát thương chiến đấu hoặc hiệu ứng tiếp theo bạn phải chịu trong lượt này",
        ),
        (
            r"[Mm]ake (?:that|the) (battle|effect) damage(?: to you)? 0",
            lambda m: f"đưa sát thương {_DAMAGE[m[1]]} đó về 0",
        ),
        (
            "(?:([Yy]our opponent) )?takes? any (battle|effect) damage (you|your opponent) "
            "would have (?:otherwise )?taken",
            lambda m: (
                f"{'đối thủ ' if m[1] else ''}chịu mọi sát thương {_DAMAGE[m[2]]} "
                f"mà đáng lẽ {_OWNERS[m[3]]} phải chịu"
            ),
        ),
        (
            "(?:during|in) each Battle Phase( this turn)?",
            lambda m: f"trong mỗi Battle Phase{' của lượt này' if m[1] else ''}",
        ),
        (
            "in response to this (card|effect)'s activation",
            lambda m: f"để đáp lại việc kích hoạt {'lá bài' if m[1] == 'card' else 'hiệu ứng'} này",
        ),
        (
            "in response to your opponent's (card or )?effect activation",
            lambda m: f"để đáp lại việc đối thủ kích hoạt {'lá bài hoặc ' if m[1] else ''}hiệu ứng",
        ),
        (
            r"makes? up to (\d+) attacks on monsters",
            lambda m: f"tấn công quái thú tối đa {m[1]} lần",
        ),
        (r"makes? up to (\d+) attacks", lambda m: f"tấn công tối đa {m[1]} lần"),
        (r"makes? (\d+) attacks", lambda m: f"tấn công {m[1]} lần"),
        ("makes? a second attack(?! on)", lambda m: "tấn công thêm lần thứ hai"),
        (
            "gains? (this|that|these|the following) effects?",
            lambda m: f"nhận {_GAINED[m[1]]}",
        ),
        (
            r"\((min|max)\. ?(\d+)\)",
            lambda m: f"(tối {'thiểu' if m[1] == 'min' else 'đa'} {m[2]})",
        ),
        ("[Rr]eveals? (?:your|their) (?:entire )?hands?", lambda m: "cho xem toàn bộ bài trên tay"),
        ("damage you took", lambda m: "sát thương bạn đã chịu"),
        (
            "attacks? (?:your|the) opponent(?:('s (?:Life Points|LP))|s)? directly",
            lambda m: f"tấn công trực tiếp {'LP của ' if m[1] else ''}đối thủ",
        ),
        # "either field" ra "cả hai sân" là sai luật.
        (
            "(?:(on|from|to) )?either (?:player's )?field",
            lambda m: (
                {"on": "trên ", "from": "từ ", "to": "lên "}.get(m[1], "") + "một trong hai sân"
            ),
        ),
        (
            "in its owner's (Monster|Spell & Trap|Field) Zone",
            lambda m: f"trong Ô {_ZONE_NAMES[m[1]]} của chủ sở hữu",
        ),
        (
            f"by an? ({_NAME}) monster's effects?",
            lambda m: f"bởi hiệu ứng của 1 quái thú {m[1]}",
        ),
        # Mất chữ "chỉ" là sai điều kiện của lá bài.
        (
            "only (you|your opponent) control(?:s|led)?",
            lambda m: f"chỉ có {_OWNERS[m[1]]} điều khiển",
        ),
        (
            r"[Nn]egates? that opponent's (?:activated )?effects?",
            lambda m: "vô hiệu hiệu ứng đó của đối thủ",
        ),
        (
            r"[Nn]egates? (that|the) (opponent's )?(face-up |targeted |equipped )?"
            r"(monster|card|target)'s effects?",
            lambda m: " ".join(
                x
                for x in (
                    "vô hiệu hiệu ứng của",
                    {"monster": "quái thú", "card": "lá bài", "target": "mục tiêu"}[m[4]],
                    _STATES[m[3].strip()] if m[3] else "",
                    "đó" if m[1] == "that" else "",
                    "của đối thủ" if m[2] else "",
                )
                if x
            ),
        ),
        (
            "([Yy]our opponent's|[Yy]our|the) battling monster",
            lambda m: (
                "quái thú đang chiến đấu"
                + {"your": " của bạn", "the": ""}.get(m[1].lower(), " của đối thủ")
            ),
        ),
        (
            "the next (?:(battle or effect|battle|effect) )?damage you would take( this turn)?",
            lambda m: (
                f"sát thương{' ' + _DAMAGE[m[1]] if m[1] else ''} tiếp theo bạn phải chịu"
                f"{' trong lượt này' if m[2] else ''}"
            ),
        ),
        (
            "(?:([Aa]ny|[Aa]ll|the(?: first)?) )?(?:(battle or effect|battle|effect) )?damage "
            "(you|your opponent) takes?(?! no)",
            lambda m: (
                f"{'mọi ' if (m[1] or '').lower() in ('any', 'all') else ''}sát thương"
                f"{' ' + _DAMAGE[m[2]] if m[2] else ''}"
                f"{' đầu tiên' if m[1] == 'the first' else ''} {_OWNERS[m[3]]} phải chịu"
            ),
        ),
        (
            "[Yy]our opponent takes? (?:(any|no) )?(further )?"
            "(?:(battle or effect|battle|effect) )?damage( this turn)?",
            lambda m: (
                f"đối thủ {'không ' if m[1] == 'no' else ''}chịu "
                f"{'thêm ' if m[2] else ''}{'mọi ' if m[1] == 'any' else ''}sát thương"
                f"{' ' + _DAMAGE[m[3]] if m[3] else ''}{' trong lượt này' if m[4] else ''}"
            ),
        ),
        # "neither" phải nằm trong mã: để riêng thì model bỏ mất, câu thành ngược nghĩa.
        (
            "[Nn]either player takes? (?:any )?(?:(battle or effect|battle|effect) )?damage",
            lambda m: (
                f"cả hai người chơi đều không chịu sát thương{' ' + _DAMAGE[m[1]] if m[1] else ''}"
            ),
        ),
        (
            "(?<!not )[Tt]akes? (?:(any|no) )?(battle or effect|battle|effect) damage( this turn)?",
            lambda m: (
                f"{'không ' if m[1] == 'no' else ''}chịu {'mọi ' if m[1] == 'any' else ''}"
                f"sát thương {_DAMAGE[m[2]]}{' trong lượt này' if m[3] else ''}"
            ),
        ),
        (
            r"(?:[Dd]uring|in) either player's (turn|(?:Main|Battle|End|Standby|Draw) Phase|"
            r"Battle Step)",
            lambda m: f"trong {'lượt' if m[1] == 'turn' else m[1]} của một trong hai người chơi",
        ),
        ("any (battle|effect) damage", lambda m: f"mọi sát thương {_DAMAGE[m[1]]}"),
        ("battle or effect damage", lambda m: "sát thương chiến đấu hoặc hiệu ứng"),
        ("effect damage", lambda m: "sát thương hiệu ứng"),
        (
            r"(?<!battle or )(by )?(?:[Yy]our|[Aa]n) opponent's (activated )?"
            r"(card |monster |Spell |Trap |Spell/Trap )?effects?",
            lambda m: " ".join(
                x
                for x in (
                    "bởi" if m[1] else "",
                    "hiệu ứng",
                    _EFFECT_NOUN.get((m[3] or "").strip().lower(), "Phép/Bẫy" if m[3] else ""),
                    "đối thủ kích hoạt" if m[2] else "của đối thủ",
                )
                if x
            ),
        ),
        (
            "by (?:an? )?(card|monster|Spell|Trap) effects?",
            lambda m: f"bởi hiệu ứng {_EFFECT_NOUN[m[1].lower()]}",
        ),
        (r"[Tt]akes? (\d+) damage", lambda m: f"chịu {m[1]} sát thương"),
        (
            r"[Tt]arget (\d+) of (?:them|those(?= ?[,.;:)]))",
            lambda m: f"chọn {m[1]} trong số đó làm mục tiêu",
        ),
        (
            r"(\d+) or more times",
            lambda m: f"từ {m[1]} lần trở lên",
        ),
        (
            r"(?:up to )?\d+ of (?:them|those(?= ?[,.;:)]))",
            lambda m: (
                f"{'tối đa ' if m[0].startswith('up') else ''}"
                f"{re.search(chr(92) + 'd+', m[0])[0]} trong số đó"
            ),
        ),
        (
            "(?:for )?the rest of (this|that) turn",
            lambda m: f"trong phần còn lại của lượt {'này' if m[1] == 'this' else 'đó'}",
        ),
        (
            r"[Dd]iscards? (?:your|their) (?:entire )?hand",
            lambda m: "bỏ toàn bộ bài trên tay",
        ),
        (
            r"[Rr]eturns? (it|them) to the (hand|Deck)",
            lambda m: (
                f"trả {'nó' if m[1] == 'it' else 'chúng'} về {'tay' if m[2] == 'hand' else 'Deck'}"
            ),
        ),
        ("(?:[Yy]our )?Spell & Trap (?:Card )?Zones?", lambda m: "Ô Phép & Bẫy" + _mine(m[0])),
    )
)


def _mine(text: str) -> str:
    return " của bạn" if text[:4].lower() == "your" else ""


_LP = re.compile(
    r"(?<![\w-])(?:([Yy]our) )?(?:Life Points|LP) (?:are|is) (\d+) or (less|lower|more|higher)\b"
)
# "a monster effect": che riêng "a monster" thì ra "hiệu ứng 1 quái thú".
_EFFECT_OF = re.compile(
    r"(?<![\w\"-])(?:(?P<one>[Aa]n?) )?(?P<of>[Mm]onster|Spell/Trap|Spell|Trap|[Cc]ard)"
    r"(?: Card)? effects?(?![\w-])"
)
_EFFECT_NOUN = {"monster": "quái thú", "spell": "Phép", "trap": "Bẫy", "card": "lá bài"}
_DRAW = re.compile(r"\b([Dd])raw (\d+) cards?\b")
_PHASE = re.compile(r"\b(?:([Yy]our opponent's|[Yy]our|[Tt]heir) )?Main Phase(?: (\d))?(?![\w-])")
_ZONES = {"field": "sân", "hand": "tay", "Deck": "Deck", "GY": "Mộ"}
_OWNERS = {"you": "bạn", "your opponent": "đối thủ", "they": "họ"}
_MOD = re.compile(
    rf"(?P<state>{_STATE})|(?P<mixed>{_MIXED} \d+)(?P<mx> or (?:lower|higher))?|"
    rf"Level (?P<level>\d+)(?P<lv> or (?:lower|higher))?|"
    rf"Rank (?P<rank>\d+)(?P<rk> or (?:lower|higher))?|(?P<attr>{_ATTR})|"
    rf"(?P<race>{_RACE})(?:-Type)?|(?P<link>Link-\d+)(?P<lk> or (?:lower|higher))?|"
    rf"(?P<kind>{_KIND})|(?P<pos>Attack Position|Defense Position)|"
    rf"(?P<name>{_NAME})(?P<join> and/or| and| or)?"
)
_STATES = {
    "face-up": "ngửa",
    "face-down": "úp",
    "above": "nêu trên",
    "linked": "đang Link",
    "co-linked": "được Link hai chiều",
    "attacking": "đang tấn công",
    "targeted": "được chọn làm mục tiêu",
    "banished": "bị loại",
    "destroyed": "bị phá huỷ",
    "equipped": "được trang bị",
    "excavated": "đã lật xem",
    "other": "khác",
    "declared": "đã khai báo",
    "Tributed": "đã hiến tế",
    "Normal Summoned": "được Triệu hồi thường",
    "Normal Summoned/Set": "được Triệu hồi thường/úp",
    "Special Summoned": "được Triệu hồi đặc biệt",
    "Ritual Summoned": "được Triệu hồi Ritual",
    "Fusion Summoned": "được Triệu hồi Fusion",
    "Synchro Summoned": "được Triệu hồi Synchro",
    "Xyz Summoned": "được Triệu hồi Xyz",
    "Link Summoned": "được Triệu hồi Link",
    "Pendulum Summoned": "được Triệu hồi Pendulum",
    "Tribute Summoned": "được Triệu hồi hiến tế",
    "Flip Summoned": "được Triệu hồi lật",
}
_SPELL_KINDS = {
    "Normal": "Thường",
    "Continuous": "Duy trì",
    "Quick-Play": "Nhanh",
    "Equip": "Trang bị",
    "Field": "Môi Trường",
}
_BOUND = {" or lower": " trở xuống", " or higher": " trở lên", None: ""}
# Cụm cố định model dịch sai ("cầu thủ", "lĩnh vực", "Vùng con lắc"): che như cụm danh từ.
_FIXED = (
    *(
        (rf"{before}{en} Summoned", f"{start} Triệu hồi {vi}")
        for before, start in (
            ("[Mm]ust first be ", "trước tiên phải được"),
            ("[Mm]ust be ", "phải được"),
            ("(?:would|will) be ", "sẽ được"),
            ("(?:is |was |are |be )?", "được"),
        )
        for en, vi in (
            ("Normal or Special", "thường hoặc đặc biệt"),
            ("Normal", "thường"),
            ("Special", "đặc biệt"),
            ("Fusion", "Fusion"),
            ("Synchro", "Synchro"),
            ("Xyz", "Xyz"),
            ("Link", "Link"),
            ("Ritual", "Ritual"),
            ("Tribute", "hiến tế"),
            ("Flip", "lật"),
            ("Pendulum", "Pendulum"),
        )
    ),
    ("face-down Defense Position", "thế thủ úp"),
    ("face-up Defense Position", "thế thủ ngửa"),
    ("face-up Attack Position", "thế công ngửa"),
    (r"Normal or Special Summons?", "Triệu hồi thường hoặc đặc biệt"),
    ("[Aa]ctivate 1 of these effects", "kích hoạt 1 trong các hiệu ứng sau"),
    ("[Ii]f you do(?: that)?(?=,)", "nếu làm vậy"),
    ("[Ii]f you do", "nếu làm vậy"),
    ("to your field", "lên sân của bạn"),
    ("to your opponent's field", "lên sân của đối thủ"),
    ("[Yy]ou cannot conduct your Battle Phase", "bạn không thể tiến hành Battle Phase"),
    ("(?:is |are )?co-linked", "được Link hai chiều"),
    ("other cards' effects", "hiệu ứng của lá bài khác"),
    ("to (?:its|the|their) owners?'s? hands?", "về tay chủ sở hữu"),
    ("[Bb]oth players' hands", "tay của cả hai người chơi"),
    ("[Bb]oth players' fields", "sân của cả hai người chơi"),
    ("[Bb]oth players' (?:GYs|Graveyards)", "Mộ của cả hai người chơi"),
    ("attacks? twice during each Battle Phase", "tấn công hai lần trong mỗi Battle Phase"),
    ("attacks? twice", "tấn công hai lần"),
    ("during damage calculation only", "chỉ trong lúc tính sát thương"),
    ("during damage calculation", "trong lúc tính sát thương"),
    ("(?:during )?the turn you activate this effect", "trong lượt bạn kích hoạt hiệu ứng này"),
    ("(?:during )?the turn you activate this card", "trong lượt bạn kích hoạt lá bài này"),
    ("on your side of the field", "bên sân của bạn"),
    ("(?:on|to) your opponent's side of the field", "bên sân của đối thủ"),
    ("(?:on|to) either player's side of the field", "lên sân của một trong hai người chơi"),
    ("on the field or in either GY", "trên sân hoặc trong Mộ của một trong hai bên"),
    ("on the field or in the GY", "trên sân hoặc trong Mộ"),
    ("on the field or in your GY", "trên sân hoặc trong Mộ của bạn"),
    ("in either (?:GY|Graveyard)", "trong Mộ của một trong hai bên"),
    ("either (?:GY|Graveyard)", "Mộ của một trong hai bên"),
    ("(?:is |are |was )?returned to the hand", "được trả về tay"),
    ("to the hand", "về tay"),
    ("(?:is |are |be )?targeted for an attack", "bị chọn làm mục tiêu tấn công"),
    ("the hand", "tay"),
    ("(?:[Dd]uring |in )?your turn", "trong lượt của bạn"),
    ("(?:[Dd]uring |in )?your opponent's turn", "trong lượt của đối thủ"),
    ("even if tied", "kể cả khi bằng nhau"),
    ("Fusion Material Monsters?", "quái thú nguyên liệu Fusion"),
    ("Synchro Material Monsters?", "quái thú nguyên liệu Synchro"),
    ("Xyz Material Monsters?", "quái thú nguyên liệu Xyz"),
    ("negates? that effect", "vô hiệu hiệu ứng đó"),
    ("that effect", "hiệu ứng đó"),
    ("those effects", "các hiệu ứng đó"),
    ("from either (?:GY|Graveyard)", "từ Mộ của một trong hai bên"),
    ("returns? that target to", "trả mục tiêu đó về"),
    ("the Extra Deck", "Extra Deck"),
    ("its owner's possession", "quyền sở hữu của chủ nó"),
    ("its controller", "người điều khiển nó"),
    ("the turn it was Set", "ngay trong lượt nó được úp"),
    ("twice each,? this turn", "mỗi quái thú hai lần trong lượt này"),
    ("twice each", "mỗi quái thú hai lần"),
    ("OR", "HOẶC"),
    ("Pendulum Effect", "Hiệu ứng Pendulum"),
    ("Monster Effect", "Hiệu ứng quái thú"),
    ("Flavor text", "Mô tả"),
    ("Flip Effects?", "hiệu ứng lật"),
    ("Heads", "mặt ngửa"),
    ("Tails", "mặt sấp"),
    ("[Aa]t resolution", "khi hiệu ứng được xử lý"),
    ("(?:that|those) targets?", "mục tiêu đó"),
    ("Link Rating", "Link Rating"),
    ("[Rr]oll a six-sided die", "tung 1 xúc xắc 6 mặt"),
    ("[Tt]oss a coin", "tung 1 đồng xu"),
    ("[Bb]oth players", "cả hai người chơi"),
    ("[Nn]either player can", "cả hai người chơi đều không thể"),
    ("[Ee]ach player", "mỗi người chơi"),
    ("Field Zones?", "Ô Môi Trường"),
    ("Monster Card Zones?", "Ô Quái Thú"),
    ("Fusion Materials?", "nguyên liệu Fusion"),
    ("Link Materials?", "nguyên liệu Link"),
    ("piercing [Bb]attle [Dd]amage", "sát thương chiến đấu xuyên giáp"),
    ("Battle Damage", "sát thương chiến đấu"),
    ("Synchro Materials?", "nguyên liệu Synchro"),
    ("a non-Tuner", "quái thú không phải Tuner"),
    ("Pendulum Zones?", "Ô Pendulum"),
    ("your (?:Main )?Monster Zones?", "Ô Quái Thú của bạn"),
    ("(?:Main )?Monster Zones?", "Ô Quái Thú"),
    ("Spell & Trap (?:Card )?Zones?", "Ô Phép & Bẫy"),
    ("Extra Monster Zones?", "Ô Quái Thú Extra"),
    ("(?:is |was |are )?banished from the field", "bị loại khỏi sân"),
    ("(?:during )?that turn", "trong lượt đó"),
    ("(?:during )?the turn", "trong lượt"),
    ("[Ss]huffle", "xáo"),
    ("Levels?/Ranks?/Link Ratings?", "Cấp/Rank/Link Rating"),
    ("Levels?/Ranks?", "Cấp/Rank"),
    ("Level/ATK/DEF", "Cấp/ATK/DEF"),
    ("your GY or (?:your )?banishment", "Mộ hoặc vùng bị loại của bạn"),
    ("GY,? or banishment", "Mộ hoặc vùng bị loại"),
    ("banishment", "vùng bị loại"),
    (r"Set(?= (?:that|this|those|it|them|the|\d))", "úp"),
    ("your hand and/or field", "tay và/hoặc sân của bạn"),
    ("hand and/or field", "tay và/hoặc sân"),
    ("up to the number of", "tối đa bằng số"),
    (_ATTR, None),
    ("your hand or field", "tay hoặc sân của bạn"),
    ("hand or field", "tay hoặc sân"),
    ("total Levels?/Ranks?", "tổng Cấp/Rank"),
    ("total Levels", "tổng Cấp"),
    ("your field", "sân của bạn"),
    ("[Yy]our monsters?(?! Zone)", "quái thú của bạn"),
    ("the field", "sân"),
    ("your (?:GY|Graveyard)", "Mộ của bạn"),
    ("the (?:GY|Graveyard)", "Mộ"),
    ("your Extra Deck", "Extra Deck của bạn"),
    ("your Deck", "Deck của bạn"),
    ("your hand", "tay bạn"),
)
_FIXED_RE = re.compile(r"(?<![\w-])(?:" + "|".join(f"({p})" for p, _ in _FIXED) + r")(?![\w-])")
# Xuống dòng, ●, thẻ định dạng và ranh giới câu: giữ nguyên, dịch từng mẩu ở giữa.
_BREAK = re.compile(
    r"(\s*\r?\n\s*|\s*●\s*|</?[a-zA-Z#][^<>]*>|(?<=[.;:])[ \t]+(?=[A-Z(\"“])|(?<=;)[ \t]+)"
)
# "(Fiend/DARK/Level 1/ATK 0/DEF 0)" sau tên Token: giữ nguyên như dòng tộc/loại quái.
_TOKEN_STATS = re.compile(r"\([A-Za-z -]+/[A-Z]+/[^()\n]*\)")
_ENGLISH = re.compile(r"\b(?:and|the|with|your|cannot|by|from|this|that|equal|Summoned)\b")
_CODE = re.compile(r"X(\d+)Z", re.IGNORECASE)
# (có trong câu gốc, model viết, cách viết đúng)
_WORDING = (
    (r"\bdraw", "rút thăm|thu hút|hòa|hoà", "rút"),
    (r"\bdraw(?:s|ing|n)?\b", "vẽ", "rút"),
    (r"\bLink Rating", "[Xx]ếp hạng [Ll]iên [Kk]ết|[Xx]ếp hạng Link", "Link Rating"),
    (r"\bbanish", "trục xuất", "loại khỏi trận"),
    (r"\bbanish", "loại khỏi trận(?= khỏi)", "loại"),
    (r"\bnegat", "phủ nhận|phủ định", "vô hiệu"),
    (r"\bSet\b", "Set|Đặt ra|Thiết lập|thiết lập", "úp"),
    (r"^(?!.*\bplace).*\bSet \d", r"đặt(?= (?:\d|X\d))", "úp"),
    (r"\bTribut", "Tribut(?:e|ed|ing)?|cống nạp|cống hiến|tri ân|vinh danh|tôn vinh", "hiến tế"),
    (r"\bLevel", "Level|mức(?: độ)?|cấp độ", "Cấp"),
    (r"\bSpell", "chính tả|phép thuật", "Phép"),
    (r"\bexcavat", "khai quật", "lật xem"),
    (r"\bRitual", "[Nn]ghi [Ll]ễ", "Ritual"),
    (r"\boriginal", "ban đầu|nguyên bản", "gốc"),
    (r"\bin response\b", "để đáp ứng với|để đáp ứng|đáp ứng với", "để đáp lại"),
    (r", also\b", "(?<=, )cũng(?: vậy,| là)?", "đồng thời"),
    (r"\bamount", "số tiền", "lượng"),
    (r"\bmaterial", "vật liệu|tài liệu|vật chất", "nguyên liệu"),
    (
        r"\bas (?:an? )?(?:\w+ )?material",
        "(?:như|dưới dạng|như là)(?: một)?(?= (?:nguyên|X\\d))",
        "làm",
    ),
    (r"\beffects?\b", "tác động", "hiệu ứng"),
    (r"\bdetach", "tháo rời|tháo|gỡ bỏ|gỡ", "tách"),
    (r"\bdiscard", "Discards?|loại bỏ|vứt bỏ|[Tt]hẻ(?= X?\\d)|thải", "bỏ"),
    (r"\b(?:GY|Graveyard)", "GYs?|nghĩa địa", "Mộ"),
    (r"\bthey (?:cannot be|are|can be)\b(?![^.]*player)", "họ", "chúng"),
    (r"\bopponent", "đối phương", "đối thủ"),
    (
        r"\bby battle",
        "(?:bởi|bằng|trong|qua) (?:trận chiến|chiến đấu)|bằng cách chiến đấu",
        "bởi giao chiến",
    ),
    (r"\bunequip", "unequip", "gỡ trang bị"),
    (r"\bAttribute", "(?<!-)(?:Attribute|phân bổ)", "Thuộc tính"),
    (r"\bType", "(?<!-)Types?", "Loại"),
    (r"\balso still", "cũng vẫn là 1", "vẫn là"),
    (r"\bbattle damage", "sát thương (?:trận chiến|chiến trường)", "sát thương chiến đấu"),
    (r"\bdamage", "bị hư hại", "chịu sát thương"),
    (r"\bdamage", "thiệt hại|hư hại", "sát thương"),
    (r"\bLink Material", "nguyên liệu liên kết", "nguyên liệu Link"),
    (r"\bhalved", "(?:trở nên |đã )?giảm một nửa", "giảm một nửa"),
    (r"\bhand\b", "toàn bộ bàn tay(?: của (?:họ|bạn))?", "toàn bộ bài trên tay"),
    (
        r"\bup to (?:the|a) .*number",
        "(?:lên|cho) đến số(?: lượng)?|tối đa số(?: lượng)?",
        "tối đa bằng số",
    ),
    (r"\bhands?\b", "bàn tay", "tay"),
    (r"\bcounters?\b", "quầy|bộ đếm", "Counter"),
    (r"\bdraw", "rút ra", "rút"),
    (r"\bduring\b", "trong thời gian", "trong"),
    (r"\bLinks?\b", "liên kết", "Link"),
    (r"\bleaves? .*field", "để lại(?= (?:sân|X\\d))", "rời"),
    (r"\bloses? ", "thua(?= (?:chính xác )?\\d)", "mất"),
    (r"\bonce this turn", "một khi lượt này", "một lần trong lượt này"),
    (r"\bbattle positions?", "vị trí (?:chiến đấu|trận chiến)", "tư thế chiến đấu"),
    (
        r"\btakes? control",
        "nắm quyền kiểm soát|giành quyền kiểm soát|kiểm soát|lấy quyền điều khiển",
        "giành quyền điều khiển",
    ),
    (r"\bcontrol", "kiểm soát", "điều khiển"),
    (r"\bshuffl", "xù|xáo trộn|trộn", "xáo"),
    (r"\bpiercing", "xuyên thấu|xuyên thủng", "xuyên giáp"),
    (
        r"\bgains? .{0,20}(?:ATK|DEF|LP|Life Points)",
        "lợi nhuận|thu được|đạt được|nhận được|kiếm được|có được|giành được",
        "tăng",
    ),
    (r"\bChain", "chuỗi|dây chuyền", "Chain"),
    (r"\bdestr", "tiêu diệt|phá hủy", "phá huỷ"),
    (r"\bfields?\b", "lĩnh vực(?: này)?|cánh đồng|sân trường|chiến trường", "sân"),
    (r"\bfield\b", "trường(?! hợp)", "sân"),
    (r"\bplayers?\b", "cầu thủ|máy nghe nhạc", "người chơi"),
    (r"\byou", "cậu|anh(?! (?:ta|ấy|hùng|em))", "bạn"),
    (r"\bSpecial Summon", "Triệu hồi Đặc biệt|triệu hồi đặc biệt", "Triệu hồi đặc biệt"),
)


def _sort(x: re.Match[str]) -> str:
    """Loại của một từ bổ nghĩa: chỉ nối "hoặc", "và" giữa những từ cùng loại."""
    if x["race"] or x["kind"]:
        return "kind"
    if x["mixed"] or x["level"] or x["link"] or x["rank"]:
        return "detail"
    return next(k for k in ("state", "attr", "pos", "name") if x[k])


def _name_phrase(m: re.Match[str]) -> str | None:
    """Cụm tiếng Việt của một cụm danh từ lá bài. None: để model tự dịch."""
    qty, mods, head, tail = m["qty"], m["mods"], m["head"], m["tail"]
    bare = re.match("(?:Spell|Trap).* Card|Spells?/Traps?", head)  # "activate Spell/Trap Cards"
    if not (qty or mods or tail or bare or head[0] in '"“'):
        return None
    if qty and not (mods or tail or bare) and re.match(r"(?:an|your) opponent's", qty, re.I):
        return None  # "an opponent's monster": model dịch đúng, che lại thì hỏng trật tự câu
    state, detail, kinds, names, attrs = [], [], [], [], []
    if m["set"]:
        state.append("úp")
    found = list(_MOD.finditer(mods))
    for x, after in zip_longest(found, found[1:]):
        gap = mods[x.end() : after.start() if after else len(mods)]
        join = {"or": " hoặc", "and": " và", "and/or": " và/hoặc"}.get(
            gap.strip(" ,"), "," if "," in gap else ""
        )
        if join and after and {bool(x["attr"]), bool(after["attr"])} == {True, False}:
            if not (x["race"] or after["race"]) or len(found) != 2:
                return None
            one, two = (f"hệ {y['attr']}" if y["attr"] else y["race"] for y in (x, after))
            kinds = [f"{one}{join}", two]  # "3 Warrior and/or DARK monsters"
            break
        if join and not x["name"] and (after is None or _sort(x) != _sort(after)):
            return None  # "Fusion or DARK monster": ghép tách ra thì sai nghĩa
        if x["state"]:
            state.append(_STATES[x["state"]] + join)
        elif x["mixed"]:
            detail.append(f"{x['mixed'].replace('Level', 'Cấp')}{_BOUND[x['mx']]}{join}")
        elif x["level"]:
            detail.append(f"Cấp {x['level']}{_BOUND[x['lv']]}{join}")
        elif x["link"]:
            detail.append(f"{x['link']}{_BOUND[x['lk']]}{join}")
        elif x["rank"]:
            detail.append(f"Rank {x['rank']}{_BOUND[x['rk']]}{join}")
        elif x["attr"]:
            attrs.append(x["attr"] + join)
        elif x["race"] or x["kind"]:
            word = x["race"] or x["kind"]
            if word.startswith("non-") and word != "non-Tuner":
                word = f"không phải {word[4:]}"
            kinds.append(word + join)
        elif x["pos"]:
            state.append(("ở thế công" if x["pos"].startswith("Attack") else "ở thế thủ") + join)
        else:
            names.append(
                x["name"]
                + {" and": " và", " or": " hoặc", " and/or": " và/hoặc", None: join}[x["join"]]
            )
    if attrs:
        detail.insert(0, "hệ " + " ".join(attrs))
    if any(x.startswith("Link-") for x in detail) and "Link" in kinds:
        kinds.remove("Link")  # "Link-3 Link Monster"
    if head[0] in '"“':
        noun = ""
        names.append(head)
    else:
        word = head.removesuffix("(s)")
        noun = next(vi for p, vi in _HEADS if re.fullmatch(p, word))
        if noun not in ("quái thú", "Token", "Tuner", "lá bài"):  # cùng cách gọi với MD_WORDS
            kinds = [
                re.sub(r"[A-Z][\w-]+", lambda k: _SPELL_KINDS.get(k[0], k[0]), k) for k in kinds
            ]
    count, after = "", ""
    if qty:
        low = qty.lower()
        if low[0].isdigit():
            count = qty.replace(" or ", " hoặc ").replace(" to ", " đến ")
        elif low.startswith("up to"):
            count = "tối đa " + qty.split()[-1]
        elif low.endswith("opponent's"):
            after = "đó của đối thủ" if low.startswith("that") else "của đối thủ"
        elif low.startswith("any"):
            count, after = "số lượng tuỳ ý", "của bạn" if low.endswith("your") else ""
        elif low.startswith("all"):
            count = "tất cả"
        elif low in ("a", "an"):
            count = "1"
        elif low == "each":
            count = "mỗi"
        elif low == "another":
            count, after = "1", "khác"
        elif low == "this":
            after = "này"
        elif low in ("that", "those"):
            after = "đó"
        elif low == "these":
            after = "này"
    if "or more" in (qty or ""):
        count, after = f"từ {qty.split()[0]}", "trở lên"
    rest = " ".join(x for x in (noun, *kinds, *names, *detail, *state) if x)
    end = next((vi for p, vi in _TAILS if tail and re.fullmatch(p, tail)), "")
    if m["of"]:
        which, after = _OF[m["of"]]
        count = f"{count} {which}".strip()
    out = " ".join(x for x in (count, rest, after, end) if x)
    return out[:1].upper() + out[1:] if m[0][0].isupper() and noun else out


def _unclear(m: re.Match[str]) -> bool:
    """Cụm có bổ nghĩa mà không ghép được: để nguyên cho model, không được bỏ bớt chữ."""
    return bool(m["qty"] or m["mods"] or m["tail"]) and _name_phrase(m) is None


def _noun(m: re.Match[str]) -> str:
    """Cụm danh từ đứng giữa câu tiếng Việt (chữ đầu không viết hoa theo động từ tiếng Anh)."""
    out = _name_phrase(m) or next(
        vi for p, vi in _HEADS if re.fullmatch(p, m["head"].removesuffix("(s)"))
    )
    return out[:1].lower() + out[1:] if out.startswith(("Tất", "Tối", "Mỗi", "Từ")) else out


def _counters(m: re.Match[str]) -> str:
    low = (m[1] or "").lower()
    count, after = low, ""
    if low.startswith("up to"):
        count = f"tối đa {low.split()[-1]}"
    elif low.endswith("or more"):
        count, after = f"từ {low.split()[0]}", "trở lên"
    elif low and not low[0].isdigit():
        count = {"all": "tất cả", "a": "1", "an": "1"}.get(low, "mỗi")
    return " ".join(x for x in (count, f"{m[2]} Counter", after) if x)


def _none_phrase(m: re.Match[str]) -> str:
    """ "you control no cards" -> "bạn không điều khiển lá bài nào"."""
    out = f"{_OWNERS[m['owner'].lower()]} không điều khiển {_noun(m)} nào"
    return out[:1].upper() + out[1:] if m[0][0].isupper() else out


def _verb_phrase(m: re.Match[str]) -> str:
    obj = {"it": "nó", "them": "chúng"}[m["pron"]] if m["pron"] else _noun(m)
    zone = ""
    if m["who"]:
        owner = "họ" if m["who"] == "their" else "bạn"
        zone = f" khỏi {_ZONES[m['zone']]}"
        if m["join"]:
            join = {"and/or": "và/hoặc", "or": "hoặc", "and": "và"}[m["join"]]
            up = " (lá ngửa)" if m["up"] else ""
            zone += f" {join} {_ZONES[m['zone2']]}{up}"
        zone += f" của {owner}"
    if m["verb"].lower().startswith("banish"):
        down = "" if not m["down"] else "úp " if "down" in m["down"] else "ngửa "
        what = f"{obj.replace(' từ ', ' khỏi ')}{zone}"
        # Một cách gọi: "loại khỏi trận", trừ khi câu đã nói loại khỏi đâu.
        if " khỏi " in what:
            out = f"loại {down}{what}"
        elif m["pron"]:
            out = f"loại {down}{what} khỏi trận"
        else:
            out = f"loại khỏi trận {down}{what}"
    else:
        # "Chọn 1 quái thú làm mục tiêu"; còn vế bổ nghĩa phía sau thì "chọn mục tiêu là ...".
        more = re.match(r" (?:with|that|whose|except|of|in|on|or|and)\b", m.string[m.end() :])
        out = f"chọn mục tiêu là {obj}{zone}" if more else f"chọn {obj}{zone} làm mục tiêu"
        if m["down"]:
            out += " úp" if "down" in m["down"] else " ngửa"
    if m["actor"]:
        out = f"đối thủ {'phải ' if m['must'] else ''}{out}"
    return out[:1].upper() + out[1:] if m[0][0].isupper() else out


def _same_case(source: str, vi: str) -> str:
    return vi[:1].upper() + vi[1:] if source[0].isupper() else vi


def _mask(text: str) -> tuple[str, list[str]]:
    found: list[str] = []

    def code(value: str) -> str:
        found.append(value)
        return f"X{len(found)}Z"

    def phrase(m: re.Match[str]) -> str:
        vi = _name_phrase(m)
        return m[0] if vi is None else code(vi)

    text = _TOKEN_STATS.sub(lambda m: code(m[0]), text)
    text = _COUNTERS.sub(lambda m: code(_counters(m)), text)
    text = _STAT.sub(
        lambda m: code(f"{m[3]} từ {m[1]} trở {'xuống' if m[2] in ('less', 'lower') else 'lên'}"),
        text,
    )
    text = _LP.sub(
        lambda m: code(
            f"LP{' của bạn' if m[1] else ''} từ {m[2]} trở "
            f"{'xuống' if m[3] in ('less', 'lower') else 'lên'}"
        ),
        text,
    )
    text = _PHASE.sub(
        lambda m: (
            code(
                " ".join(
                    x
                    for x in (
                        "Main Phase",
                        m[2],
                        m[1] and f"của {_DECKS[m[1].lower()]}",
                    )
                    if x
                )
            )
            if m[1] or m[2]
            else m[0]
        ),
        text,
    )
    text = _DRAW.sub(lambda m: code(f"{'R' if m[1] == 'D' else 'r'}út {m[2]} lá bài"), text)
    text = _TOP.sub(
        lambda m: code(f"{m[1] or ''} lá bài trên cùng của Deck {_DECKS[m[2]]}".strip()), text
    )
    for pattern, vi in _EARLY:
        text = pattern.sub(lambda m, vi=vi: code(_same_case(m[0], vi(m))), text)
    text = _ZONE_AT.sub(
        lambda m: code(
            f"ô{' của ' + _DECKS[m[1]] if m[1] in _DECKS else ''} mà {_POINTERS[m[2]]} chỉ tới"
        ),
        text,
    )
    text = _BY_BATTLE.sub(
        lambda m: code(
            "do giao chiến hoặc hiệu ứng lá bài của đối thủ"
            + (" trong lượt này" if m["now"] else "")
        ),
        text,
    )
    text = _EFFECT_OF.sub(
        lambda m: code(
            f"{'1 ' if m['one'] else ''}hiệu ứng {_EFFECT_NOUN.get(m['of'].lower(), 'Phép/Bẫy')}"
        ),
        text,
    )
    text = _NONE.sub(lambda m: m[0] if _unclear(m) else code(_none_phrase(m)), text)
    text = _VERB.sub(
        lambda m: m[0] if not m["pron"] and _unclear(m) else code(_verb_phrase(m)), text
    )
    text = _PHRASE.sub(phrase, text)
    text = _FIXED_RE.sub(lambda m: code(_FIXED[m.lastindex - 1][1] or m[0]), text)
    text = re.sub(r"(?<![\w-])(\d+) or more(?![\w-])", r"at least \1", text)
    text = re.sub(r"(?<![\w-])up to (\d+)(?![\w-])", lambda m: code(f"tối đa {m[1]}"), text)
    return text, found


def _restore(out: str, found: list[str]) -> str | None:
    """Thay mã bằng cụm. Mã mất, lặp hay lạ thì None."""
    seen = sorted(int(n) for n in _CODE.findall(out))
    if seen != list(range(1, len(found) + 1)):
        return None
    out = _CODE.sub(lambda m: found[int(m[1]) - 1], out)
    out = out.replace("và / hoặc", "và/hoặc").replace("của trong lượt", "của lượt")
    out = re.sub(r"\blà nhận (?=(?:các )?hiệu ứng)", "nhận ", out)
    out = re.sub(r"(?<!\w)là (trên sân|trong Mộ)", r"ở \1", out)
    # Từ cuối của model trùng từ đầu của cụm: "trả về" + "về tay".
    out = re.sub(r"(?<!bị )phá (huỷ|hủy) bởi", r"bị phá \1 bởi", out)
    return re.sub(r"(?<!\w)(về|đấu|đó|này|trong|của|khác|từ|bạn) \1(?!\w)", r"\1", out)


_BY = re.compile(r"\b(increas|reduc|decreas|lower)\w*(?: [^.;]*?)? by (?!battle)", re.I)
# "giảm Cấp của nó xuống 1", "tăng lên 2": model đổi "thêm bao nhiêu" thành "còn bao nhiêu".
_AMOUNT = re.compile(
    r"(?<!\w)(?:(?P<verb>[Tt]ăng hoặc giảm|[Gg]iảm hoặc tăng|[Tt]ăng|[Gg]iảm)(?!\w)|"
    r"(?P<up>(?:lên|xuống) (?:đến|tới|tối đa)|tối đa)(?= \d)|"
    r"(?P<how>lên|xuống|bằng|bởi|thêm|x)(?= (?:\d|X\d))|"
    r"(?P<of>(?:lên|xuống) (?:bằng|bởi|theo)|lên|xuống|bằng|bởi|theo)(?= (?:số|Cấp|tổng)))(?!\w)"
)


def _amounts(source: str, vi: str) -> str:
    """ "increase its Level by 1": "tăng ... thêm 1", "reduce ... by 1": "giảm ... đi 1"."""
    if not _BY.search(source):
        return vi
    now = ""

    def fix(m: re.Match[str]) -> str:
        nonlocal now
        if m["verb"]:
            now = "thêm" if m["verb"].lower() == "tăng" else "đi"
            return m[0]
        if not now or (m["how"] == "x" and " x " in source):
            return m[0]
        if m["up"]:
            return f"{now} tối đa" if "by up to" in source else m[0]
        if "bằng" in (m["how"] or m["of"]) and "equal" in source:
            return m[0]
        return f"{now} bằng" if m["of"] else now

    return _AMOUNT.sub(fix, vi)


def _wording(source: str, vi: str) -> str:
    vi = re.sub(r"(?<!\w)([Cc]ho )?đến khi (?=(?:End|Standby|Main|Battle) Phase)", r"\1đến ", vi)
    for word, said, right in _WORDING:
        if re.search(word, source, 0 if word == r"\bSet\b" else re.I):

            def keep_case(m: re.Match[str], right: str = right) -> str:
                return right[:1].upper() + right[1:] if m[0][:1].isupper() else right

            flags = 0 if word == r"\bSet\b" else re.I
            vi = re.sub(rf"(?<![\w])(?:{said})(?![\w])", keep_case, vi, flags=flags)
    vi = _amounts(source, vi)
    vi = re.sub(r"(?<!\w)trong chỉ(?!\w)", "chỉ trong", vi)
    if re.search("annot be targeted", source):
        vi = re.sub(r"([Kk]hông thể )(?=(?:được )?nhắm mục tiêu)(?:được )?", r"\1bị ", vi)
    if re.search(r"Normal Summons?/Sets?\b", source):
        vi = re.sub(
            r"Triệu hồi(?: thường)? ?/ ?(?:[Úú]p|Sets?|Đặt|Tập)(?: thường| bình thường)?(?!\w)",
            "Triệu hồi thường/úp",
            vi,
        )
    if "damage calculation" in source:
        vi = re.sub(
            r"(?<!chỉ )trong (?:quá trình |khi |lúc )?tính(?: toán)? sát thương(?! X)",
            "chỉ trong lúc tính sát thương"
            if re.search("during (?:that )?damage calculation only", source)
            else "trong lúc tính sát thương",
            vi,
        )
    vi = re.sub(r"(Cấp \d+) hoặc cao hơn(?!\w)", r"\1 trở lên", vi)
    vi = re.sub(r"(Cấp \d+) hoặc (?:thấp|ít) hơn(?!\w)", r"\1 trở xuống", vi)
    return re.sub(r"(?<!\w)(\d+) hoặc nhiều(?: hơn)?(?!\w)", r"ít nhất \1", vi)


def _said(name: str) -> bool:
    """ "Your opponent discards 1 card": hiệu ứng đặt trong ngoặc kép, không phải tên lá bài."""
    words = re.findall(r"[A-Za-z]+", name)
    small = [w for w in words if w.islower() and w not in _SMALL_WORDS]
    return len(words) >= 4 and len(small) >= 2 and len(small) * 2 >= len(words) - 2


def _sentence(source: str, translate: Callable[[str], str]) -> str:
    quoted: list[str] = []

    def inside(m: re.Match[str]) -> str:
        if not _said(m[0]) or not (vi := translate_phrases(m[0][1:-1], translate)):
            return m[0]
        quoted.append(m[0][0] + vi + m[0][-1])
        return f'"Q{len(quoted)}"'  # từ đây coi như một tên

    source = re.sub(_NAME, inside, source)
    done = _plain_sentence(source, translate)
    for i, vi in enumerate(quoted, 1):
        done = done.replace(f'"Q{i}"', vi)
    return done


def _plain_sentence(source: str, translate: Callable[[str], str]) -> str:
    masked, found = _mask(source)
    if found:
        if not _CODE.sub("", masked).strip(" .,;:()+-"):  # cả câu là cụm: khỏi gọi model
            done = _restore(masked, found)
        else:
            said = translate(masked)
            if said != masked:  # chữ Anh sót ngay trước mã
                said = re.sub(r"\bof (?=X\d+Z)", "của ", said)
            # "battles X1Z": model chen mã vào giữa "chiến đấu" hoặc bỏ mất chữ "với".
            for foe in re.findall(r"\bbattle[sd]? (?:with )?(X\d+Z)", masked):
                if "sát thương" in found[int(foe[1:-1]) - 1]:  # "battle damage you took"
                    continue
                said = re.sub(rf"chiến {foe}(?: đấu)?", f"chiến đấu với {foe}", said, flags=re.I)
                said = re.sub(rf"chiến đấu {foe}", f"chiến đấu với {foe}", said, flags=re.I)
            # Chép lại tiếng Anh ("in your, and can ..."): thường mất luôn chữ "không".
            done = (
                None
                if said != masked and _ENGLISH.search(said)
                else _restore(_wording(source, said), found)
            )
        if done is not None:
            return done[:1].upper() + done[1:]
    # Model làm rơi mã (hoặc không có cụm nào): chỉ che tên trong ngoặc kép, vẫn không được thì
    # dịch nguyên văn.
    names: list[str] = []

    def hide(m: re.Match[str]) -> str:
        names.append(m[0])
        return f"X{len(names)}Z"

    plain = re.sub(_NAME, hide, source)
    done = _restore(_wording(source, translate(plain)), names) if names else None
    return done if done is not None else _wording(source, translate(source))


def translate_phrases(text: str, translate: Callable[[str], str]) -> str:
    """Bản dịch hiệu ứng. Giữ xuống dòng, ● và thẻ; `translate` trả rỗng ở đâu thì cả kết quả
    rỗng."""
    text = _FROM_PLAY.sub(
        lambda m: ("B" if m[1] == "R" else "b") + _BANISH[m[2]][1:] + (m[3] or ""), text
    )
    text = re.sub(r"\b(Battle|Effect) Damage\b", lambda m: m[0].lower(), text)
    text = re.sub(r"\bother (monsters?|cards?) other than\b", r"\1 other than", text)
    hidden = re.sub(_NAME, lambda m: "x" * len(m[0]), text)  # "Dr. X": chấm trong tên
    out: list[str] = []
    start = 0
    spans = [(m.start(), m.end()) for m in _BREAK.finditer(hidden)]
    for begin, end in [*spans, (len(text), len(text))]:
        piece = text[start:begin]
        if re.search(r"[^\W\d_]", piece):
            done = _sentence(piece, translate)
            if not done:
                return ""
            done = re.sub(
                r"\b([Cc]ho )?[Đđ]ến (?:khi kết thúc|cuối) (?:trong )?lượt",
                lambda m: f"{m[1] or 'cho '}đến hết lượt",
                done,
            )
            # Vế sau dấu chấm phẩy viết thường như câu gốc ("; lá bài này ...").
            if piece[:1].islower() and text[:start].rstrip().endswith(";") and done[1:2].islower():
                done = done[:1].lower() + done[1:]
            out.append(done)
        else:
            out.append(piece)
        out.append(text[begin:end])
        start = end
    return "".join(out)
