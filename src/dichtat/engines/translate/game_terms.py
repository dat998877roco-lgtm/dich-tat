"""Bảng từ game mà bộ dịch nhanh hay hiểu sai hẳn nghĩa, dùng cho `game_sense.py`.

Lấy từ khoảng 430 câu game thử trên model thật (31/12/2026): "Evasion rate" thành "tỷ lệ trốn
thuế", "Your party member" thành "Đảng viên của anh", "Headshot" thành "ảnh chụp đầu", アイテム
thành "mặt hàng", 아이템을 thành "hệ thống", MPが足りない thành "không đủ nghị sĩ". Câu mẫu và chữ
thay do dự án tự soạn.

Mỗi dòng chỉ ghi nghĩa sai đã thấy model viết ra. Từ có nghĩa thường ngày thì có cột chặn.
"""

from __future__ import annotations

# Tiếng gốc -> cách viết khác cùng nghĩa mà model hiểu đúng.
SOURCE: dict[str, list[tuple[str, str]]] = {
    "ja": [
        (r"会心(?=の?ダメージ)", "クリティカル"),
        (r"((?:ミッション|クエスト|イベント|チャレンジ)を(?:[0-9]+回)?)クリア", r"\1完了"),
        (r"(?<=ゲームを)クリア(?=し|する)", "完了"),
        (r"クールタイム", "クールダウン"),
        (r"(?<![ァ-ヶー])錬金(?!術)", "錬金術"),
        (r"討伐(?=依頼)", "クエスト"),
        (r"討伐対象を", "目標の敵を"),
        (r"(?<=ボスを)討伐|(?<=敵を)討伐", "撃破"),
        (r"^マッチング中(?=です|。|$)", "対戦相手を検索中"),
    ],
    "ko": [
        (r"중독 ?피해", "독 피해"),
        (r"^중독되었", "독에 걸렸"),
        (r"중독된 (?=적|대상|몬스터)", "독에 걸린 "),
        (r"(?<=강화 |귀환 |축복 |이동 )주문서|주문서(?=를 (?:읽|펼|외))", "두루마리"),
        (r"(최대 |아군 전체의 |아군의 |자신의 |파티원의 )체력이", r"\1HP가"),
        (r"(최대 |아군 전체의 |아군의 |자신의 |파티원의 )체력을", r"\1HP를"),
        (r"(?<![가-힣])체력이(?= (?:부족합|0이|0으로|가득))", "HP가"),
        (r"(?<![가-힣])뽑기(?=를 (?:하|진행))", "가챠"),
        (r"상태 ?이상을 (?:해제|제거)", "해로운 효과를 제거"),
        (r"(?<![가-힣])시전(?= 중)", "스킬 사용"),
        (r"(?<![가-힣])의뢰를 (?=수락|완료|포기)", "퀘스트를 "),
        (r"(?<![가-힣])도감(?=에|을)", "컬렉션"),
        (r"장착(?=하(?:세요|시겠|십시오))", "장비"),
        (r"^매칭 중(?=입니다|$)", "상대를 찾는 중"),
        (r"(?<![가-힣])다이아(?=가|를|는)", "다이아몬드"),
    ],
}

_POLITICS = (
    r"\b(?:elections?|politic\w*|parliament|senate|vot(?:e[ds]?|ers?|ing)|communist|"
    r"democrat\w*|republican\w*|labou?r|conservative|liberal|socialist|ruling|opposition|"
    r"minister|president|government|congress|nazi|birthday|dinner|costume)\b"
)
_CLEARED = (
    r"(?= (?:(?:the|all|this|a|your|every|each|any|[0-9]+) )*"
    r"(?:(?:daily|weekly|main|side|bonus|first|last|final) )?"
    r"(?:missions?|quests?|dungeons?|stages?)\b)"
)

# Câu tiếng Anh -> câu dễ dịch hơn; cột ba: câu có chữ này thì để nguyên.
ENGLISH: list[tuple[str, str, str]] = [
    # Mệnh lệnh nhiệm vụ trong game hành động (vòng 103). Ý lấy từ bảng câu của
    # agesdnd/gta5-online-tr (MIT); mã và chữ Việt viết riêng.
    (
        r"\blose (?:the (?:cops?|police|law|feds|heat(?=\W*$))|(?:your|the) wanted level)\b",
        "escape from the police",
        "",
    ),
    (r"^scope out(?= (?:the|a|an|their) )", "scout", ""),
    (
        r"(?<=\binfiltrate the )compound\b|(?<=\bescape the )compound\b|"
        r"(?<=\benter the )compound\b|(?<=\bleave the )compound\b|"
        r"(?<=\bscout the )compound\b|(?<=\bsearch the )compound\b",
        "facility",
        r"\b(?:chemical|word|sentence|eye|interest|fracture)\b",
    ),
    (r"^loot (?:the|their) (?:bodies|corpses)\b", "search the bodies", ""),
    (r"^mount(?= (?:your|the) horse\b)", "get on", ""),
    (r"\bcleared" + _CLEARED, "completed", ""),
    (r"\b(?:clear|beat)" + _CLEARED, "complete", ""),
    (r"\bcleared the game\b", "completed the game", ""),
    (r"(?<=complete the )stage\b|(?<=completed the )stage\b", "level", r"\bstage (?:play|set)\b"),
    (
        r"\bparty(?= (?:leaders?|members?|invites?|invitations?|slots?|(?:has|have|was) "
        r"(?:been )?disbanded)\b)|\bparty(?= must have [\w ]+ members)|"
        r"(?<=\bjoin a )party(?= to enter\b)",
        "team",
        _POLITICS,
    ),
    (r"\b(kicked|removed|expelled) from the party(?=\W*$)", r"\1 from the team", _POLITICS),
    (
        r"^mine(?= (?:[0-9]+ |some |the )?(?:iron|gold|coal|copper|silver|tin|stones?|rocks?|"
        r"ores?|crystals?|diamonds?|minerals?)\b)",
        "dig up",
        r"\b(?:is|are|was|were)\b",
    ),
    (r"\brespec your character\b", "reset your character's skill points", ""),
]

# Câu tiếng Anh, chữ Việt sai, chữ đúng, câu có chữ này thì để nguyên.
VIETNAMESE: list[tuple[str, str, str, str]] = [
    (
        r"\b(?:other|more|all|online|nearby|enemy|new|[0-9]+) players\b|"
        r"\bplayers? (?:online|joined|left|connected|found|ready|limit|count|name)\b",
        "cầu thủ",
        "người chơi",
        r"\b(?:football|soccer|basketball|baseball|tennis|hockey|rugby|coach|stadium|league|team"
        r"|goals?|match|sports?)\b",
    ),
    (
        r"^(?:wait|waiting) for (?:your|the) crew\b",
        "phi hành đoàn|thủy thủ đoàn",
        "đội",
        r"\b(?:ship|boat|plane|board)\b",
    ),
    (r"\bbounty targets?\b", "tiền thưởng", "truy nã", ""),
    (r"^(?:hack|use|find) the keypad\b", "bàn phím", "bảng số", ""),
    (
        r"\b(?:team )?lives left\b",
        "cuộc sống bên trái|cuộc sống(?: đội)? còn lại",
        "mạng còn lại",
        "",
    ),
    (
        r"\bevasion\b",
        "trốn thuế|(?:sự )?(?:trốn tránh|lẩn tránh|lảng tránh|trốn chạy)",
        "né tránh",
        r"\b(?:tax\w*|police|law|legal|fiscal|court|responsib\w*|questions?|irs)\b",
    ),
    (r"\bevad(?:e|es|ed|ing)\b.*\b(?:attacks?|hits?|blows?)\b", "trốn tránh|lẩn tránh", "né", ""),
    (
        r"\b(?:your|my|player|open(?:ed)?|full|the|in|from|to) inventory\b|"
        r"\binventory (?:is |was )?(?:full|slots?|space|screen|menu)\b",
        "hàng tồn kho|tồn kho|kiểm kê|hàng hóa",
        "túi đồ",
        r"\b(?:stores?|warehouses?|stock\w*|company|business|suppl\w+|sales|retail\w*|shops?|"
        r"dealers?|factory|account\w*|museum|police)\b",
    ),
    (
        r"\bheadshots?\b",
        "(?:bức )?ảnh chụp đầu|chụp (?:ảnh )?đầu",
        "bắn trúng đầu",
        r"\b(?:photo\w*|actors?|actress\w*|agents?|resume|profile|camera|model\w*|portfolio)\b",
    ),
    (
        r"^(?:\w+'s )?defen[sc]e\b.*(?:[0-9]|increas|reduc|decreas|lower|rais|drop)|"
        r"\b(?:increas\w*|reduc\w*|lower\w*|decreas\w*|ignor\w*)\b.*\bdefen[sc]e\b",
        "quốc phòng|hàng phòng ngự",
        "phòng thủ",
        r"\b(?:ministry|minister|department|spending|budgets?|national|pentagon|billion|million|"
        r"coach|goals?|league|military|nato)\b",
    ),
    (
        r"\bmatchmaking\b",
        "mai mối",
        "ghép trận",
        r"\b(?:marr\w+|couples?|dat(?:e|es|ing)|brides?|love|wedding|mother|aunt|agency)\b",
    ),
    (
        r"\bgauges?\b.*\b(?:full|fill\w*|empty|accumulat\w*|charged?|maxed)\b|"
        r"\b(?:ultimate|special|skill|hp|mp|stamina|energy|break|burst|rage|limit) "
        r"(?:\w+ )?gauges?\b",
        "máy đo|đồng hồ đo|thước đo|thiết bị đo",
        "thanh",
        r"\b(?:fuel|gas|tires?|tyres?|pressure|temperature|rain|oil|car|tank)\b",
    ),
    (
        r"\b(?:re)?spawn(?:ing)? (?:points?|locations?|areas?)\b",
        "(?:điểm|nơi|địa điểm|vị trí|khu vực) (?:sinh sản|đẻ trứng)",
        "điểm hồi sinh",
        r"\b(?:fish|salmon|trout|eggs?|frogs?|river)\b",
    ),
    (
        r"\bspawn(?:s|ed|ing)?\b",
        "sinh sản|đẻ trứng|sinh đẻ",
        "xuất hiện",
        r"\b(?:fish\w*|salmon|trout|eggs?|frogs?|rivers?|coral|seasons?|breed\w*|females?|"
        r"oysters?|sea)\b",
    ),
    (
        r"\b(?:during|in) the cast\b.*\b(?:cancel\w*|interrupt\w*)\b",
        "trong (?:suốt |lúc |quá trình )?(?:dàn )?diễn viên",
        "trong lúc niệm phép",
        "",
    ),
    (
        r"\bcast(?:ing)? (?:time|speed)\b|"
        r"\b(?:while|when|cancel(?:led|ed)?|stop|start|interrupted (?:while|during)) casting\b",
        "đúc|casting|dàn diễn viên|diễn viên",
        "niệm phép",
        r"\b(?:iron|metal|steel|bronze|films?|movies?|actors?|actress\w*|roles?|director|show|"
        r"mou?lds?|votes?|series|fishing)\b",
    ),
    (
        r"\bcast(?:s|ing)? (?:the |a |your |this )?(?:skills?|magic|abilit(?:y|ies))\b",
        "đúc",
        "thi triển",
        "",
    ),
    (
        r"\btanks?\b.*\b(?:healers?|dps|aggro|taunts?|raids?)\b|"
        r"\b(?:healers?|dps|aggro|taunts?)\b.*\btanks?\b",
        "(?:chiếc )?xe tăng",
        "tank",
        r"\b(?:army|battalion|shells?|crew|soldiers?|artillery|air raids?|german|soviet)\b",
    ),
    (
        r"\bhealers?\b.*\b(?:tanks?|dps|aggro|raids?|party|team|down|role|revive)\b|"
        r"\b(?:tanks?|dps|aggro|raids?|party|team|protect|revive|heal)\b.*\bhealers?\b",
        "người chữa bệnh|người chữa lành|thầy lang|thầy thuốc",
        "người hồi máu",
        r"\b(?:village|herbs?|wise|traditional|sick|patients?|disease)\b",
    ),
    (r"\bout of ammo\b", "(?:ra|thoát) khỏi (?:đạn dược|đạn)", "hết đạn", ""),
    (
        r"^(?:low health|health (?:is |has been )?(?:fully )?(?:low|restored))\b|"
        r"\bhealth (?:has been|is|was) (?:fully |partially )?restored\b|"
        r"\bhealth of (?:all|the|your|an?|nearby|whole)\b.*\b(?:all(?:y|ies)|party|team\w*|"
        r"enem\w+|units?|targets?)\b|"
        r"\b(?:all(?:y|ies)|enem(?:y|ies)|target|opponent)'?s? health\b",
        "sức khỏe|sức khoẻ",
        "máu",
        r"\b(?:doctor|hospital|illness|surgery|treatment|mental|public|care|exercise)\b",
    ),
    (r"\bfast[- ]travel(?:s|ed|ing)?\b", "du lịch nhanh|đi nhanh", "dịch chuyển nhanh", ""),
    (
        r"\b(?:log-?in|daily|weekly|attendance|streak|xp|exp|experience|damage|attack|defen[sc]e|"
        r"score|combo|stats?|victory|winning|clear|critical|guild|event|start(?:ing)?) "
        r"(?:\w+ )?bonus(?:es)?\b|"
        r"\bbonus (?:damage|xp|exp|experience|points?|stats?|loot|rounds?|stages?|attack|health|"
        r"defen[sc]e|armou?r|speed|units?)\b",
        "(?:khoản )?tiền thưởng",
        "thưởng",
        r"\b(?:salary|company|employees?|jobs?|paychecks?|managers?|sales|christmas|cash|money|"
        r"contract|bank)\b",
    ),
    (
        r"\benchant(?:s|ed|ing|ments?)?\b.*\b(?:weapons?|armou?rs?|items?|gear|swords?|levels?|"
        r"scrolls?|equip\w*|slots?|books?|tables?|damage|bonus|blades?|rings?|bows?|staffs?|"
        r"staves|enem\w+|materials?)\b|"
        r"\b(?:weapons?|armou?rs?|items?|gear|swords?|scrolls?|equip\w*|apply|elemental|rings?|"
        r"blades?|staffs?|bows?)\b.*\benchant(?:s|ed|ing|ments?)?\b",
        "(?:sự |bùa )?(?:mê hoặc|quyến rũ|say mê|bùa mê)|bùa mê|sự bỏ bùa|bỏ bùa",
        "phù phép",
        r"\b(?:evening|smile|beaut\w+|music|voice|audience|garden|she|he|her|him|castle)\b",
    ),
    (r"\bpick(?:s|ed|ing)? (?:the|a|this|that) lock\b", "chọn (?:cái |ổ )?khóa", "cạy khóa", ""),
    (
        r"\b(?:summon|call|ride|feed|buy|unlock\w*|your|flying) (?:\w+ )?mounts?\b",
        "giá treo|giá đỡ|giá gắn",
        "thú cưỡi",
        r"\b(?:camera|wall|tripod|brackets?|tv|lens|screws?|monitor|phone)\b",
    ),
    (
        r"\b(?:last|load|return to|restart|from (?:the|a|your)|next|nearest) (?:\w+ )?checkpoint\b|"
        r"\bcheckpoint (?:reached|saved|loaded)\b",
        "(?:trạm|chốt|điểm) (?:kiểm soát|kiểm tra)|trạm gác",
        "điểm lưu",
        r"\b(?:police|borders?|security|soldiers?|guards?|military|army|passports?|papers|"
        r"patrol|cars?|road)\b",
    ),
    (
        r"\bhost\b.*\b(?:game|match|lobby|session|server|room|disconnect\w*|kick\w*)\b",
        "chủ nhà|người dẫn chương trình|người chủ trì",
        "chủ phòng",
        r"\b(?:dinner|guests?|house|tv|shows?|wedding|olympics?|country|city|world cup|"
        r"tournament)\b",
    ),
    (
        r"\b(?:field|raid|guild|world|mini|final|dungeon|area|event) boss(?:es)?\b|"
        r"\bboss (?:rooms?|battles?|fights?)\b|\bagainst (?:\w+ )?boss(?:es)?\b|"
        r"\bboss has (?:spawned|appeared|emerged)\b",
        "(?:tên |các )?(?:ông chủ|sếp|đại ca|ông trùm)",
        "trùm",
        r"\b(?:my|his|her|our|their) boss\b|\b(?:office|company|job|salary|mafia|lawsuit)\b",
    ),
    (r"\bdefus\w+ (?:the |a |this )?(?:bomb|mine|c4|explosives?)\b", "xoa dịu", "gỡ", ""),
    (r"\bplant(?:s|ed|ing)? (?:the |a )?(?:bomb|c4|explosives?)\b", "trồng", "đặt", ""),
    (
        r"\bturn(?:ed|ing)? in\b.*\bquests?\b",
        "biến thành|rẽ vào|chuyển sang|trở thành|quay vào",
        "trả",
        "",
    ),
    (
        r"\bcrit(?:ical)? (?:chance|rate)\b",
        "(?:cơ hội|tỷ lệ|tỉ lệ) (?:tiêu chí|crit|chỉ trích|phê bình)",
        "tỷ lệ chí mạng",
        "",
    ),
    (
        r"\bincoming damage\b|\bdamage (?:multiplier|modifier|scal\w+)\b",
        "thiệt hại|hư hại|tổn thương",
        "sát thương",
        "",
    ),
    (
        r"\bcomplete[ds]? (?:the|this|all) levels?\b",
        "trình độ|cấp độ|mức độ",
        "màn",
        r"\b(?:course|language|english|exam|school)\b",
    ),
]

_NOT_HURT = (
    "髪|毛先|肌|台風|経済|精神的|心に|地震|頭皮|紫外線|会社|車体|歯"
    "|지진|홍수|태풍|화재|경제|재산|보험|주민|시민|정신적|모발|두피|지역|마을|친구"
)
_NOT_ITEM = "通販|ファッション|コーデ|価格|送料|販売中|패션|쇼핑|배송"
_ITEM_WORD = (
    "mặt hàng|vật dụng|món hàng|hạng mục|"
    r"(?<!danh )(?<!chuyên )(?<!tiết )(?<!thư )(?<!đề )(?<!hạng )mục(?! (?:tiêu|đích|lục|nát|sư))"
)

# Tiếng gốc nói rõ nghĩa: tiếng gốc, chữ Việt sai, chữ đúng, tiếng gốc có chữ này thì để nguyên.
KNOWN: list[tuple[str, str, str, str]] = [
    (
        r"ダメージ|데미지|대미지|피해(?:량|를 (?:입|주|받|줍|흡수)|가 .*(?:증가|감소))",
        "(?<!đơn vị )(?:thiệt hại|hư hại|hư hỏng|tổn thương)",
        "sát thương",
        _NOT_HURT,
    ),
    (r"アイテム|아이템", _ITEM_WORD, "vật phẩm", _NOT_ITEM),
    (
        r"エンチャント|인챈트|마법 ?부여",
        "(?:sự |bùa )?(?:mê hoặc|quyến rũ|say mê)|bùa mê|bỏ bùa",
        "phù phép",
        "",
    ),
    (r"倍率|배율", "(?:độ |sự )?phóng đại", "hệ số", "カメラ|レンズ|望遠|顕微|카메라|렌즈|현미경"),
    (r"手札|デッキ|山札|(?<![가-힣])덱", "(?:tấm )?thẻ(?: bài)?", "lá bài", ""),
    (r"詠唱", "tụng kinh|ca hát|hát|hô vang", "niệm phép", "寺|僧|経を"),
    (
        r"攻撃を(?:ガード|防御)|공격을 (?:방어|막)",
        "bảo vệ (?:khỏi )?(?:các |những )?(?:cuộc|đòn) tấn công",
        "đỡ đòn tấn công",
        "",
    ),
    (r"MP|ＭＰ", "(?:các |những )?(?:nghị sĩ|nghị viên)", "MP", "議員|議会|의원"),
    (
        r"防御力|방어력",
        "hàng phòng ngự|quốc phòng|sự phòng thủ|hệ thống phòng thủ",
        "sức phòng thủ",
        "",
    ),
    (r"(?<![가-힣])탱커", "(?:chiếc )?xe tăng", "tank", ""),
    (
        r"(?<![가-힣])힐러(?!리)|ヒーラー",
        "người chữa bệnh|người chữa lành|thầy lang",
        "người hồi máu",
        "",
    ),
    (
        r"ボス(?=を?(?:討伐|撃破|攻略)|部屋|に挑|が出現)|(?:ギルド|フィールド|レイド|ワールド)ボス"
        r"|(?:길드|필드|레이드|월드|던전|중간|최종|라스트) ?보스"
        r"|(?<![가-힣])보스 ?(?:전(?![가-힣])|방(?![가-힣])|몬스터|레이드)"
        r"|(?<![가-힣])보스.{0,30}(?:처치|격파|공략|토벌|출현)|번째 보스",
        "ông chủ|sếp|đại ca|ông trùm",
        "trùm",
        "회사|직장|사장|마피아|조폭|조직",
    ),
    (
        r"인벤토리|インベントリ",
        "hàng tồn kho|tồn kho|kiểm kê",
        "túi đồ",
        "倉庫|在庫|창고 관리|재고",
    ),
    (r"宝箱|보물 ?상자", "(?:hộp|ngực) (?:kho báu|châu báu|báu vật)", "rương kho báu", ""),
    (
        r"覚醒(?:素材|させ|段階)|각성(?!제)",
        "thức dậy|đánh thức|kích thích|tỉnh dậy",
        "thức tỉnh",
        "",
    ),
]

# Bước giữa của Nhật, Hàn ra sai: tiếng gốc, chữ tiếng Anh sai, chữ đúng, tiếng gốc chặn.
PIVOT: list[tuple[str, str, str, str]] = [
    (r"아이템", r"^system(?= already\b)", "This item is", "시스템"),
    (r"아이템", r"\bsystem(s?)\b", r"item\1", "시스템"),
    (r"공격력", r"\b[PM]\. ?Atk\b\.?", "attack power", ""),
    (r"実績.{0,16}(?:解除|解放|アンロック)", r"\b(?:performances?|results)\b", "achievement", ""),
    (
        r"実績.{0,16}(?:解除|解放|アンロック)",
        r"\b(?:removed|lifted|discontinued|released|eliminated|cancell?ed)\b",
        "unlocked",
        "",
    ),
    (r"パリィ", r"\b(?:Paris|Pary)\b", "parry", "パリ(?!ィ)"),
]
