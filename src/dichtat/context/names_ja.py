"""Tra cách đọc tên người Nhật viết bằng chữ Hán: 如月千早 là Kisaragi Chihaya.

Vì sao cần: model nhỏ trên máy (gemma4:e2b) hay đọc sai tên, có khi đọc theo âm Hán-Việt ("Như
Nguyệt Thiên Tảo") hoặc bỏ nguyên chữ Hán. Khi được cho sẵn cách viết qua `known_names` thì model
chép đúng. Bảng tra nằm trong app nên có ngay, không phải hỏi thêm model.

Chỉ nhận chỗ chắc là tên: họ và tên viết liền; chữ đứng riêng chỉ có nghĩa là tên người; hoặc chữ
đứng ngay trước kính ngữ (さん, くん, ちゃん...). "光", "桜" đứng một mình thì không đoán.

Bảng ten_nhat.tsv.gz: mỗi dòng "chữ Hán <tab> loại <tab> các cách đọc", loại h là họ, t là tên,
thêm * khi chữ đó cũng là từ thường, thêm - khi là tên hiếm (chỉ nhận khi có họ hay kính ngữ).
Loại x là từ thường hay tên nơi trông giống họ và tên viết liền (大西洋).
Cách đọc đầu là cách hay gặp nhất. Nguồn: mecab-ipadic (NAIST, ICOT) và
japanese-personal-name-dataset (MIT, shuheilocale), ghi trong ten_nhat.NGUON.txt.
"""

from __future__ import annotations

import gzip
import logging
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

log = logging.getLogger(__name__)

_TABLE = Path(__file__).with_name("ten_nhat.tsv.gz")

# Họ hay gặp trong truyện, game mà bảng nguồn không có hoặc xếp cách đọc hiếm lên trước.
_EXTRA_FAMILY = {
    "如月": "キサラギ",
    "神無月": "カンナヅキ",
    "水無月": "ミナヅキ",
    "小鳥遊": "タカナシ",
    "東雲": "シノノメ",
    "白銀": "シロガネ",
    "龍崎": "リュウザキ",
    "竜崎": "リュウザキ",
    "鷹宮": "タカミヤ",
    "久遠": "クオン",
    "綾波": "アヤナミ",
    "緋村": "ヒムラ",
    "虎杖": "イタドリ",
    "伏黒": "フシグロ",
    "釘崎": "クギサキ",
    "竈門": "カマド",
    "我妻": "アガツマ",
    "胡蝶": "コチョウ",
    "煉獄": "レンゴク",
    "時透": "トキトウ",
    "伊黒": "イグロ",
    "不死川": "シナズガワ",
}
_EXTRA_GIVEN = {
    "葵": "アオイ",
    "奏": "カナデ",
    "千早": "チハヤ",
    "千枝": "チエ",
    "一輝": "カズキ",
    "瑞希": "ミズキ",
    "涼": "リョウ",
    "義勇": "ギユウ",
}


class _Entry(NamedTuple):
    readings: tuple[str, ...]
    common: bool  # cũng là từ thường
    alone: bool  # đứng một mình cũng chắc là tên


class _Table(NamedTuple):
    family: dict[str, _Entry]
    given: dict[str, _Entry]
    blocked: set[str]


@lru_cache(maxsize=1)
def _table() -> _Table:
    table = _Table({}, {}, set())
    try:
        text = gzip.decompress(_TABLE.read_bytes()).decode("utf-8")
    except (OSError, EOFError, ValueError):
        log.warning("Không đọc được bảng tên Nhật %s, bỏ qua việc tra tên", _TABLE, exc_info=True)
        return table
    for line in text.splitlines():
        word, kind, readings = line.split("\t")
        if kind == "x":
            table.blocked.add(word)
            continue
        target = table.family if kind[0] == "h" else table.given
        target[word] = _Entry(
            tuple(readings.split()), kind.endswith("*"), len(kind) == 1 and len(word) >= 2
        )
    for word, reading in _EXTRA_FAMILY.items():
        old = table.family.get(word)
        rest = tuple(r for r in old.readings if r != reading) if old else ()
        table.family[word] = _Entry((reading, *rest), False, word not in ("胡蝶", "煉獄", "久遠"))
    for word, reading in _EXTRA_GIVEN.items():
        if entry := table.given.get(word):
            rest = tuple(r for r in entry.readings if r != reading)
            table.given[word] = entry._replace(readings=(reading, *rest))
    return table


_KANA = dict(
    zip(
        "アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホマミムメモヤユヨラリルレロワヲン"
        "ガギグゲゴザジズゼゾダヂヅデドバビブベボパピプペポヴ",
        "a i u e o ka ki ku ke ko sa shi su se so ta chi tsu te to na ni nu ne no ha hi fu he ho "
        "ma mi mu me mo ya yu yo ra ri ru re ro wa o n ga gi gu ge go za ji zu ze zo da ji zu de "
        "do ba bi bu be bo pa pi pu pe po vu".split(),
        strict=True,
    )
)
_SMALL = {"ャ": "a", "ュ": "u", "ョ": "o", "ァ": "a", "ィ": "i", "ゥ": "u", "ェ": "e", "ォ": "o"}

# Chữ Hán có âm bắt đầu bằng ウ: 松浦 là Matsuura, 井上 là Inoue, không rút gọn âm dài ở đó.
_U_START = re.compile("[浦内上植梅海瓜馬牛]")


def romaji(kana: str, kanji: str = "") -> str:
    """Katakana sang chữ Latinh kiểu Hepburn, không ghi âm dài: ソウタ là Sota."""
    out = ""
    double = False
    for i, ch in enumerate(kana):
        if ch == "ッ":
            double = True
            continue
        if ch in "ャュョ":
            base = out[:-1]
            out = base + ("" if base.endswith(("sh", "ch", "j")) else "y") + _SMALL[ch]
            continue
        if ch in _SMALL:
            out = out[:-1] + _SMALL[ch]
            continue
        part = _KANA.get(ch, "")
        if ch in "ウオ" and out[-1:] == "o" or ch == "ウ" and out[-1:] == "u":
            own_kanji = (
                ch == "ウ"
                and _U_START.search(kanji)
                and kana[i + 1 : i + 2] in set("ラチエメミリマシ")
            )
            last_o = ch == "オ" and i == len(kana) - 1 and len(kana) > 2  # トモオ là Tomoo
            if not own_kanji and not last_o:
                continue  # âm dài
        if double and part:
            part = ("t" if part.startswith("ch") else part[0]) + part
            double = False
        out += part
    return out.capitalize()


_RUN = re.compile("[\u4e00-\u9fff][\u4e00-\u9fff々ヶケノ]*")
_HONORIFIC_KANJI = re.compile(
    "(?<=.)(先輩|先生|君|嬢)$|(?<=..)(様|殿|氏|[部社店会隊課]長|夫人|夫妻|夫婦|教授|博士|選手|監督|容疑者"
    "|刑事|警部|議員|首相|船長|艦長|大佐|少佐|大尉|中尉|少尉|軍曹)$"
)
# "高さまで", "本どのくらい" không phải kính ngữ.
_HONORIFIC_KANA = re.compile(
    "さん(?!会)|くん|ちゃん|さま(?![でざ])|(?:サン|クン|チャン)(?![ァ-ヶー])|どの(?=[はがもをにへ、。!！?？]|$)"
)
# "行くんだ", "聞くんじゃない": くん ở đây là đuôi động từ, không phải cậu Kō.
_VERB_KU = re.compile(
    "[行書聞働泣続着置引向咲描吹叩抱焼解説磨届招省除突付騒欺驚敷巻履剥裂砕乾傾貫弾退抜解]くん"
    "|[歩動開響輝築導]くん[だでじすやなのねか]"
)
# Ngay sau một cụm đứng riêng mà là đuôi động từ thì cụm đó không phải tên: お家行きたい.
_OKURIGANA = re.compile(
    "[きしすせくけたてれるりらろえいうむめびべぶじさげ]|っ(?!て)|み(?![たんな])|ま[れりるっ]"
)
_NOT_ALONE = frozenset(
    (
        "完治 氷上 本目 大塔 一休 一行 一重 村中 町中 国中 間中 日中 小枝 小船 小熊 "
        "小鳥 小雨 朝霧 朝風 夕霧 馬上 板戸 観月 皆実 千羽 新人 上海 江戸 明治 大正 "
        "昭和 平成 令和 立山"
    ).split()
)
# Tên nơi mà bảng họ đọc khác: 神戸 đứng riêng là Kobe, chỉ là Kanbe khi gọi người.
_PLACES = {"神戸": "Kobe", "茨城": "Ibaraki", "佐渡": "Sado", "羽田": "Haneda"}
# Họ rất hay gặp nên đứng riêng cũng nhận, dù chữ đó có trong bảng từ thường.
_WELL_KNOWN = frozenset(
    (
        "山田 小川 上田 池田 三好 三輪 中原 八木 入江 内海 内野 古川 小倉 小山 小松 "
        "小池 大島 大川 大橋 大山 安住 宮城 山内 山岸 山川 山村 島田 川口 川端 望月 "
        "木戸 末永 本田 杉原 杉山 松山 柳川 柴山 栗山 桑原 桑田 水沢 浅見 滝口 滝川 "
        "片岡 牧野 猪口 真田 石垣 石山 神田 立花 筒井 結城 若松 荒木 藤本 赤木 赤松 "
        "近衛 金子 錦織 関口 青山 青木 青柳 風間 馬場 高木 高瀬 高見 高野 黒田 谷口 "
        "秋月 桧垣 早乙女 早瀬"
    ).split()
)
# Tên một chữ đủ quen để tin khi viết liền sau họ (小田茜). Chữ khác thì là từ ghép: 大草原, 高品質.
_ONE_KANJI_GIVEN = frozenset(
    "明学誠蒼翼駿凛凜蓮薫忍光実健剛勇進茂豊稔隆武守徹修聡智翔舞葵恵茜彰謙亮涼遥渚楓桜椿雅愛藍"
    "泉梓梢操円司匠樹陸仁猛毅剣圭奏響旭暁晶晃昴朔廉玲怜縁燈灯紬雫栞澪凪颯湊陽曜昌貴昇清博浩弘"
    "宏洋治勝優悠歩望希環静幸瞳律潤淳純順薰昭哲敦篤潔巌巖厳豪巧拓卓崇敬尊護衛保孝忠悟諭聖瑠琴"
    "鈴鏡霞霧櫻椋柊榊焔焰炎雷嵐疾隼鷹馨香杏梨桃苺碧翠緑"
)
# Đuôi chỉ nơi chốn, sự vật: 北京市, 白亜紀 không phải họ và tên.
_IMA_FAMILY = frozenset("今井 今村 今野 今西 今川 今田 今泉 今関 今岡 今枝 今永 今宮 今尾".split())
_THING = re.compile("[市県町村駅島川区郡国家語海洋紀城寺部店館]$")
# Đứng trước kính ngữ nhưng không phải tên người.
_NOT_NAMES = frozenset(
    (
        "一名 二名 三名 四名 五名 何名 皆 奥 神 王 姫 兄 姉 父 母 弟 妹 娘 息子 爺 "
        "婆 嫁 客 主 若 坊 孫 殿 仏 誰 何 旦那 伯父 叔父 伯母 叔母 親父 赤 猫 犬 "
        "熊 兎 鬼 天 女 男 子 隣 御 貴 聖 大学 医者 患者 店員 店長 社長 部長 会長 "
        "委員長 今 今日 昨日 明日 明後日 昨夜 今朝 今晩 今夜 毎日 昔 時 将来 最近 本当 "
        "当時 全部 是非 多分 勿論 本 高 深 長 月 日 星 晩 運 馬 一人 二人 三人 四人 "
        "大家 王子 王女 皇子 新人 一年 二年 三年 名無"
    ).split()
)


def _split(run: str, table: _Table) -> tuple[str, str] | None:
    """Tách họ và tên viết liền. Phải có ít nhất một nửa không phải từ thường."""
    if run in table.blocked or _THING.search(run) or "時代" in run:
        return None
    best: tuple[int, tuple[str, str]] | None = None
    for i in range(1, len(run)):
        family, given = table.family.get(run[:i]), table.given.get(run[i:])
        if family is None or given is None:
            continue
        if i == 1 and (len(run) < 3 or given.common):
            continue  # "大学", "山中": chữ đầu một chữ rất dễ nhầm
        if family.common and (given.common or len(run) - i == 1):
            continue
        if len(run) - i == 1 and run[i:] not in _ONE_KANJI_GIVEN:
            continue  # "大草原", "高品質"
        if i == 1 and not given.common and not given.alone:
            continue  # "西洋人": họ một chữ với tên hiếm
        if run[0] == "今" and (run[:i] not in _IMA_FAMILY or len(run) - i == 1):
            continue  # "今出発", "今野球"
        score = (0 if family.common else 2) + (0 if given.common else 1) + (1 if i == 2 else 0)
        if best is None or score > best[0]:
            best = (score, (run[:i], run[i:]))
    return best[1] if best else None


def find_ja_names(
    texts: Iterable[str], seen: dict[str, str] | None = None
) -> list[tuple[str, str]]:
    """Các tên người chắc chắn có trong những đoạn này: [(chữ gốc, cách viết)].

    `seen` giữ tên gọi đã gặp cùng họ hay kính ngữ ("一ノ瀬颯太", "颯太くん"), để lần sau "颯太"
    đứng một mình cũng nhận ra. Chữ cũng là từ thường (光, 桜) không ghi vào đó.
    """
    table = _table()
    seen = {} if seen is None else seen
    out: dict[str, str] = {}
    for text in texts:
        for m in _RUN.finditer(text):
            run = m.group()
            honorific = _HONORIFIC_KANJI.search(run)
            if honorific:
                run = run[: honorific.start()]
            called = bool(honorific) or bool(_HONORIFIC_KANA.match(text, m.end()))
            if run in out or run in _NOT_NAMES or text[: m.start()][-1:].isnumeric():
                continue
            if len(run) == 1 and not honorific and _VERB_KU.match(text, m.start()):
                continue
            family, given = table.family.get(run), table.given.get(run)
            if run in seen:
                out[run] = seen[run]
                continue
            if run in _PLACES and not called:
                out[run] = _PLACES[run]
                continue
            tail = _OKURIGANA.match(text, m.end())
            alone = run not in _NOT_ALONE and not tail and (run[0] != "今" or run in _IMA_FAMILY)
            if family and (called or (alone and (family.alone or run in _WELL_KNOWN))):
                out[run] = romaji(family.readings[0], run)
            elif given and (called or (alone and given.alone)):
                out[run] = romaji(given.readings[0], run)
                if called and not given.common:
                    seen[run] = out[run]
            elif not (tail and not called) and (pair := _split(run, table)):
                first, last = pair
                name = romaji(table.given[last].readings[0], last)
                out[run] = f"{romaji(table.family[first].readings[0], first)} {name}"
                if len(last) >= 2 and not table.given[last].common:
                    seen[last] = name
    return list(out.items())
