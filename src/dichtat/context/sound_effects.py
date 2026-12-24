"""Chữ tượng thanh, tượng hình tiếng Nhật trong truyện tranh: tra bảng, không gọi model.

Model nhỏ hay dịch sai loại chữ này: Gemma 4 E2B dịch "シーン" (im phăng phắc) thành "Cảnh",
"ガチャ" (tiếng mở cửa) thành "Gacha". Chỉ dùng khi bật Đọc truyện tranh: trong game, "ガチャ"
đúng là gacha. Chỉ nhận khi cả đoạn là một chữ tượng thanh, lời thoại không bị đụng tới.
TranslationService.lookup dùng bảng khi ctx.comic (window_mode đang dò bong bóng thoại), nguồn
tiếng Nhật hoặc tự nhận, đích tiếng Việt; kết quả coi là bản dịch cuối, không gọi model.

Thread nghiên cứu vòng 7 (25/12/2026): Gemma 4 E2B với lời dặn của app dịch sai khoảng nửa trong 16
từ thử; trên 888 dòng manga của JVR, bảng nhận 93 dòng, đều là chữ tượng thanh, không nhận nhầm
lời thoại nào (phần lớn bảng lấy từ chính kho đó nên chưa nói được độ phủ trên truyện thật).

Phần lớn bảng lấy từ lilyzono-rs/JVR, data/sfx_lexicon.json (Apache-2.0), bản
79bcce3d62bd44f86c08e8448045324e0ae96aac; đã đổi sang chữ thường, sửa vài cách ghi, bỏ từ dễ
nhầm nghĩa và thêm các từ ở cuối bảng.
"""

from __future__ import annotations

import re
import unicodedata

_JVR = """
ドン=rầm|ドーン=ầm|バン=đùng|バーン=bùm|バキッ=bốp|ボキッ=rắc|ベキッ=rắc|ガシャン=xoảng
パリーン=choang|メキメキ=răng rắc|ミシミシ=kẽo kẹt|ドサッ=bịch|ボタッ=bộp|ズドン=uỳnh
ゴツン=cốp|ペシッ=bép|パシン=chát|ガツン=bụp|ビシッ=phập|キンッ=keng|ギインッ=keng
チャリン=leng keng|チリン=leng keng|チーン=ting|ゴーン=boong|カランコロン=lách cách
カチッ=tách|カチリ=tách|ガチャ=cạch|バタン=sầm|ギィィ=két|ピッ=bíp|プルルル=reng reng
パシャッ=tách|ジリリリ=reng reng|ガタンゴトン=xình xịch|ガタン=cộp|ゴソゴソ=sột soạt
ペラッ=soạt|ザッ=xoạt|シュタッ=vụt|サッ=xoẹt|シュパッ=xoẹt|ビュン=vút|ヒュー=vút
パタパタ=lộp độp|タタタッ=lộp cộp|コツコツ=cộc cộc|トコトコ=lệt xệt|スタスタ=phăm phăm
フラフラ=loạng choạng|ヨロヨロ=lảo đảo|キュッ=kít|ピタッ=khựng|バッ=phắt|ズルッ=trượt
ペコリ=cúi đầu|ギロッ=liếc sắc|シーン=im phăng phắc|ゴゴゴゴ=ầm ầm ầm|ザワッ=xào xạc
ザワザワ=xôn xao|キラッ=lóe sáng|キラキラ=lấp lánh|ピカッ=lóe|モクモク=nghi ngút
ユラユラ=chập chờn|ドヨーン=u ám|ゾクッ=rùng mình|ヒヤッ=lạnh gáy|ドキッ=thình thịch
ドキドキ=thình thịch|ズキン=nhói|ビクッ=giật mình|ギクッ=chột dạ|ガーン=sét đánh
イラッ=bực mình|プルプル=run bần bật|ニコッ=tủm tỉm|ニヤッ=cười khẩy|ジトッ=nhìn chằm chằm
ポカーン=ngây người|ホッ=thở phào|ヒソヒソ=thì thầm|ボソッ=lầm bầm|ブツブツ=lẩm bẩm
クスクス=cười khúc khích|ゴクッ=ực|ワーワー=nháo nhào|ギャーギャー=oai oái|ザアア=rào rào
ポタッ=tí tách|ポツポツ=lộp độp|ビュービュー=vi vu|パチパチ=tí tách|シューッ=xì
プシュー=xì hơi|サクッ=rụm|シュッ=vút
"""
_THEM = """
ドドドド=ầm ầm|ゴクリ=ực|ジーッ=nhìn chằm chằm|ワイワイ=rộn ràng|スヤスヤ=khò khò
ペコペコ=cúi rạp|ニヤニヤ=cười nham nhở|ニコニコ=cười tươi|ワクワク=háo hức|ソワソワ=bồn chồn
オロオロ=luống cuống|モジモジ=ngượng nghịu|ガクガク=run lẩy bẩy|ブルブル=run cầm cập
ガクッ=sụp xuống|ガタガタ=lạch cạch|コンコン=cốc cốc|ピンポーン=kính coong|ボーッ=ngẩn ngơ
モグモグ=nhồm nhoàm|パクッ=ngoạm|グゥゥ=ọc ọc|ドクン=thịch|ドクンドクン=thình thịch
バシッ=bốp|バシャッ=tõm|ザバーン=ào|ドボン=tùm|ビリビリ=xoẹt xoẹt|ズズズ=xì xụp
"""
_MARKS = re.compile(r"[\s!?.,:;\-\u2010-\u2015\u2025\u2026\u2600-\u27bf\u3001\u3002\u30fb]+")
_LONG = re.compile(r"([ァ-ヺ])\1{2,}")


def _light(text: str) -> str:
    """Bỏ dấu câu, đuôi ッ, ký hiệu ♡♪; giữ dấu kéo dài: 'シ〜〜ン…' và 'シーン!!' là một."""
    s = re.sub("[~\u301c]", "ー", unicodedata.normalize("NFKC", text))
    s = _LONG.sub(r"\1\1", _MARKS.sub("", s))
    return re.sub(r"[ッっ]+$", "", re.sub(r"ー+", "ー", s))


def _key(text: str) -> str:
    """Như _light, bỏ thêm dấu kéo dài ở cuối: 'ドキドキー' là 'ドキドキ'."""
    return re.sub(r"[ーッっ]+$", "", _light(text))


def _to_katakana(text: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in text)


_PAIRS = [p.split("=") for p in (_JVR + _THEM).replace("\n", "|").split("|") if p]
_TABLE = {_key(ja): vi for ja, vi in reversed(_PAIRS)} | {_light(ja): vi for ja, vi in _PAIRS}
# Khóa một chữ sau khi bỏ đuôi ("ピッ" còn "ピ"): phải thấy đuôi ッ hoặc ー mới nhận.
_TAIL = re.compile(r"[ッっー]")


def translate_sfx(text: str) -> str | None:
    """Bản dịch của một chữ tượng thanh, None nếu đoạn không phải chữ tượng thanh có trong bảng.
    Giữ dấu chấm than của bản gốc."""
    key = _key(text)
    if not key or len(key) > 8:
        return None
    vi = _TABLE.get(_light(text)) or _TABLE.get(key)
    if vi is None and len(key) >= 3:  # viết bằng hiragana: "どきどき"
        vi = _TABLE.get(_to_katakana(key))
    if vi is None or (len(key) == 1 and not _TAIL.search(text)):
        return None
    marks = "!" * min(2, unicodedata.normalize("NFKC", text).count("!"))
    return vi[0].upper() + vi[1:] + marks
