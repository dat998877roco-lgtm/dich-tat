"""Nhận tên người Hàn và phiên âm chữ Latinh: 강태혁 là Kang Tae-hyuk.

Vì sao cần: bộ dịch nhanh dịch tên theo nghĩa hay theo âm gần giống (창배 thành "ngọn giáo", 최상기
thành "tốt nhất"). Tên viết bằng chữ Latinh thì nó giữ nguyên.

Từ thường trùng khuôn tên nằm trong tu_han.txt, nguồn ghi trong tu_han.NGUON.txt.

Tiếng Hàn không viết hoa tên, nên chỉ nhận khi có dấu hiệu rõ:
- họ và tên liền nhau;
- tên đứng trước "씨", "군", "선배";
- tên được gọi bằng "아/야";
- tên có đuôi thân mật "이" (수현이는).
Cả hai âm tiết còn phải là âm hay dùng đặt tên. Tên đã gặp một lần thì những lần sau đứng một
mình cũng nhận.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)


def _pairs(text: str) -> dict[str, str]:
    words = text.split()
    return dict(zip(words[::2], words[1::2], strict=True))


# Họ hay gặp (họ hiếm trùng quá nhiều từ thường) và cách viết quen dùng trong phụ đề, truyện dịch.
_FAMILY = _pairs(
    "김 Kim 이 Lee 박 Park 최 Choi 정 Jung 강 Kang 조 Cho 윤 Yoon 장 Jang 임 Lim "
    "한 Han 오 Oh 서 Seo 신 Shin 권 Kwon 황 Hwang 안 Ahn 송 Song 류 Ryu 유 Yoo "
    "홍 Hong 전 Jeon 고 Ko 문 Moon 양 Yang 손 Son 배 Bae 백 Baek 허 Heo 남 Nam "
    "심 Shim 노 Noh 곽 Kwak 성 Sung 차 Cha 주 Joo 민 Min 남궁 Namgoong 독고 Dokgo "
    "황보 Hwangbo 제갈 Jegal 선우 Sunwoo 사공 Sagong 서문 Seomun"
)
# Gần như chỉ là họ, ít khi mở đầu một từ thường.
# Người nổi tiếng có cách viết riêng.
_KNOWN = {"김정은": "Kim Jong-un", "김정일": "Kim Jong-il", "김일성": "Kim Il-sung"}
_SURE_FAMILY = frozenset("김박최")

# Âm tiết hay dùng đặt tên, chỗ thứ nhất và chỗ thứ hai.
_FIRST = frozenset(
    "민서지수현준영진성재동태승상경정은혜미유하예채소윤주선연희순옥명병창철광기규근건강금나도"
    "대덕만무문범보봉삼석세송숙시신아안애양언용우원월인일종중찬천춘치필학한해형호홍화환효훈흥"
    "가국권균남노라래백빈슬완의익초판길말복분점"
)
_SECOND = frozenset(
    "민서지수현준영진성재태승경정은혜미윤주선연희순옥철광규근건숙석섭식아애열엽용우욱운원율인"
    "일종찬춘택필혁형호홍화환훈흠빈배범복봉국권균녀남례란림린모상실심웅중창천표학길돌덕구기령"
    "룡만량록산솔슬완향늘"
)


# Từ thường trông giống họ và tên viết liền.
_NOT_FULL = frozenset(
    (
        "조준경 권태기 전화국 한명일 "
        "한명만 배하지 안아준 권하지 권하기 남은량 안나서 안가서 김순경 최순경 이병은 "
        "민병은 민병인 이점은 오점인 성언은 강하구 장하구 남보기 이금은 이일은 오시길 "
        "신경모 정석은 남남서 오천은 차상은 이기심 한일은 조만아 남은건 한말은 한분은 "
        "안하지 안하기 주소록 백분율 조슬린 이해심 허영심 신나서 신천홍 성찬식 남보지 "
        "이길지 이길수 이삼일 이대일 임신녀 김치국 황천길 노래란 배양균 배양기 고말은 "
        "박아서 이미지 한국인 유치원 강아지 정치인 강남구 노하우 문화재 유대인 최우선 "
        "정보원 이래서 차가운 정해진 강서구 신천지 강수량 서초구 남양주 강점기 문학상 "
        "강동구 노원구 성명서 전화기 양천구 전성기 이태원 조지아 문화원 민영화 강의실 "
        "성동구 정보국 고용주 손수건 심해서 조선인 전시실 정수기 한국식 강대국 고아원 "
        "이주민 정치학 서유기 장신구 황무지 송아지 유태인 이동식 전용기 남동구 서양인 "
        "심정지 유원지 강해서 한국학 송신기 유인원 유성구 이정표 유의미 전국구 주소지 "
        "손재주 조수석 조치원 강우량 고인돌 유아인 고지서 유아기 한라산 신시아 정해서 "
        "허가서 전문지 한중일 신도림 고시원 안시성 유성우 정치범 양치기 조종석 서양식 "
        "황금기 신기록 주인공 최신식 이민자 배우자 문지기 고용인 정신병 전두엽 이방인 "
        "장애인 성인식 신호기 주정뱅이 이상형 정상인 서명서 문신이 오만원 이만원 한시름 "
        "이제서 전해라 주하리 고형사 최형사 정고자 한민족 한반도"
    ).split()
)
# "조금" + "만", "주인" + "은": danh từ với trợ từ hay hậu tố một âm tiết, không phải họ và tên.
_SUFFIX = frozenset("은만인중지기길선실용일화성학원권형율식진세수주아상호량")
_MORE_WORDS = frozenset(
    (
        "만원 하길 길지 길수 은건 말은 아심 지광 진국 수영 예중 해수 심중 순이 천운 봉기 상중 "
        "하기 선산 라일 정만 하실 하구 하지 가기 가서 나서 나실 남남 천원 치기 말지 해기 건서 "
        "훈남 병균 예일"
    ).split()
)
_WORDS = Path(__file__).with_name("tu_han.txt")


@lru_cache(maxsize=1)
def _everyday() -> frozenset[str]:
    """Từ thường hai âm tiết trùng khuôn tên (상태, 연구). Thiếu bảng thì không dò tên nữa."""
    try:
        return frozenset(_WORDS.read_text(encoding="utf-8").split()) | _MORE_WORDS
    except OSError:
        log.warning("Không đọc được %s, bỏ qua việc dò tên người Hàn", _WORDS, exc_info=True)
        return frozenset()


_JOSA_CODA = (
    "은|이|을|과|이랑|이나|아|이야|이에요|이다|이라고|이라는|이라|이죠|이지|이네|이었|이여|으로"
)
_JOSA_OPEN = "는|가|를|와|랑|나|야|예요|다|라고|라는|라|죠|지|네|였|여|로"
_JOSA_ANY = (
    "의|에게|에게서|한테|한테서|도|만|부터|까지|처럼|보다|하고|께서|께|에|입니다|입니까|인데|이고|인가"
    "|씨|님|군|양|선생|선생님|교수|박사|대리|과장|부장|사장|회장|형사|기자|감"
    "독|선수|대표|선배|동무|동지"
)
_MORE = "(?:은|는|이|가|을|를|의|에게|한테|도|만|과|와|랑|하고|께서|처럼|보다|입니다|이다)?"
_TAIL_CODA = re.compile(
    f"(?:(?:{_JOSA_CODA}|{_JOSA_ANY}){_MORE}|이(?:{_JOSA_OPEN}|{_JOSA_ANY}){_MORE})?"
)
_TAIL_OPEN = re.compile(f"(?:(?:{_JOSA_OPEN}|{_JOSA_ANY}){_MORE})?")
# Đuôi thân mật "이" rồi mới tới trợ từ: chỉ tên người mới có (수현이는).
_NICK = re.compile(f"이(?:{_JOSA_OPEN}|의|에게|한테|도|만|처럼|보다|하고|네|한테서)")
_CALL_AFTER = re.compile(
    r" ?(?:씨|군|양|선배|동무|동지|오빠|언니|누나|형|아가씨)"
    r"(?:님)?(?![가-힣])"
    r"| ?씨[는가를의도와께한]"
)
_END = re.compile(r"\s*(?:[,.!?~…]|$)")
_WORD = re.compile("[가-힣]+")


def _coda(ch: str) -> bool:
    return (ord(ch) - 0xAC00) % 28 != 0


# Âm tiết thứ hai trùng trợ từ ("이안은" là Ian + 은): chỉ nhận những tên thật sự quen.
_LIKE_JOSA = {
    "은": frozenset("지정성고세예혜주하시가채영경재나소조"),
    "란": frozenset("영미혜애경순숙"),
    "만": frozenset("상종영동재병성기태수철용경광"),
}


def _shaped(name: str) -> bool:
    if name[0] not in _LIKE_JOSA.get(name[1], name[0]):
        return False
    return name[0] in _FIRST and name[1] in _SECOND


def _given(name: str) -> bool:
    return _shaped(name) and name not in _everyday()


def _tail_ok(last: str, tail: str) -> bool:
    return bool((_TAIL_CODA if _coda(last) else _TAIL_OPEN).fullmatch(tail))


def find_ko_names(
    texts: Iterable[str], seen: dict[str, str] | None = None
) -> list[tuple[str, str]]:
    """Các tên người chắc chắn có trong những đoạn này: [(chữ gốc, cách viết)].

    `seen` giữ tên gọi đã nhận ra ở đoạn trước, để lần sau tên đó đứng một mình cũng nhận.
    """
    seen = {} if seen is None else seen
    if not _everyday():
        return []
    out: dict[str, str] = {}
    texts = list(texts)
    for text in texts:
        for m in _WORD.finditer(text):
            word = m.group()
            rest = text[m.end() :]
            if len(word) < 2 or not _given(word[:2]):
                _full_name(word, out, seen)
                continue
            name, tail = word[:2], word[2:]
            called = tail in ("", "이") and _CALL_AFTER.match(rest) or _CALL_AFTER.fullmatch(tail)
            hail = tail == ("아" if _coda(name[1]) else "야") and _END.match(rest)
            nick = _coda(name[1]) and _NICK.fullmatch(tail)
            if called or hail or nick:
                seen.setdefault(name, romanize(name))
                out[name] = seen[name]
            else:
                _full_name(word, out, seen)
    if seen:
        for text in texts:
            for m in _WORD.finditer(text):
                name, tail = m.group()[:2], m.group()[2:]
                if name in seen and _tail_ok(name[-1], tail):
                    out[name] = seen[name]
                    if tail[:1] == "이" and len(tail) > 1:
                        out[name + "이"] = seen[name]
    return list(out.items())


def _full_name(word: str, out: dict[str, str], seen: dict[str, str]) -> None:
    if word[:3] in _KNOWN:
        out[word[:3]] = _KNOWN[word[:3]]
        return
    for size in (2, 1):
        family, name, tail = word[:size], word[size : size + 2], word[size + 2 :]
        if len(name) < 2 or family not in _FAMILY or word[: size + 2] in _NOT_FULL:
            continue
        if size == 1 and word[2] in _SUFFIX and word[:2] in _everyday():
            continue
        # Kim, Park, Choi gần như chỉ là họ, nên cả tên trùng từ thường cũng tin được: 김하늘.
        fits = _shaped(name) if family in _SURE_FAMILY else _given(name)
        if fits and _tail_ok(name[1], tail):
            if name in _everyday():
                out[family + name] = f"{_FAMILY[family]} {romanize(name)}"
                return
            seen.setdefault(name, romanize(name))
            out[family + name] = f"{_FAMILY[family]} {seen[name]}"
            return


_ONSET = "g kk n d tt r m b pp s ss - j jj ch k t p h".replace("-", "_").split()
_VOWEL = "a ae ya yae eo e yeo ye o wa wae oe yo u wo we wi yu eu ui i".split()
_CODA = "_ k k k n n n t l k m p l l p l m p p t t ng t t k t p t".split()
# Cách viết quen trong phụ đề và truyện, khác phiên âm chuẩn của Hàn Quốc.
_USUAL = _pairs(
    "현 hyun 영 young 수 soo 우 woo 준 joon 희 hee 경 kyung 정 jung 성 sung 주 joo "
    "규 kyu 기 ki 구 goo 광 kwang 권 kwon 균 kyun 철 chul 훈 hoon 문 moon 순 soon 숙 "
    "sook 욱 wook 운 woon 윤 yoon 중 joong 범 bum 병 byung 명 myung 혁 hyuk 형 "
    "hyung 이 yi 두 doo 무 moo 건 gun"
)


def romanize(name: str) -> str:
    """Tên gọi hai âm tiết: 태혁 là Tae-hyuk."""
    parts = []
    for ch in name:
        n = ord(ch) - 0xAC00
        plain = _ONSET[n // 588] + _VOWEL[n % 588 // 28] + _CODA[n % 28]
        parts.append(_USUAL.get(ch) or plain.replace("_", ""))
    return "-".join(parts).capitalize()
