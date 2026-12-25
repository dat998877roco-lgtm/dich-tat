"""Bản dịch nháp giữ đúng số viết theo vạn và ức (万, 億, 만, 억)."""

import pytest

from dichtat.engines.translate.keep_names import translate_keeping
from dichtat.engines.translate.keep_numbers import (
    convert,
    mask,
    mask_digits,
    unmask,
    value,
    vietnamese,
)


@pytest.mark.parametrize(
    ("text", "number"),
    [
        ("2億", 200_000_000),
        ("２億１６００万", 216_000_000),
        ("9千3百万", 93_000_000),
        ("二十五万", 250_000),
        ("一万五千", 15_000),
        ("两万七", 27_000),
        ("三万零五", 30_005),
        ("1.6万亿", 1_600_000_000_000),
        ("38.395亿", 3_839_500_000),
        ("5만 3천", 53_000),
        ("이천오백억", 250_000_000_000),
        ("3억 5천만", 350_000_000),
        ("1억 5천", 150_000_000),
    ],
)
def test_reads_numbers(text, number):
    assert value(text) == number


@pytest.mark.parametrize(
    ("number", "text"),
    [
        (50_000, "50.000"),
        (123_456, "123.456"),
        (200_000_000, "200 triệu"),
        (1_500_000_000, "1,5 tỷ"),
        (3_074_600_000_000, "3.074,6 tỷ"),
        (2_345_678, "2.345.678"),
    ],
)
def test_writes_the_vietnamese_way(number, text):
    assert vietnamese(number) == text


@pytest.mark.parametrize(
    ("text", "masked", "numbers"),
    [
        ("6億人です", "37人です", ["600 triệu"]),
        ("三万五到五万", "37到43", ["35.000", "50.000"]),
        ("오만 원만 줘", "37 원만 줘", ["50.000"]),
        ("천만달러야", "37달러야", ["10 triệu"]),
        ("有了，五十万股", "有了，37股", ["500.000"]),
        ("2조 달러", "37 달러", ["2.000 tỷ"]),
        ("370万km", "43 km", ["3,7 triệu"]),  # 37 đã có trong câu thì lấy số khác
    ],
)
def test_masks_large_numbers(text, masked, numbers):
    got, used = mask(text)
    assert got == masked
    assert [n for _, n in used] == numbers


@pytest.mark.parametrize(
    "text",
    [
        "5000円",
        "数百万の人",  # hàng triệu
        "何百万もの",
        "수백만 명",
        "수 백만 번",
        "몇 백만 원",
        "千百万人民",
        "百万長者",  # triệu phú
        "万里長城",
        "100万分の1",
        "千万不要去",  # nhất định đừng
        "失礼千万",
        "十万火急",
        "150-200万吨",
        "二、三万人",
        "５～６万円",
        "5에서 6만 명",
        "3분의 1만 남았어",
        "一百七十至一百八十万",
        "以百万美元计",
        "오만한 태도",  # kiêu ngạo
        "천만에요",
        "이만 가봐야 해",
        "만약 비가 오면",
        "제 5조를 근거로",  # điều 5
        "백조의 호수",  # hồ thiên nga
        "폭스 6, 조종 불능",
        "이구만",
    ],
)
def test_leaves_other_words_alone(text):
    assert mask(text) == (text, [])


def test_unmask_accepts_spelled_and_glued_numbers():
    used = [(37, "200 triệu")]
    assert unmask("Giá 37 đô la.", used) == "Giá 200 triệu đô la."
    assert unmask("ba mươi bảy người", used) == "200 triệu người"
    assert unmask("37yen", used) == "200 triệu yen"


@pytest.mark.parametrize("text", ["Không có số", "37 và 37", "37 triệu", "3,37", "137"])
def test_unmask_rejects_changed_numbers(text):
    assert unmask(text, [(37, "200 triệu")]) is None


def test_lost_number_keeps_the_name_and_the_plain_translation():
    asked = []

    def translate(texts):
        asked.append(list(texts))
        return ["Zorin có tiền" if "37" in t else "Zorin có 2 tỷ" for t in texts]

    out = translate_keeping(["如月は2億円"], {"如月": "Kisaragi"}, translate, mask_numbers=mask)
    assert out == ["Kisaragi có 2 tỷ"]
    assert asked == [["Zorinは37円"], ["Zorinは2億円"]]


def test_lost_name_and_number_ends_with_the_plain_translation():
    out = translate_keeping(
        ["如月は2億円", "空"],
        {"如月": "Kisaragi"},
        lambda texts: ["mất hết" for _ in texts],
        mask_numbers=mask,
    )
    assert out == ["mất hết", "mất hết"]


def test_numbers_are_left_to_the_model_unless_asked():
    assert translate_keeping(["2億円"], {}, lambda texts: list(texts)) == ["2億円"]


def test_written_numbers_can_be_left_to_the_model():
    assert mask_digits("五万人") == ("五万人", [])
    assert mask_digits("5万人") == ("37人", [(37, "50.000")])


def test_convert_writes_the_number_into_the_source():
    assert convert("6.37亿美元，比去年的5亿") == "637 triệu美元，比去年的500 triệu"
    assert convert("5만 달러") == "50.000 달러"
    assert convert("3十万山", ["十万山"]) == "3十万山"


def test_a_name_with_a_number_character_stays_a_name():
    out = translate_keeping(
        ["二十万山と3万人"], {"二十万山": "Nijū"}, lambda texts: list(texts), mask_numbers=mask
    )
    assert out == ["Nijūと30.000 人"]


def test_cache_key_changes_only_for_sentences_with_big_numbers():
    """Bản dịch cũ của câu có 万, 億, 만, 억 trong cache có thể sai hàng: khóa của chúng đổi. Khóa
    các câu khác giữ nguyên, để bộ nhớ dịch của người dùng không mất."""
    import hashlib
    import json

    from dichtat.context.cache_key import make_cache_key
    from dichtat.context.normalize import normalize_text

    def old_key(text):
        payload = {
            "t": normalize_text(text),
            "src": "ja",
            "tgt": "vi",
            "p": "web",
            "g": 0,
            "m": "m",
        }
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def key(text):
        return make_cache_key(
            text,
            target_lang="vi",
            source_lang="ja",
            profile_name="web",
            glossary_version=0,
            model="m",
        )

    assert key("こんにちは") == old_key("こんにちは")
    assert key("2億ドルの赤字") != old_key("2億ドルの赤字")
    assert key("5만 달러") != old_key("5만 달러")
