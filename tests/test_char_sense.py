"""Chọn lại chữ model đang phân vân theo câu, và ghép hai lần đọc của hai model."""

import types
from dataclasses import dataclass, field

import numpy as np
import pytest

from dichtat.engines.ocr import char_sense
from dichtat.engines.ocr.char_sense import CharSense, plain_reading, table_for, use_char_sense
from dichtat.engines.ocr.two_readers import TwoReaders, add_second_reader, merge


def line(chars, *steps, gap=True):
    """Đầu ra của model cho một dòng: mỗi bước là {chữ: độ chắc}, giữa hai chữ có một ô trống."""
    rows = []
    for step in steps:
        row = np.full(len(chars), 1e-6, dtype=np.float32)
        for char, p in step.items():
            row[chars.index(char)] = p
        rows.append(row)
        if gap:
            blank = np.full(len(chars), 1e-6, dtype=np.float32)
            blank[0] = 0.99
            rows.append(blank)
    return np.array(rows)


def read(lang, chars, *steps, gap=True):
    probs = line(chars, *steps, gap=gap)
    index = probs.argmax(axis=1)
    CharSense(lang, chars).fix(index, probs.max(axis=1), probs)
    out, before = "", 0
    for i in index:
        if i and i != before:
            out += chars[i]
        before = i
    return out


JA = ["blank", *"未末来世紀界レベルヘペ一ーABC01!", " "]


@pytest.mark.parametrize(
    "steps, expected",
    [
        ([{"末": 0.6, "未": 0.35}, {"来": 0.99}], "未来"),
        ([{"世": 0.99}, {"紀": 0.99}, {"未": 0.55, "末": 0.4}], "世紀末"),
        ([{"レ": 0.99}, {"ペ": 0.5, "ベ": 0.45}, {"ル": 0.99}], "レベル"),
    ],
)
def test_unsure_character_follows_the_sentence(steps, expected):
    assert read("ja", JA, *steps) == expected


def test_sure_characters_are_left_alone():
    # Tên riêng lạ mà model đã chắc thì không "sửa" thành từ quen.
    assert read("ja", JA, {"末": 0.95, "未": 0.04}, {"来": 0.99}) == "末来"


def test_digits_and_latin_letters_are_never_swapped():
    assert read("ja", JA, {"レ": 0.99}, {"0": 0.5, "一": 0.45}, {"1": 0.6, "ー": 0.3}) == "レ01"
    assert read("ja", JA, {"一": 0.5, "A": 0.45}, {"B": 0.9}) == "一B"


def test_change_never_joins_two_characters_into_one():
    # Hai chữ sát nhau không có ô trống: đổi thành chữ giống bên cạnh thì mất một chữ.
    got = read("ja", JA, {"世": 0.99}, {"末": 0.5, "世": 0.45}, {"界": 0.99}, gap=False)
    assert len(got) == 3


def test_traditional_chinese_uses_the_same_table():
    chars = ["blank", *"戰鬥門開始国國"]
    assert read("zh-tw", chars, {"戰": 0.99}, {"門": 0.5, "鬥": 0.45}, {"開": 0.99}, {"始": 0.99})[
        :2
    ] == ("戰鬥")


def test_table_scores_common_pairs_higher():
    for lang, a, b, c in (
        ("ko", "합", "니", "다"),
        ("ja", "ま", "し", "た"),
        ("zh", "一", "个", "人"),
    ):
        t = table_for(lang)
        assert t.score(t.code(a), t.code(b), t.code(c)) > t.score(
            t.code(a), t.code(b), t.code("뷁" if lang == "ko" else "鑫")
        )
        assert t.code("7") == t.code(" ") == t.code("x")


class FakeRec:
    """Bước nhận chữ của RapidOCR: đọc dòng hẹp trước, trả kết quả theo thứ tự đưa vào."""

    def __init__(self, chars, outputs):
        self.outputs = outputs  # bề rộng ảnh -> đầu ra của model
        self.postprocess_op = types.SimpleNamespace(character=chars)
        self.widths = []
        rec = self

        class Session:
            def __call__(self, batch):
                return np.stack([rec.outputs[w] for w in rec.widths])

            def infer_argmax(self, batch):
                probs = self(batch)
                return probs.argmax(axis=2), probs.max(axis=2)

        self.session = Session()

    def __call__(self, args):
        images = [args.img] if isinstance(args.img, np.ndarray) else args.img
        order = np.argsort(np.array([im.shape[1] / float(im.shape[0]) for im in images]))
        self.widths = [images[i].shape[1] for i in order]
        index, top = self.session.infer_argmax(None)
        texts, scores = [""] * len(images), [0.0] * len(images)
        for row, at in enumerate(order):
            before = 0
            for i in index[row]:
                if i and i != before:
                    texts[at] += self.postprocess_op.character[i]
                before = i
            scores[at] = float(top[row].min())
        return types.SimpleNamespace(txts=tuple(texts), scores=tuple(scores))


@dataclass
class Args:
    img: object = None
    return_word_box: bool = False


@dataclass
class FakeEngine:
    rec: FakeRec
    loads: int = field(default=0)

    def _load_rec_model(self):
        self.loads += 1
        return self.rec


def image(width):
    return np.zeros((10, width, 3), dtype=np.uint8)


def test_plugs_into_rapidocr_once_and_can_be_paused():
    rec = FakeRec(JA, {40: line(JA, {"末": 0.6, "未": 0.35}, {"来": 0.99})})
    engine = FakeEngine(rec)
    assert use_char_sense(engine, "ja")
    engine._load_rec_model()
    assert engine._load_rec_model()(Args([image(40)])).txts == ("未来",)
    with plain_reading():
        assert engine._load_rec_model()(Args([image(40)])).txts == ("末来",)
    assert engine._load_rec_model()(Args([image(40)])).txts == ("未来",)


def test_other_languages_and_other_rapidocr_versions_read_as_before(monkeypatch, tmp_path):
    engine = FakeEngine(FakeRec(JA, {40: line(JA, {"末": 0.6, "未": 0.35}, {"来": 0.99})}))
    assert not use_char_sense(engine, "en")
    assert not use_char_sense(object(), "ja")
    # Thiếu bảng đếm: vẫn đọc, không báo lỗi ra ngoài.
    monkeypatch.setattr(char_sense, "CharSense", lambda *a: (_ for _ in ()).throw(OSError("mất")))
    assert use_char_sense(engine, "ja")
    assert engine._load_rec_model()(Args([image(40)])).txts == ("末来",)


KO = ["blank", *"발뭉물크합니다까요12!", " "]


def test_merge_keeps_spaces_of_the_main_reading():
    main = [{"합": 0.9}, {" ": 0.9}, {"니": 0.5, "다": 0.4}, {"다": 0.9}]
    other = [{"합": 0.9}, {"니": 0.9}, {"다": 0.9}]
    assert merge(main, other, "ko") == "합 니다"
    # Chữ chỉ một bên thấy mà không chắc (vệt trên hình nền) thì bỏ, trừ khi bên kia không đọc gì.
    assert merge([{"!": 0.5}, *main], other, "ko") == "합 니다"
    assert merge([{"발": 0.5}], [], "ko") == "발"
    assert merge([{" ": 1.0}], [], "ko") == ""


def test_second_reader_only_sees_unsure_lines_and_answers_go_back_in_place():
    sure = line(KO, {"합": 0.99}, {"니": 0.99}, {"다": 0.99})
    unsure = line(KO, {"발": 0.99}, {"물": 0.55, "뭉": 0.4}, {"크": 0.99})
    second = line(KO, {"발": 0.99}, {"뭉": 0.95}, {"크": 0.99})
    main, other = (
        FakeRec(KO, {90: sure, 60: unsure, 30: unsure}),
        FakeRec(KO, {60: second, 30: second}),
    )
    engine, engine2 = FakeEngine(main), FakeEngine(other)
    assert use_char_sense(engine, "ko") and use_char_sense(engine2, "ko")
    add_second_reader(engine, engine2._load_rec_model, "ko")
    result = engine._load_rec_model()(Args([image(90), image(60), image(30)]))
    assert result.txts == ("합니다", "발뭉크", "발뭉크")
    assert other.widths == [30, 60]
    other.widths = []
    assert engine._load_rec_model()(Args([image(90)])).txts == ("합니다",)
    assert other.widths == []


def test_main_model_alone_while_the_second_is_missing_or_paused():
    unsure = line(KO, {"발": 0.99}, {"물": 0.55, "뭉": 0.4}, {"크": 0.99})
    main = FakeRec(KO, {60: unsure})
    asked = []
    engine = FakeEngine(main)
    use_char_sense(engine, "ko")
    add_second_reader(engine, lambda: asked.append(1), "ko")
    reader = engine._load_rec_model()
    assert isinstance(reader, TwoReaders) and reader.session is main.session
    assert len(reader(Args([image(60)])).txts[0]) == 3
    with plain_reading():
        assert reader(Args([image(60)])).txts == ("발물크",)
    assert asked == [1]
