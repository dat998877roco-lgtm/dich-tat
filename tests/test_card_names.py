"""Tên lá bài giữ nguyên tiếng Anh khi dịch cho Master Duel."""

from __future__ import annotations

import sqlite3

import pytest

from dichtat.app.card_names import load_names, translate_keeping_names, xunity_preload


def _fake(answers):
    asked = []

    def translate(text):
        asked.append(text)
        return answers(text)

    return translate, asked


def test_quoted_names_come_back_in_english():
    translate, asked = _fake(lambda t: t.replace("Add 1", "Thêm 1").replace("or", "hoặc"))
    text = 'Add 1 "Dark Magician" or “Blue-Eyes” card.'
    assert (
        translate_keeping_names(text, translate) == 'Thêm 1 "Dark Magician" hoặc "Blue-Eyes" card.'
    )
    assert asked == ['Add 1 "ZX1" hoặc "ZX2" card.'.replace("hoặc", "or")]


@pytest.mark.parametrize("bad", ['Thêm 1 "Z X1".', 'Thêm 1 "ZX1" ZX1.', "Thêm 1."])
def test_mangled_code_falls_back_to_the_plain_translation(bad):
    translate, asked = _fake(lambda t: bad if "ZX1" in t else "Thêm 1 Hắc Pháp Sư.")
    assert translate_keeping_names('Add 1 "Dark Magician".', translate) == "Thêm 1 Hắc Pháp Sư."
    assert len(asked) == 2


def test_whole_line_card_name_is_not_sent_to_the_model():
    translate, asked = _fake(lambda t: "x")
    assert translate_keeping_names("Dark Magician", translate, {"Dark Magician"}) == "Dark Magician"
    assert asked == []


def test_names_are_read_from_the_card_database(tmp_path):
    path = tmp_path / "cards.cdb"
    assert load_names(path) == frozenset()
    db = sqlite3.connect(path)
    db.execute("create table texts (id integer, name text)")
    db.execute("insert into texts values (1, 'Dark Magician'), (2, '')")
    db.commit()
    db.close()
    assert load_names(path) == {"Dark Magician"}


def test_preload_file_escapes_what_xunity_reads_as_syntax():
    text = xunity_preload(["A=B", "#tag", "a//b"], {"Close": "Đóng"})
    assert text == "A\\=B=A\\=B\nClose=Đóng\n"


def test_game_terms_are_kept_whole_and_lose_the_code_quotes():
    def model(line):
        return line.replace("Special", "Đặc biệt").replace("Play", "Chơi")

    assert translate_keeping_names("Play Yu-Gi-Oh! MASTER DUEL", model, screen=True) == (
        "Chơi Yu-Gi-Oh! MASTER DUEL"
    )
    assert translate_keeping_names(
        'Special Bundle "Blue-Eyes" (2 URs guaranteed)', model, screen=True
    ) == ('Đặc biệt Bundle "Blue-Eyes" (Chắc chắn có 2 UR)')
    assert translate_keeping_names("Synchro Summoning", model, screen=True) == "Triệu hồi Synchro"


def test_bundle_names_and_capitals_after_a_full_stop():
    def keep(text):
        return translate_keeping_names(text, lambda line: line, screen=True)

    assert keep('"Sky Thunder" Mate Bundle') == '"Sky Thunder" Bundle Mate'
    assert keep("Duel Field Bundle (2 URs Guaranteed)") == "Bundle sân Duel (Chắc chắn có 2 UR)"
    assert keep("Back again! Happy New Year!") == "Back again! Chúc mừng năm mới!"
    assert keep("Here! New support cards for") == "Here! Lá bài hỗ trợ mới for"
    assert keep("Checkmate") == "Checkmate"
