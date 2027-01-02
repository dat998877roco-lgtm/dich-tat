"""Câu có thẻ định dạng được dịch cả câu, thẻ trả về đúng chỗ."""

from __future__ import annotations

import pytest

from dichtat.app.mod_text import translate_pieces
from dichtat.core.models import Segment


def run(text: str, answers: dict[str, str]) -> tuple[str, list[str]]:
    asked: list[str] = []

    def translate(segs: list[Segment]) -> dict[int, str]:
        asked.extend(s.text for s in segs)
        return {s.region_id: answers.get(s.text, s.text.upper()) for s in segs}

    return translate_pieces(text, translate, ready=lambda _: None), asked


@pytest.mark.parametrize("tags", [("{b}", "{/b}"), ("<color=#f00>", "</color>")])
def test_whole_sentence_keeps_the_tag_around_its_word(tags: tuple[str, str]) -> None:
    a, b = tags
    found, asked = run(
        f"A {a}brave{b} new world.",
        {"A X1Z new world.": "Một thế giới mới X1Z.", "brave": "dũng cảm"},
    )
    assert found == f"Một thế giới mới {a}dũng cảm{b}."
    assert asked == ["A X1Z new world.", "brave"]


def test_lone_placeholder_stays_inside_the_sentence() -> None:
    found, _ = run("You have {0} keys.", {"You have X1Z keys.": "Bạn có X1Z chìa khoá."})
    assert found == "Bạn có {0} chìa khoá."


def test_lost_code_falls_back_to_pieces() -> None:
    found, asked = run("Open the <b>red</b> door.", {"Open the X1Z door.": "Mở cửa."})
    assert found == "OPEN THE <b>RED</b> DOOR."
    assert "Open the" in asked


def test_tag_around_the_whole_line_is_not_masked() -> None:
    _, asked = run("<b>Start game</b>", {})
    assert asked == ["Start game"]


def test_lines_stay_lines() -> None:
    found, _ = run("A <i>big</i> dog\nRun", {"A X1Z dog": "Một con chó X1Z"})
    assert found == "Một con chó <i>BIG</i>\nRUN"


@pytest.mark.parametrize("text", ["Time left: %02d:%02d", "Got %s and {0} now"])
def test_printf_slots_are_not_touched(text: str) -> None:
    found, asked = run(text, {})
    assert all("%" not in piece and "{" not in piece for piece in asked)
    for slot in ("%02d", "%s", "{0}"):
        assert found.count(slot) == text.count(slot)


def test_percent_sign_is_not_a_slot() -> None:
    _, asked = run("50% damage", {})
    assert asked == ["50% damage"]


def test_tag_at_the_start_is_part_of_the_sentence() -> None:
    found, _ = run("<b>Sword</b> found here", {"X1Z found here": "Tìm thấy X1Z ở đây"})
    assert found == "Tìm thấy <b>SWORD</b> ở đây"
