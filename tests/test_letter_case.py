"""Chữ game tiếng Anh VIẾT HOA HẾT, Viết Hoa Từng Chữ đổi về cách viết thường trước khi dịch."""

import pytest

from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.firefox_mt import FirefoxDraftTranslator
from dichtat.engines.translate.letter_case import calm, is_shouted, is_title

RARE = {"elena", "roe", "yendor", "geralt", "zorin"}  # từ model chỉ quen khi viết hoa


def pieces(word: str) -> int:
    return 3 if word in RARE else 1


@pytest.mark.parametrize(
    ("text", "plain"),
    [
        ("MAX SQUAD SIZE", "Max squad size"),
        ("HE'S TRAPPED US! RUN!", "He's trapped us! Run!"),
        ("I'M LOW ON HP", "I'm low on HP"),
        ("DR. SMITH IS IN JAPAN", "Dr. Smith is in Japan"),
        ("INVENTORY", "Inventory"),
        (
            "THE M.E. HASN'T STARTED IN THE U.S.A. YET.",
            "The M.E. hasn't started in the U.S.A. yet.",
        ),
        ("I. SEE. YOU.", "I. See. You."),
        ("ELENA FROST", "Elena Frost"),
        ("Select an Armor", "Select an armor"),
        ("Enter the Dungeon", "Enter the dungeon"),
        ("Do You Want To Save?", "Do you want to save?"),
        ("Press E To Open", "Press E to open"),
        ("Obtain the Amulet of Yendor", "Obtain the amulet of Yendor"),
        ("Category/Block Select 2", "Category / block select 2"),
        ("Invalid Player ID!", "Invalid player ID!"),
    ],
)
def test_written_like_a_normal_sentence(text, plain):
    assert calm(text, pieces) == plain


@pytest.mark.parametrize(
    "text",
    [
        "Elena Frost",  # ô tên nhân vật: họ trùng từ thường
        "John Smith",
        "Geralt of Rivia",
        "Aerial Targeting I",
        "Open the red door.",
        "He lives in New York.",
        "HP",
        "NASA",
        "OK",
        "HP 120/300",
        "1,000",
        "Continue",
        "",
        "東京 Tower",
    ],
)
def test_other_lines_stay_as_they_are(text):
    assert calm(text, pieces) == text


def test_glossary_names_keep_their_spelling():
    assert calm("THE DRAGON TEMPLE FELL", pieces, ["Dragon Temple"]) == "The Dragon Temple fell"
    assert calm("Enter the Dragon Temple", pieces, ["Dragon Temple"]) == "Enter the Dragon Temple"


def test_shouted_and_title_lines_are_told_apart():
    assert is_shouted("GAME OVER") and not is_title("GAME OVER")
    assert is_title("New Game") and not is_shouted("New Game")
    assert not is_shouted("PRESS a KEY")


class _Model:
    def __init__(self):
        self.seen = []

    def pieces(self, word):
        return pieces(word)

    def translate(self, texts):
        self.seen += texts
        return [f"dịch {t}" for t in texts]


def test_draft_gets_calm_text_and_answers_in_capitals(tmp_path):
    draft = FirefoxDraftTranslator(root=tmp_path)
    draft._model = model = _Model()
    segments = [
        Segment(0, 1, "THE TOWER HAS FALLEN"),
        Segment(1, 1, "Upgrade the Tower"),
        Segment(2, 1, "The tower has fallen."),
    ]
    out = draft.translate(segments, TranslationContext(source_lang="en"))
    assert model.seen == ["The tower has fallen", "Upgrade the tower", "The tower has fallen."]
    assert out[0] == "DỊCH THE TOWER HAS FALLEN"
    assert out[1] == "dịch Upgrade the tower"
    assert out[2] == "dịch The tower has fallen."
