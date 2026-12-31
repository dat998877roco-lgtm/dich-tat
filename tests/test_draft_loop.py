"""Bản nháp mắc vòng lặp ("No, no, no, no..." tới hết trần)."""

from dichtat.engines.translate.firefox_mt import LOOP_KEEP, MarianModel, find_loop

NO, COMMA, STOP, CAT, YES = 10, 11, 12, 13, 14


def test_find_loop():
    assert find_loop([1, 2, 3, 4]) is None
    assert find_loop([7, 7, 7, 7]) is None  # bốn lần: người ta vẫn nói thế
    assert find_loop([1, 7, 7, 7, 7, 7]) == (1, 1)
    assert find_loop([1] + [5, 6] * 6) == (1, 2)
    assert find_loop([]) is None


class _Pieces:
    names = {NO: "▁no", COMMA: ",", STOP: ".", CAT: "▁cat", YES: "▁yes"}

    def id_to_piece(self, i):
        return self.names[i]


def _model(answers):
    m = MarianModel.__new__(MarianModel)
    m._sp, m._full_stop, m.asked = _Pieces(), STOP, []

    def decode(batch, words, prefixes):
        m.asked.append(prefixes[0])
        return [prefixes[0] + answers.pop(0)], [], [True]

    m._decode = decode
    return m


def test_loop_is_cut_and_the_rest_of_the_sentence_comes_back():
    m = _model([[NO, CAT]])
    out = m._leave_loop([1, 2], [YES] + [NO, COMMA] * 9)
    assert m.asked == [[YES] + [NO, COMMA] * (LOOP_KEEP - 1) + [NO, STOP]]
    assert out[-2:] == [NO, CAT]


def test_ordinary_output_is_not_decoded_again():
    m = _model([])
    assert m._leave_loop([1], [YES, COMMA, NO, CAT]) == [YES, COMMA, NO, CAT]


def test_model_that_keeps_looping_is_cut_in_the_end():
    m = _model([[CAT] * 9 for _ in range(9)])
    out = m._leave_loop([1], [NO] * 9)
    assert find_loop(out) is None
    assert len(out) < 12


def test_notes_added_by_the_model_are_dropped():
    from dichtat.engines.translate.firefox_mt import drop_notes

    assert drop_notes("昭和生まれ", "Category: Born in Showa") == "Born in Showa"
    assert drop_notes("Videodrome", "Videodrome (bằng tiếng Anh)") == "Videodrome"
    assert drop_notes("Category: Food", "Thể loại: Đồ ăn") == "Thể loại: Đồ ăn"
    assert drop_notes("Hi (in English)", "Chào (bằng tiếng Anh)") == "Chào (bằng tiếng Anh)"
