"""Phụ đề chạy chữ kiểu YouTube (core/rolling.py)."""

from __future__ import annotations

from dichtat.core.models import OcrLine, Rect, TextBlock, Translation
from dichtat.core.pipeline import ScreenPipeline
from dichtat.core.rolling import CaptionStream, RollingCaptions, Step, join_tokens, tokens
from dichtat.core.tracker import RegionTracker
from tests.conftest import FakeOcr, blank, paint

X, Y, H, STEP = 480, 780, 30, 44
SPEECH = (
    "Today I want to show you a small village in the mountains. Very few people live here now. "
    "Most of the young families moved to the city years ago, but the old houses are still standing."
)


def rows_at(speech: str, count: int, width: int = 34) -> list[str]:
    """Hai dòng cuối của phụ đề khi đã hiện `count` từ."""
    rows: list[str] = []
    for word in speech.split()[:count]:
        if rows and len(rows[-1]) + 1 + len(word) <= width:
            rows[-1] += " " + word
        else:
            rows.append(word)
    return rows[-2:]


def lines(rows: list[str], y: int = Y, x: int = X) -> list[OcrLine]:
    return [OcrLine(text, Rect(x, y + STEP * i, 16 * len(text), H)) for i, text in enumerate(rows)]


def play(caps: RollingCaptions, speech: str, start: float = 0.0, y: int = Y) -> list:
    """Cho phụ đề chạy hết lời, mỗi lần quét 0,5 s thêm một từ rưỡi. Trả về các kết quả quét."""
    out = []
    total = len(speech.split())
    for k in range(int(total / 1.5) + 6):
        shown = lines(rows_at(speech, min(total, 1 + int(k * 1.5))), y)
        out.append(caps.scan(shown, [Rect(0, 0, 1600, 900)], start + k * 0.5))
    return out


def test_tokens_split_chinese_by_character():
    assert tokens("我奶奶 cooked 饭。") == ["我", "奶", "奶", "cooked", "饭", "。"]
    assert join_tokens(["我", "奶", "奶", "cooked", "饭", "。"]) == "我奶奶cooked饭。"
    assert join_tokens(["so", "we", "go"]) == "so we go"


def test_whole_sentences_come_out_of_a_rolling_caption():
    caps = RollingCaptions()
    scans = play(caps, SPEECH)
    whole = [s.unit.text for s in scans if s.unit is not None and not s.unit.partial]
    assert whole == [
        "Today I want to show you a small village in the mountains.",
        "Very few people live here now.",
        "Most of the young families moved to the city years ago, but the old houses are still "
        "standing.",
    ]
    assert sum(s.started for s in scans) == 1
    started = next(i for i, s in enumerate(scans) if s.started)
    assert all(not s.rest for s in scans[started:])  # không dòng nào lọt sang cách theo dõi thường
    # Nói xong, đã đưa ra hết: không bắt đọc lại mãi khi ảnh đứng yên.
    assert caps.pending() is None


def test_unpunctuated_speech_is_cut_at_line_ends():
    speech = SPEECH.lower().replace(".", "").replace(",", "")
    whole = [s.unit.text for s in play(RollingCaptions(), speech) if s.unit and not s.unit.partial]
    assert len(whole) >= 2
    assert " ".join(whole) == speech  # không mất, không lặp từ nào
    assert all(len(w.split()) <= 16 for w in whole)


def test_misread_words_do_not_break_the_stream():
    stream = CaptionStream()
    stream.feed(["people live here now. Most of the", "young families moved"], 0.0)
    step = stream.feed(["people live hcre now. Mosr of the", "yonng families moved to the"], 0.5)
    assert step is Step.MORE
    assert stream.words[-5:] == ["young", "families", "moved", "to", "the"]
    # Từ cuối đọc dở thì được thay, không thành hai từ.
    stream.feed(["young families moved to the", "ci"], 1.0)
    stream.feed(["young families moved to the", "city years"], 1.5)
    assert stream.words[-3:] == ["the", "city", "years"]


def test_caption_box_that_jumps_up_is_still_followed():
    caps = RollingCaptions()
    words = SPEECH.split()
    for k in range(1, 20):
        caps.scan(lines(rows_at(SPEECH, k)), [Rect(0, 0, 1600, 900)], k * 0.4)
    assert caps.shown
    found = caps.scan(lines(rows_at(SPEECH, 21), Y - 60), [Rect(0, 0, 1600, 900)], 8.0)
    assert found.area is not None and found.area.y == Y - 60 and not found.rest
    assert len(words) > 21


def test_caption_gone_after_two_empty_reads():
    caps = RollingCaptions()
    play(caps, SPEECH)
    everywhere = [Rect(0, 0, 1600, 900)]
    first = caps.scan([], everywhere, 60.0)
    assert not first.gone and caps.pending() is not None  # đọc sót một lần: chờ đọc lại
    assert caps.scan([], everywhere, 60.5).gone
    assert caps.pending() is None
    # Cảnh khác có chữ khác nằm đúng chỗ đó: bỏ luôn.
    caps = RollingCaptions()
    play(caps, SPEECH)
    menu = [OcrLine("Settings", Rect(700, Y + 4, 400, 60))]
    found = caps.scan(menu, everywhere, 60.0)
    assert found.gone and found.rest == menu


def test_other_moving_text_is_not_a_rolling_caption():
    everywhere = [Rect(0, 0, 1600, 900)]
    # Danh sách nhặt đồ: dòng mới đẩy dòng cũ lên, không dòng nào dài dần.
    caps = RollingCaptions()
    items = ["Obtained Healing Herb", "Obtained Rusty Key", "Obtained Silver Coin", "Level Up Now"]
    for k in range(12):
        shown = items[max(0, k // 3 - 1) : k // 3 + 1]
        assert caps.scan(lines(shown), everywhere, k * 0.5).area is None
    # Khung thoại chạy từng chữ, đầy khung thì sang trang mới: không dòng nào nhảy lên.
    caps = RollingCaptions()
    pages = [SPEECH, "Let's go inside and look at the kitchen. You can still see the smoke."]
    t = 0.0
    for page in pages:
        for count in range(1, len(page.split()) + 1):
            rows, words = [], page.split()[:count]
            for word in words:
                if rows and len(rows[-1]) + len(word) < 60:
                    rows[-1] += " " + word
                else:
                    rows.append(word)
            t += 0.3
            assert caps.scan(lines(rows), everywhere, t).area is None


def test_ordinary_subtitles_after_rolling_ones_leave_the_mode():
    caps = RollingCaptions()
    play(caps, SPEECH)
    others = [
        "Do you hear that sound?",
        "There is a door behind it.",
        "Stay close to me, please.",
        "They are coming from above!",
    ]
    results = []
    for k, text in enumerate(others):
        for n in range(3):
            t = 100.0 + 3 * k + n
            results.append(caps.scan(lines([text]), [Rect(0, 0, 1600, 900)], t))
    assert results[0].rest or results[0].unit is not None or results[1].unit is not None
    assert caps.area is None  # vài câu thay hẳn nhau: trở lại cách theo dõi thường


def test_tracker_keeps_old_line_until_new_translation():
    tracker = RegionTracker()
    box = Rect(X, Y, 500, 74)
    region = tracker.roll(None, box, "Most of the young families", True)
    rid = region.region_id
    assert tracker.accept(Translation(rid, 1, "Phần lớn gia đình trẻ"))
    tracker.roll(rid, box, "Most of the young families moved to the city", True)
    tracker.roll(rid, box, "Most of the young families moved to the city years ago.", False)
    assert region.version == 3 and region.display_text == "Phần lớn gia đình trẻ"
    # Bản dịch của phần câu trước tới muộn vẫn mới hơn bản đang hiện.
    assert tracker.accept(Translation(rid, 2, "Phần lớn gia đình trẻ đã lên thành phố"))
    assert region.display_text == "Phần lớn gia đình trẻ đã lên thành phố"
    assert region.needs_translation
    assert not tracker.accept(Translation(rid, 1, "cũ"))
    assert tracker.accept(Translation(rid, 3, "Phần lớn gia đình trẻ đã lên thành phố từ lâu."))
    assert not tracker.accept(Translation(rid, 2, "cũ"))
    # Chữ khác trên màn hình không ghép vào vùng này, quét không thấy cũng không xoá nó.
    tracker.update([], scanned_areas=None)
    tracker.update([], scanned_areas=None)
    tracker.update([], scanned_areas=None)
    assert tracker.get(rid) is region


def test_pipeline_shows_one_region_for_the_caption_box():
    """Cả hộp phụ đề là một vùng; kiểm tra nhanh giữa hai lần quét không xoá nó vì chữ đổi."""
    w, h = 1200, 900
    origin = Rect(0, 0, w, h)
    ocr = FakeOcr([])
    pipe = ScreenPipeline(ocr, None)
    now = [0.0]
    pipe.clock = lambda: now[0]
    shown = set()
    for k in range(1, len(SPEECH.split()) + 1):
        now[0] = k * 0.4
        rows = lines(rows_at(SPEECH, k), x=100)
        ocr.lines = [(ln.text, ln.rect) for ln in rows]
        frame = blank(h, w)
        for ln in rows:
            paint(frame, ln.rect, 120 + 5 * (k % 9))
        ocr.frame = frame
        pipe.scan(frame, origin)
        assert pipe.rolling.area is None or not pipe.quick_check(frame, origin)
        if pipe.rolling.area is not None:
            regions = pipe.tracker.regions()
            assert all(r.rolling for r in regions) and len(regions) <= 1
            shown |= {r.source_text for r in regions}
    assert "Very few people live here now." in shown
    # Phụ đề tắt: bản dịch biến mất sau hai lần đọc, kể cả khi màn hình đứng yên.
    ocr.lines = []
    ocr.frame = blank(h, w)
    for _ in range(2):
        now[0] += 0.5
        pipe.scan(ocr.frame, origin)
    assert pipe.tracker.regions() == []


def test_half_sentences_wait_when_model_calls_are_rare():
    from dichtat.app.window_mode import WindowScanner

    scanner = WindowScanner(lambda _: None, lambda _: None, lambda: None, min_call_s=4.0)
    region = scanner._tracker.roll(None, Rect(X, Y, 500, 74), "Most of the young families", True)
    assert scanner._ready_segments(10.0)[1] == set()  # Gemini 4 s một lượt: đợi hết câu
    scanner.gate.min_interval_s = 0.5
    assert scanner._ready_segments(10.0)[1] == {(region.region_id, 1)}
    scanner._drafting = True  # nửa câu đã có bản nháp
    assert scanner._ready_segments(10.0)[1] == set()
    scanner._tracker.roll(region.region_id, region.rect, "Most of the young families left.", False)
    assert scanner._ready_segments(10.0)[1] == {(region.region_id, 2)}


class _Counting:
    model_id = "đếm"

    def __init__(self) -> None:
        self.sent: list[list[str]] = []

    def translate(self, segments, ctx) -> dict[int, str]:  # noqa: ANN001, ARG002
        self.sent.append([s.text for s in segments])
        return {s.region_id: "bản dịch " + s.text for s in segments}


def _page_with_caption(gate: float):  # noqa: ANN202
    from dichtat.app.window_mode import WindowScanner
    from dichtat.core.service import TranslationService
    from dichtat.storage.db import Database

    scanner = WindowScanner(
        lambda _: None, lambda _: None, lambda: None, min_call_s=gate, clock=lambda: 100.0
    )
    side = [
        TextBlock((), Rect(1100, 60 + 60 * i, 400, 24), f"Recommended video number {word}")
        for i, word in enumerate(("one", "two", "three", "four", "five", "six"))
    ]
    scanner._tracker.update(side)
    scanner._tracker.roll(None, Rect(X, Y, 500, 74), "They left years ago.", False)
    model = _Counting()
    return scanner, TranslationService(model, Database(":memory:"), batch_size=40), model


def test_caption_goes_alone_and_side_text_follows():
    import threading

    from dichtat.context.profiles import default_profile

    scanner, service, model = _page_with_caption(0.0)
    ctx, stop = default_profile().context("en"), threading.Event()
    scanner._translate_step(service, ctx, stop)
    assert model.sent == [["They left years ago."]]
    scanner._translate_step(service, ctx, stop)
    assert len(model.sent[1]) == 6


def test_rare_model_calls_still_carry_side_text_with_the_caption():
    import threading

    from dichtat.context.profiles import default_profile

    scanner, service, model = _page_with_caption(4.0)
    scanner._translate_step(service, default_profile().context("en"), threading.Event())
    assert len(model.sent[0]) == 7 and model.sent[0][0] == "They left years ago."


def test_answer_written_out_on_a_page_is_not_a_caption():
    """Trang web viết dần câu trả lời rồi tự cuộn: dòng cuối cũng dài từng từ và nhảy lên, nhưng
    nằm dưới cả đoạn dài."""
    caps = RollingCaptions()
    everywhere = [Rect(0, 0, 1600, 900)]
    words = (SPEECH + " " + SPEECH).split()
    for k in range(30, len(words) + 1):
        rows: list[str] = []
        for word in words[:k]:
            if rows and len(rows[-1]) + 1 + len(word) <= 34:
                rows[-1] += " " + word
            else:
                rows.append(word)
        shown = lines(rows[-6:], Y - 5 * STEP)
        assert caps.scan(shown[-2:], everywhere, k * 0.4, [shown[0].rect.union(shown[3].rect)])
        assert caps.area is None


def test_caption_in_a_browser_page_is_translated_while_the_page_moves():
    """Đọc trang: model chính đợi trang đứng yên, phụ đề của video trong trang thì không."""
    from dichtat.app.window_mode import WindowScanner

    scanner = WindowScanner(lambda _: None, lambda _: None, lambda: None, min_call_s=0.0)
    scanner.follow_scroll = True
    other = scanner._tracker.update(
        [TextBlock((), Rect(100, 100, 600, 30), "A comment under the video")]
    ).changed[0]
    region = scanner._tracker.roll(None, Rect(X, Y, 500, 74), "They left years ago.", False)
    segments, _, _ = scanner._ready_segments(10.0)
    assert [s.region_id for s in segments] == [region.region_id, other.region_id]
    assert scanner._is_caption(segments[0]) and not scanner._is_caption(segments[1])
    assert [s.region_id for s in scanner._draft_candidates()][0] == region.region_id


def test_paused_caption_left_on_screen_for_long_still_goes_when_it_changes():
    w, h = 1200, 900
    origin = Rect(0, 0, w, h)
    ocr = FakeOcr([])
    pipe = ScreenPipeline(ocr, None)
    now = [0.0]
    pipe.clock = lambda: now[0]
    for k in range(1, len(SPEECH.split()) + 1):
        now[0] = k * 0.4
        rows = lines(rows_at(SPEECH, k), x=100)
        ocr.lines = [(ln.text, ln.rect) for ln in rows]
        frame = blank(h, w)
        for ln in rows:
            paint(frame, ln.rect, 120 + 5 * (k % 9))
        ocr.frame = frame
        pipe.scan(frame, origin)
    assert any(r.rolling for r in pipe.tracker.regions())
    caption_frame = frame
    # Video dừng 2 phút: khung hình đứng yên. Rồi chỉ góc trên đổi (thông báo hiện ra).
    now[0] += 120
    note = caption_frame.copy()
    paint(note, Rect(50, 50, 300, 30), 200)
    ocr.lines = ocr.lines + [("New message", Rect(50, 50, 300, 30))]
    ocr.frame = note
    pipe.scan(note, origin)
    # Người dùng đóng video: chỗ phụ đề trống hẳn.
    empty = blank(h, w)
    paint(empty, Rect(50, 50, 300, 30), 200)
    ocr.lines = [("New message", Rect(50, 50, 300, 30))]
    ocr.frame = empty
    for _ in range(3):
        now[0] += 0.5
        pipe.scan(empty, origin)
    assert not any(r.rolling for r in pipe.tracker.regions())


CLIPPED_SPEECH = (
    "American history should be taught as a story of many people. Black Americans and immigrant "
    "groups from every region helped shape it. Young people deserve a very strong grasp of that "
    "history, not just a page in a gray textbook."
)


def _clip(text: str) -> str:
    """Dòng dưới bị trình phát che chân chữ: OCR mất g, p, q, y, j."""
    return " ".join(
        w for w in ("".join(c for c in word if c not in "gpqyj") for word in text.split()) if w
    )


def test_caption_row_with_cut_off_letters_waits_and_is_reread_when_it_rises():
    """Laptop 25/12, YouTube: dòng dưới cùng bị che chân chữ (khung cao 25 so với 32), Windows OCR
    đọc 'immi rant rou s', 'histo'. Lên dòng trên thì đọc đúng. Chữ dòng dưới là chữ tạm; lời đã
    đưa đi dịch không được có từ cụt."""
    caps = RollingCaptions()
    units = []
    total = len(CLIPPED_SPEECH.split())
    for k in range(int(total / 1.5) + 8):
        rows = rows_at(CLIPPED_SPEECH, min(total, 1 + int(k * 1.5)))
        shown = [
            OcrLine(
                text if i < len(rows) - 1 else _clip(text),
                Rect(X, Y + STEP * i, 16 * len(text), 32 if i < len(rows) - 1 else 25),
            )
            for i, text in enumerate(rows)
        ]
        found = caps.scan(shown, [Rect(0, 0, 1600, 900)], k * 0.5)
        if found.unit is not None:
            units.append(found.unit)
    assert caps.area is not None
    finished = [u.text for u in units if not u.partial]
    assert "Black Americans and immigrant groups from every region helped shape it." in finished
    clipped_words = {"immirant", "rous", "histor", "stor", "eole", "oun", "ver"}
    for unit in units[:-1]:  # câu cuối hết lời thì dòng dưới không còn nhảy lên được nữa
        assert not clipped_words & set(unit.text.lower().replace(".", " ").split()), unit.text


def test_reread_line_replaces_cut_words_in_the_sentence_being_shown():
    stream = CaptionStream()
    stream.feed(["Black Americans and immi rant rou s from"], 0.0)
    first = stream.unit(1.0)  # người nói ngừng: đưa ra cả phần cụt
    assert first is not None and "rou s" in first.text
    stream.feed(["Black Americans and immigrant groups from", "every"], 1.2)
    again = stream.unit(1.3)
    assert again is not None and again.text == "Black Americans and immigrant groups from"
    assert stream.unit(1.4) is None
    # Lần đọc lại tệ hơn lần đầu thì giữ lần đầu.
    stream.feed(["Black Americans and immi rant rou s from", "every"], 1.5)
    assert "immigrant groups" in join_tokens(stream.words)


def test_pause_while_bottom_row_is_cut_keeps_the_sentence_open():
    """Vết YouTube 25/12: người nói ngừng lúc dòng dưới còn bị che ('groups from non-eurooean'),
    câu bị chốt với từ cụt rồi câu sau mới có 'non-european'. Giờ câu để ngỏ tới khi dòng đó
    nhảy lên được đọc lại, và câu đã sửa được gửi dịch lại."""
    stream = CaptionStream()
    stream._clip_votes = 2  # đã thấy trình phát che chân chữ
    top = "awareness of the role of Native Americans"
    stream.feed([top, "and immirant rous from non-eurooean"], 0.0, clipped=True)
    paused = stream.unit(1.0)  # ngừng nói: chữ tạm vẫn được hiện, nhưng câu còn ngỏ
    assert paused is not None and paused.partial and "non-eurooean" in paused.text
    stream.feed(["and immigrant groups from non-european", "backgrounds"], 3.0, clipped=True)
    fixed = stream.unit(3.1)
    assert fixed is not None and fixed.text.endswith("and immigrant groups from non-european")
    assert fixed.text.startswith("awareness of the role")


def test_one_word_line_that_grows_counts_toward_finding_the_caption():
    """Vết YouTube 25/12: 'transfo' rồi 'transformin Civil' là lần dài thêm thứ nhất. Trước chỉ
    tính từ dòng có hai từ, phụ đề được nhận ra muộn hơn 3,6 s."""
    top = OcrLine("know that we had uh a profoundly", Rect(X, Y, 16 * 32, H))

    def bottom(text: str) -> OcrLine:
        return OcrLine(text, Rect(X, Y + STEP, 16 * len(text), H))

    caps = RollingCaptions()
    everywhere = [Rect(0, 0, 1600, 900)]
    for k, text in enumerate(("transfo", "transformin Civil", "transformin Civil Ri hts")):
        assert not caps.scan([top, bottom(text)], everywhere, k * 0.5).started
    rose = [OcrLine("transforming Civil Rights", Rect(X, Y, 16 * 25, H)), bottom("Movement")]
    assert caps.scan(rose, everywhere, 1.5).started


def test_one_word_replaced_by_other_text_is_not_a_growth():
    top = OcrLine("Press any button to continue", Rect(X, Y, 16 * 28, H))

    def bottom(text: str) -> OcrLine:
        return OcrLine(text, Rect(X, Y + STEP, 16 * len(text), H))

    caps = RollingCaptions()
    everywhere = [Rect(0, 0, 1600, 900)]
    for k, text in enumerate(("Loading", "Settings saved to disk")):
        caps.scan([top, bottom(text)], everywhere, k * 0.5)
    rose = [OcrLine("Settings saved to disk", Rect(X, Y, 16 * 22, H)), bottom("Done")]
    assert not caps.scan(rose, everywhere, 1.5).started


def test_caption_is_found_when_the_screen_is_read_rarely():
    """Laptop 31/12, YouTube: máy đang bận, 1,5-2 giây mới đọc một lần. Dòng vừa dài thêm vừa nhảy
    lên giữa hai lần đọc; trước đó phụ đề chỉ được nhận ra sau 17 giây."""
    caps = RollingCaptions()
    everywhere = [Rect(0, 0, 1600, 900)]
    speech = SPEECH + " " + SPEECH
    started = [
        caps.scan(lines(rows_at(speech, 1 + int(2.5 * t))), everywhere, t).started
        for t in (k * 1.8 for k in range(11))
    ]
    assert any(started[:7])


def test_caption_box_keeps_the_translation_shown_just_before_it_was_recognised():
    """game_sim cảnh phụ đề có bản nháp: dòng đang có bản dịch nhảy lên, kiểm tra nhanh xoá vùng
    của nó, rồi hộp phụ đề mới trống tới khi có bản dịch: chớp 0,5 s. Giờ hộp giữ bản dịch đó."""
    h, w = 900, 1600
    origin = Rect(0, 0, w, h)
    ocr = FakeOcr()
    pipe = ScreenPipeline(ocr, None)
    now = [0.0]
    pipe.clock = lambda: now[0]
    first = "Today I want to show you a small"

    def show(rows: list[str], t: float) -> None:
        now[0] = t
        found = lines(rows, x=100)
        ocr.lines = [(ln.text, ln.rect) for ln in found]
        frame = blank(h, w)
        for i, ln in enumerate(found):
            paint(frame, ln.rect, 90 + 40 * i + 7 * len(ln.text) % 50)
        ocr.frame = frame
        pipe.quick_check(frame, origin)
        pipe.scan(frame, origin)

    show(["Today I want to show you a"], 0.0)
    show([first], 0.5)
    region = pipe.tracker.regions()[0]
    assert not region.rolling
    pipe.tracker.accept(Translation(region.region_id, region.version, "Hôm nay tôi muốn"))
    for t, tail in ((1.0, "village"), (1.5, "village in the"), (2.0, "village in the mountains.")):
        show([first, tail], t)
    show(["village in the mountains.", "Very"], 2.5)  # dòng dưới nhảy lên
    assert pipe.rolling.area is not None
    boxes = [r for r in pipe.tracker.regions() if r.rolling]
    assert len(boxes) == 1 and boxes[0].display_text == "Hôm nay tôi muốn"


def test_fast_translator_is_warmed_up_before_the_first_line():
    from dichtat.app.window_mode import warm_up
    from dichtat.context.profiles import default_profile

    class Drafter(_Counting):
        have = True

        def is_downloaded(self) -> bool:
            return self.have

    ctx = default_profile().context("ja")
    ready, missing = Drafter(), Drafter()
    missing.have = False
    warm_up(ready, ctx, "ja")
    warm_up(missing, ctx, "ja")
    warm_up(_Counting(), ctx, "ja")  # bộ dịch không có model tải về
    assert len(ready.sent) == 1 and missing.sent == []

    class Broken(Drafter):
        def translate(self, segments, ctx):  # noqa: ANN001, ANN201, ARG002
            raise RuntimeError("hỏng")

    warm_up(Broken(), ctx, "en")  # không làm hỏng luồng nháp


def test_caption_read_with_lost_first_letters_is_found_after_one_growth():
    """Dòng OCR thật của laptop 31/12 (YouTube, quét 1,2 s một lần). Trước nhận ra ở giây 14,6."""
    top = "constellation of things that makes up"
    reads = [
        (7.7, ("why did we end up with this particular -", 359, 506), ("rather unusual", 360, 180)),
        (9.2, (top, 359, 471), ("mputer science as", 391, 232)),
        (10.4, (top, 359, 471), ("mputer science as it now is and pa", 391, 442)),
        (
            11.5,
            ("computer science as it now is and par", 359, 479),
            ("of the answer will come to", 359, 333),
        ),
    ]
    caps = RollingCaptions()
    found = [
        caps.scan(
            [
                OcrLine(text, Rect(x, y, w, 28))
                for (text, x, w), y in zip(rows, (791, 825), strict=True)
            ],
            [Rect(0, 0, 1600, 900)],
            at,
        )
        for at, *rows in reads
    ]
    assert [f.started for f in found] == [False, False, False, True]
    assert found[-1].unit is not None
    assert "makes up computer science as it now is" in found[-1].unit.text


def test_list_pushed_up_whole_is_not_a_caption():
    """Dòng mới đẩy dòng cũ lên một nấc, không dòng nào dài thêm: danh sách nhặt đồ, chat."""
    caps = RollingCaptions()
    items = [f"You picked up the {name} from the chest" for name in ("sword", "map", "coin", "key")]
    for k in range(3):
        assert not caps.scan(lines(items[k : k + 2]), [Rect(0, 0, 1600, 900)], k * 1.0).started


NO_MARKS = (
    "very few people live now most of the young families moved to the city years ago but the old "
    "houses are still standing and every spring the people who stayed clean the roofs and plant "
    "new trees along the river because they hope that one day the children will come back and see "
    "what their grandparents built with nothing but stone and wood"
)


def _watch(speech: str, every: float, rate: float = 2.5, clip=None) -> list[tuple[float, str]]:  # noqa: ANN001
    """Đọc phụ đề đều đặn mỗi `every` giây, lời nói `rate` từ mỗi giây: (lúc, chữ đang hiện)."""
    stream = CaptionStream()
    seen: list[tuple[float, str]] = []
    total = len(speech.split())
    t = 0.0
    while t < total / rate + 6:
        rows = rows_at(speech, max(1, min(total, int(t * rate))), 40)
        if clip is not None and len(rows) > 1:
            rows[-1] = clip(rows[-1])
        stream.feed(rows, t, clip is not None and len(rows) > 1)
        unit = stream.unit(t)
        if unit is not None:
            seen.append((t, unit.text))
        t += every
    return seen


def test_new_words_of_the_bottom_row_show_before_the_row_is_full():
    seen = _watch(NO_MARKS, 0.4)
    at = next(t for t, text in seen if "moved" in text)
    # "moved" là từ thứ 12, nói lúc 4,8 s; dòng dưới của nó đầy lúc 6 s.
    assert at <= 6.0
    first = next(text for _, text in seen)
    assert len(first.split()) >= 5


def test_caption_read_rarely_keeps_going_to_the_end():
    for every in (0.6, 1.0, 1.5):
        seen = _watch(NO_MARKS, every)
        assert seen[-1][1].endswith("and wood"), every
        gaps = [b - a for (a, x), (b, y) in zip(seen, seen[1:], strict=False) if x != y]
        assert max(gaps) <= 6.0, every


def test_words_that_look_cut_off_in_the_clipped_row_are_not_shown():
    shown = [text for _, text in _watch(NO_MARKS, 0.6, clip=_clip)]
    # Hết lời thì đưa ra cả phần cụt: dòng dưới không còn nhảy lên để đọc lại.
    bad = {w for w in _clip(NO_MARKS).split() if w not in NO_MARKS.split()}
    assert not any(w in bad for text in shown[:-1] for w in text.split())


def test_misread_word_in_the_bottom_row_waits_even_when_the_row_looks_whole():
    """Laptop 31/12: dòng bị che chân nhưng khung chữ vẫn cao đủ, "ry uh sparse" bị đem dịch."""
    stream = CaptionStream()
    stream.feed(
        ["so in the desert we have a lot of land and", "they have only ry uh sparse tr"], 0.0
    )
    unit = stream.unit(0.1)
    assert unit is not None and not {"ry", "sparse", "tr"} & set(unit.text.split())
    stream.feed(["they have only very uh sparse trees and", "some"], 0.6)
    later = [u.text for t in (0.7, 1.2, 1.8, 2.5) if (u := stream.unit(t)) is not None]
    assert later and not any(" ry " in t for t in later)


def test_a_one_word_row_that_moves_up_keeps_the_waiting_words():
    """Laptop 31/12: hàng dưới mới có "Simon" thì nhảy lên, "thank you Thank You" bị bỏ mất."""
    stream = CaptionStream()
    seen = []
    for t, rows in enumerate(
        [
            ["rest of the rest of the day from", "Professor Martin thank"],
            ["rest of the rest of the day from", "Professor Martin thank you Thank"],
            ["Professor Martin thank you Thank You", "Simon"],
            ["Simon", "right"],
            ["Simon", "right so I am going to"],
            ["right so I am going to talk about", "the early history of Islam"],
        ]
    ):
        assert stream.feed(rows, float(t)) is not Step.OTHER
        # Lần thứ ba máy đọc xong mà chưa kịp lấy câu ra.
        unit = None if t == 2 else stream.unit(float(t))
        seen += [unit.text] if unit else []
    assert any("thank you Thank You Simon" in text for text in seen)


def test_an_unrelated_caption_still_starts_a_new_one():
    stream = CaptionStream()
    stream.feed(["we walked along the river", "until night"], 0.0)
    assert stream.feed(["the price of gold", "rose again today"], 1.0) is Step.OTHER
