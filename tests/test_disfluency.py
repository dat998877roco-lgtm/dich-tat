"""Bỏ chỗ ngập ngừng, nói lắp trong lời nói; giữ lặp để nhấn mạnh (vòng 52)."""

from __future__ import annotations

import pytest

from dichtat.context.disfluency import clean_speech


@pytest.mark.parametrize(
    ("lang", "said", "meant"),
    [
        ("en", "Um, I I think we should, uh, we should leave now.", "I think we should leave now."),
        ("en", "And, and someone's got to do it.", "And someone's got to do it."),
        ("en", "bamboo stuff from the, from the banks", "bamboo stuff from the banks"),
        ("en", "We need to, um, find the, the key.", "We need to find the key."),
        ("en", "I don't, I mean, I don't know.", "I don't know."),
        ("en", "The server is, is down again.", "The server is down again."),
        ("en", "W-what are you doing? Th-that's bad.", "What are you doing? That's bad."),
        ("en", "Look, uh...", "Look..."),
        ("en-US", "Wait. Uh, you know what?", "Wait. You know what?"),
        ("ja", "えっと、敵が、敵が後ろから来た。", "敵が後ろから来た。"),
        ("ja", "それは、えー、その、難しいです。", "それは難しいです。"),
        ("ja", "う、嘘でしょ？", "嘘でしょ？"),
        ("ja", "ま、待って！", "待って！"),
        ("ko", "어, 역이, 그, 어디예요?", "역이 어디예요?"),
        ("ko", "저, 저는 가기 싫어요.", "저는 가기 싫어요."),
        ("ko", "사, 살려 주세요!", "살려 주세요!"),
        ("zh", "嗯，那个，明天的会议，呃，取消了。", "明天的会议取消了。"),
        ("zh", "我我觉得，这个，这个问题难。", "我觉得，这个问题难。"),
    ],
)
def test_drops_hesitation(lang, said, meant):
    assert clean_speech(said, lang) == meant


@pytest.mark.parametrize(
    ("lang", "text"),
    [
        ("en", "No, no, don't do that!"),
        ("en", "It's very, very good."),
        ("en", "Let me go, let me go!"),
        ("en", "I know, I know."),
        ("en", "The address is, is there anything you can do?"),
        ("en", "I know that that is wrong."),
        ("en", "Uh-huh."),
        ("en", "Um..."),
        ("en", "Go to the ER now."),
        ("en", "Please re-read the co-op rules."),
        ("en", "What do you mean ?"),  # không có gì để bỏ: giữ nguyên từng ký tự
        ("ja", "彼は毎日、日記をつける。"),
        ("ja", "恋愛は、はしかのようなものだ。"),
        ("ja", "で、結局何が言いたいの？"),
        ("ja", "十、十一、十二。"),
        ("ja", "チン、チン、チンという音だ。"),
        ("ja", "その、赤い箱を取って。"),
        ("ja", "な、君も来いよ。"),
        ("ko", "아니, 아니 가지 마."),
        ("ko", "긴장하지 마, 마이크"),
        ("ko", "아, 안 돼!"),
        ("ko", "네, 네."),
        ("zh", "总金额，三百块。"),
        ("zh", "那个，多少钱？"),
        ("zh", "快走，快走！"),
        ("fr", "Euh, euh, je ne sais pas."),
        (None, "I, I think so."),
        ("en", ""),
    ],
)
def test_keeps_meaning_and_emphasis(lang, text):
    assert clean_speech(text, lang) == text
