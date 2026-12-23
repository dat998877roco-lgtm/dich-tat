"""So sánh model dịch trên máy (Ollama): tốc độ và bản dịch cho câu game Anh/Nhật/Trung/Hàn.

    python tools/check_ollama.py                              # model trong cài đặt
    python tools/check_ollama.py --model qwen3.5:4b --model gemma4:e2b
    python tools/check_ollama.py --set-default qwen3.5:4b

Cần Ollama đang chạy và model đã tải (ollama pull <model>). Không cần mạng, không tốn lượt.
Lần gọi đầu mỗi model gồm cả thời gian nạp model vào card đồ hoạ.
"""

from __future__ import annotations

import argparse
import sys
import time

from dichtat.app.ocr_worker import DEFAULT_GLOSSARY, DEFAULT_GLOSSARY_VERSION
from dichtat.app.settings import load_settings, save_settings
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.ollama import OllamaTranslator

SAMPLES = {
    "en": [
        "Your party has gained 120 experience points.",
        "Come back tomorrow, the forge is still cold.",
        "The guards are still asleep.",
    ],
    "ja": ["鍛冶屋は剣の修理が必要だと言った。", "明日また来てください。"],
    "zh": ["铁匠说你的剑需要修理。", "收集装备并完成任务。"],
    "ko": ["대장장이가 검을 고쳐야 한다고 말했다."],
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="model cần thử, lặp lại được")
    ap.add_argument("--set-default", metavar="MODEL", help="lưu model mặc định vào cài đặt")
    args = ap.parse_args()

    settings = load_settings()
    if args.set_default:
        settings.ollama_model = args.set_default
        save_settings(settings)
        print(f"Đã đặt model trên máy mặc định: {args.set_default}")
        return 0

    probe = OllamaTranslator(base_url=settings.ollama_url)
    try:
        installed = probe.available_models()
    except TranslationError as e:
        print(f"LỖI: {e}")
        return 1
    print("Model đã tải:", ", ".join(installed) or "(chưa có)")

    failed = False
    for model in args.model or [settings.ollama_model]:
        print(f"\n== {model} ==")
        tr = OllamaTranslator(model=model, base_url=settings.ollama_url, timeout_s=180)
        for lang, lines in SAMPLES.items():
            segs = [Segment(i, 1, t) for i, t in enumerate(lines)]
            ctx = TranslationContext(
                source_lang=lang,
                glossary=DEFAULT_GLOSSARY,
                glossary_version=DEFAULT_GLOSSARY_VERSION,
            )
            t0 = time.perf_counter()
            try:
                out = tr.translate(segs, ctx)
            except TranslationError as e:
                print(f"  [{lang}] LỖI: {e}")
                failed = True
                continue
            ms = (time.perf_counter() - t0) * 1000
            print(f"  [{lang}] {ms:.0f} ms")
            for s in segs:
                print(f"    {s.text}\n      -> {out.get(s.region_id, '(thiếu)')}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
