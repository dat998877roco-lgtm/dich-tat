"""Kiểm tra key Gemini: liệt kê model dùng được, dịch thử 3 câu, đo độ trễ.

    python tools/check_gemini.py                         # thử model trong cài đặt
    python tools/check_gemini.py --model gemini-helium --model gemini-3.5-flash-lite
    python tools/check_gemini.py --set-default gemini-3.5-flash-lite

Không in key. Mỗi lần thử tốn 1 lượt gọi trong hạn mức miễn phí.
"""

from __future__ import annotations

import argparse
import sys
import time

from dichtat.app.settings import load_settings, save_settings
from dichtat.config import masked, resolve_api_key
from dichtat.core.models import Segment, TranslationContext
from dichtat.engines.translate.base import TranslationError
from dichtat.engines.translate.gemini import GeminiTranslator

SAMPLES = [
    "Your party has gained 120 experience points.",
    "Quest accepted: find the old guild master.",
    "The merchant will return at sunrise.",
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", help="model cần thử, lặp lại được")
    ap.add_argument("--set-default", metavar="MODEL", help="lưu model mặc định vào cài đặt")
    ap.add_argument("--no-list", action="store_true", help="bỏ qua bước liệt kê model")
    args = ap.parse_args()

    settings = load_settings()
    if args.set_default:
        settings.gemini_model = args.set_default
        save_settings(settings)
        print(f"Đã đặt model mặc định: {args.set_default}")
        return 0

    try:
        key = resolve_api_key("gemini")
    except RuntimeError as e:
        print(e)
        return 1
    if not key:
        print("Chưa có key Gemini. Mở app, bấm 'Nhập key Gemini...'.")
        return 1
    print(f"Key Gemini: {masked(key)}")

    from google import genai
    from google.genai import errors, types

    client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30000))
    if not args.no_list:
        try:
            names = [
                m.name.removeprefix("models/")
                for m in client.models.list()
                if "generateContent" in (m.supported_actions or [])
            ]
        except errors.APIError as e:
            print(f"Không liệt kê được model: {e.code} {e.status} {e.message}")
            return 1
        print(f"Model hỗ trợ generateContent ({len(names)}):")
        for n in sorted(names):
            print(f"  {n}")

    ctx = TranslationContext(source_lang="en", glossary={"Quest": "Nhiệm vụ"})
    segs = [Segment(i, 1, t) for i, t in enumerate(SAMPLES)]
    ok = False
    for model in args.model or [settings.gemini_model]:
        tr = GeminiTranslator(model=model, client=client)
        t0 = time.perf_counter()
        try:
            out = tr.translate(segs, ctx)
        except TranslationError as e:
            print(f"[LỖI] {model}: {e}")
            continue
        ms = (time.perf_counter() - t0) * 1000
        ok = ok or len(out) == len(segs)
        print(
            f"[{'ĐẠT' if len(out) == len(segs) else 'THIẾU'}] {model}: {ms:.0f} ms, "
            f"{len(out)}/{len(segs)} câu, token {tr.last_usage}"
        )
        for i, src in enumerate(SAMPLES):
            print(f"    {src}\n    -> {out.get(i, '(thiếu)')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
