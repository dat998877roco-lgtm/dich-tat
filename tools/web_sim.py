"""Mô phỏng đọc truyện chữ trên web: trang cuộn thật (Chromium), OCR thật, bộ quét thật của app,
bộ dịch giả có độ trễ như trên laptop. Đo bản dịch hiện chậm bao lâu, có kẹt sai chỗ, có chồng.

Không cần laptop: dùng để thử thay đổi về đọc web trước khi nhờ laptop đo lại. Đồng hồ là đồng hồ
giả theo khung hình nên kết quả lặp lại được; thời gian OCR, model chính, bản nháp lấy theo tham
số (mặc định theo số đo laptop 24/12: Ollama ~120 ký tự/s, bản nháp ~390 ms một đoạn).

Dùng:
    python tools/web_sim.py capture --out <thư mục>  [--paras 80] [--width 1280] [--height 800]
    python tools/web_sim.py run <thư mục> [--ocr rapid] [--ocr-s 0.2] [--json kết_quả.json]

capture: dựng trang (đoạn văn tiếng Anh sinh từ bộ từ cố định, có tiêu đề chương và lời thoại
ngắn), cuộn theo kịch bản (nhịp đọc 300 px mỗi 3 s, cuộn liên tục, dừng, nhảy chương), chụp 4
khung/giây vào <thư mục> (trace.jsonl đúng dạng vết của app, truth.json vị trí từng đoạn).
run: chạy lại qua WindowScanner/ScreenPipeline của app và in số đo theo từng pha.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

FPS = 4
# Kịch bản cuộn: (giây bắt đầu, số điểm ảnh, thời gian cuộn). dy None = nhảy tới đầu chương sau.
PHASES = [
    ("nhịp đọc", 0.0, 30.0),
    ("cuộn liên tục", 30.0, 45.0),
    ("dừng", 45.0, 57.0),
    ("nhảy chương", 57.0, 70.0),
]

_WORDS = (
    "the of and to a in that it was he for on are as with his they at be this from have or "
    "by one had not but what all were when we there can an your which their said if do will "
    "each about how up out them then she many some so these would other into has more her two "
    "like him see time could no make than first been its who now people my made over did down "
    "only way find use may water long little very after words called just where most know get "
    "through back much before go good new write our used me man too any day same right look "
    "think also around another came come work three word must because does part even place well "
    "such here take why things help put years different away again off went old number great "
    "tell men say small every found still between name should home big give air line set own "
    "under read last never us left end along while might next sound below saw something thought "
    "both few those always looked show large often together asked house world going want school "
    "important until form food keep children feet land side without boy once animals life enough "
    "took sometimes four head above kind began almost live page got earth need far hand high year "
    "mother light parts country father let night following picture being study second eyes soon "
    "times story boys since white days ever paper hard near sentence better best across during "
    "today others however sure means knew try told young miles sun ways thing whole hear example "
    "heard several change answer room sea against top turned learn point city play toward five "
    "using himself usually money seen car morning letter carriage fortune daughter"
).split()
_NAMES = ("Elizabeth", "Darcy", "Jane", "Bingley", "Lydia", "Collins", "Charlotte", "Wickham")


def make_text(seed: int, paras: int) -> list[tuple[str, str]]:
    """Các đoạn (thẻ, chữ): tiêu đề chương, đoạn văn dài ngắn, lời thoại ngắn."""
    rng = random.Random(seed)
    out: list[tuple[str, str]] = []
    chapter = 1
    roman = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]

    def sentence() -> str:
        words = [rng.choice(_WORDS) for _ in range(rng.randint(7, 22))]
        if rng.random() < 0.4:
            words[rng.randrange(len(words))] = rng.choice(_NAMES)
        s = " ".join(words)
        return s[0].upper() + s[1:] + rng.choice([".", ".", ".", "?", "!"])

    for i in range(paras):
        if i % 25 == 0:
            out.append(("h2", f"CHAPTER {roman[(chapter - 1) % len(roman)]}."))
            chapter += 1
        if rng.random() < 0.25:
            out.append(("p", f'"{sentence()}" said {rng.choice(_NAMES)}.'))
        else:
            out.append(("p", " ".join(sentence() for _ in range(rng.randint(1, 6)))))
    return out


def make_html(blocks: list[tuple[str, str]]) -> str:
    body = "\n".join(f"<{tag}>{text}</{tag}>" for tag, text in blocks)
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        "body{background:#fffdf8;color:#222;font:18px/1.5 'DejaVu Serif',serif;"
        "max-width:760px;margin:0 auto;padding:40px 20px 2000px}"
        "h2{text-align:center;font-size:22px;margin:60px 0 30px}p{margin:0 0 14px}"
        "</style></head><body>" + body + "</body></html>"
    )


def scroll_y(t: float, max_y: float, jump_to: float) -> float:
    """Vị trí cuộn lúc t theo kịch bản (cuộn mượt 250 ms mỗi lần lăn chuột)."""
    gestures: list[tuple[float, float, float]] = []
    t0 = 1.0
    while t0 < 30.0:  # nhịp đọc: 300 px mỗi 3 s
        gestures.append((t0, 300.0, 0.25))
        t0 += 3.0
    t0 = 30.0
    while t0 < 45.0:  # cuộn liên tục: 120 px mỗi 0,5 s
        gestures.append((t0, 120.0, 0.25))
        t0 += 0.5
    y = 0.0
    for start, dy, dur in gestures:
        if t <= start:
            break
        f = min(1.0, (t - start) / dur)
        y += dy * (1 - (1 - f) ** 3)
    if t >= 57.0:
        y = jump_to
    return max(0.0, min(max_y, y))


_NODE = r"""
const { chromium } = require(process.env.PW_MODULE || 'playwright');
const fs = require('fs');
(async () => {
  const [html, mode, arg, w, h] = process.argv.slice(2);
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: +w, height: +h } });
  await page.setContent(fs.readFileSync(html, 'utf8'));
  if (mode === 'layout') {
    const paras = await page.evaluate(() => Array.from(document.querySelectorAll('p,h2')).map(e => {
      const r = e.getBoundingClientRect();
      return [r.left, r.top + window.scrollY, r.width, r.height, e.innerText]; }));
    const maxY = await page.evaluate(() => document.body.scrollHeight - window.innerHeight);
    fs.writeFileSync(arg, JSON.stringify({ paras, maxY }));
  } else {
    const plan = JSON.parse(fs.readFileSync(arg, 'utf8'));
    for (const [name, y] of plan.shots) {
      await page.evaluate(v => window.scrollTo(0, v), y);
      await page.screenshot({ path: plan.dir + '/' + name });
    }
  }
  await browser.close();
})();
"""


def _node(script: Path, *argv: str) -> None:
    import os
    import subprocess

    env = dict(os.environ)
    env.setdefault("PW_MODULE", "/opt/node-tools/node_modules/playwright")
    subprocess.run(["node", str(script), *argv], check=True, env=env, timeout=600)


def capture(args: argparse.Namespace) -> int:
    """Chụp bằng Playwright của Node có sẵn trong máy (không cài thêm gói Python)."""
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    html = out / "page.html"
    html.write_text(make_html(make_text(args.seed, args.paras)), encoding="utf-8")
    script = out / "shoot.js"
    script.write_text(_NODE, encoding="utf-8")
    size = (str(args.width), str(args.height))
    _node(script, str(html), "layout", str(out / "layout.json"), *size)
    layout = json.loads((out / "layout.json").read_text(encoding="utf-8"))
    paras, max_y = layout["paras"], layout["maxY"]
    heads = [p for p in paras if p[4].startswith("CHAPTER")]
    jump_to = heads[1][1] - 60 if len(heads) > 1 else max_y / 2
    frames, truth, shots = [], [], []
    for i in range(int(PHASES[-1][2] * FPS)):
        t = i / FPS
        y = round(scroll_y(t, max_y, jump_to))
        name = f"f{i:05d}.png"
        shots.append([name, y])
        frames.append({"ev": "scan", "t": t, "origin": [0, 0, args.width, args.height],
                       "frame": name})  # fmt: skip
        truth.append({"t": t, "y": y})
    plan = out / "plan.json"
    plan.write_text(json.dumps({"dir": str(out), "shots": shots}), encoding="utf-8")
    _node(script, str(html), "shots", str(plan), *size)
    with (out / "trace.jsonl").open("w", encoding="utf-8") as f:
        for e in frames:
            f.write(json.dumps(e) + "\n")
    (out / "truth.json").write_text(
        json.dumps({"paras": paras, "frames": truth, "size": [args.width, args.height]}),
        encoding="utf-8",
    )
    print(f"Đã chụp {len(frames)} khung -> {out}")
    return 0


# ----------------------------------------------------------------- chạy lại


@dataclass
class Para:
    x: float
    y: float  # theo trang
    w: float
    h: float
    text: str
    words: frozenset[str]


def _words(text: str) -> frozenset[str]:
    return frozenset(w.strip(".,!?\"'—;:").lower() for w in text.split() if len(w) > 2)


class FakeMain:
    """Model chính giả (Ollama): trong lúc "chờ model" các khung sau vẫn được quét."""

    model_id = "sim-main"

    def __init__(self, sim: WebSim) -> None:
        self.sim = sim

    def translate(self, segments, ctx) -> dict[int, str]:  # noqa: ANN001, ARG002
        chars = sum(len(s.text) for s in segments)
        self.sim.calls += 1
        self.sim.step_until(self.sim.now + self.sim.args.main_base + chars / self.sim.args.main_cps)
        return {s.region_id: f"[vi] {s.text}" for s in segments}


class FakeDraft:
    model_id = "sim-draft"
    last_cacheable = False

    def translate(self, segments, ctx) -> dict[int, str]:  # noqa: ANN001, ARG002
        return {s.region_id: f"[nháp] {s.text}" for s in segments}


class _Api:
    def rect(self, hwnd):  # noqa: ANN001, ANN201, ARG002
        return None


class WebSim:
    def __init__(self, folder: Path, engine, args: argparse.Namespace) -> None:  # noqa: ANN001
        from replay_trace import _Api as ReplayApi
        from replay_trace import load_frames

        from dichtat.app.window_mode import AdaptiveOcr, WindowScanner
        from dichtat.core.pipeline import ScreenPipeline
        from dichtat.storage.db import Database

        self.args = args
        self.frames = load_frames(folder)
        truth = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
        self.ys = [f["y"] for f in truth["frames"]]
        self.size = truth["size"]
        self.paras = [Para(x, y, w, h, t, _words(t)) for x, y, w, h, t in truth["paras"]]
        self.i = 0
        self.now = self.frames[0].t
        self.cur = None
        self.calls = 0
        self.scanner = WindowScanner(
            ocr_factory=lambda lang: engine,  # noqa: ARG005
            translator_factory=lambda name: FakeMain(self),  # noqa: ARG005
            db_factory=lambda: Database(":memory:"),
            window_api=ReplayApi(),
            interval_ms=500,
            min_call_s=0.5,
            clock=lambda: self.now,
        )
        self.scanner.follow_scroll = True
        self.scanner.translator_name = "ollama"
        self.pipeline = ScreenPipeline(
            AdaptiveOcr(engine), tracker=self.scanner._tracker, ocr_lang="en", follow_scroll=True
        )
        self.wake = threading.Event()
        self.last_rect = None
        self.last_full = -1e9
        self.busy_until = -1e9
        self.draft_service = None
        self.draft_job = None
        self.draft_done = 0.0
        self.draft_results = []
        self.ctx = None
        self.samples: list[dict] = []
        self.stint: dict[int, float] = {}  # đoạn -> lúc bắt đầu thấy trọn
        self.covered: dict[int, set[str]] = {}
        self.lat: dict[str, list[tuple[str, float]]] = {"draft": [], "final": []}
        self.never: list[tuple[str, float]] = []
        self.notes: dict[int, str] = {}
        self.stale_since: dict[int, float] = {}
        self.stale_runs: list[float] = []
        self.overlap_frames = 0
        self.stale_frames = 0
        self.stale_items = 0
        self.items_total = 0

    # ----- khung hình -----
    def grab(self, rect):  # noqa: ANN001, ANN201
        return self.cur, rect

    def close(self) -> None:
        pass

    def _draft_step(self) -> None:
        sc = self.scanner
        if self.draft_job is not None and self.now >= self.draft_done:
            sc.draft_apply(self.draft_job, self.draft_results, 0.0)
            self.draft_job = None
        if self.draft_job is None and self.args.draft:
            job = sc.draft_pick()
            if job is not None:
                self.draft_results = self.draft_service.translate(job.batch, self.ctx)
                chars = sum(len(s.text) for s in job.batch)
                self.draft_job = job
                self.draft_done = self.now + self.args.draft_base + chars * self.args.draft_cpc
                sc._drafting = True

    def step_until(self, t_end: float) -> None:
        from replay_trace import load_bgra

        sc = self.scanner
        while self.i < len(self.frames) and self.frames[self.i].t <= t_end:
            fr = self.frames[self.i]
            self.now = fr.t
            self.cur = load_bgra(fr.path)
            self._draft_step()
            if self.now >= self.busy_until:
                full = fr.origin != self.last_rect or self.now - self.last_full >= 0.49
                if not full and sc._quick_once(self.pipeline, self, 0, fr.origin, self.wake):
                    full = True
                if full:
                    sc._scan_once(self.pipeline, self, 0, fr.origin, self.last_rect, self.wake)
                    self.last_full = self.now
                    self.busy_until = self.now + self.args.ocr_s
                self.last_rect = fr.origin
            self.measure(self.i)
            self.i += 1

    def run(self) -> None:
        from dichtat.app.window_mode import DRAFT_GROUP
        from dichtat.context.profiles import default_profile
        from dichtat.core.service import TranslationService
        from dichtat.storage.db import Database

        self.ctx = default_profile().context("en")
        self.scanner.ctx = self.ctx
        service = TranslationService(FakeMain(self), Database(":memory:"), batch_size=40)
        self.draft_service = TranslationService(
            FakeDraft(), Database(":memory:"), batch_size=DRAFT_GROUP
        )
        stop = threading.Event()
        while self.i < len(self.frames):
            self.step_until(self.now)
            self.scanner._translate_step(service, self.ctx, stop)
            if self.i < len(self.frames):
                self.now = max(self.now, self.frames[self.i].t)
        self.finish()

    # ----- đo -----
    def phase(self, t: float) -> str:
        return next((name for name, a, b in PHASES if a <= t < b), PHASES[-1][0])

    def measure(self, i: int) -> None:
        y, h_ = self.ys[i], self.size[1]
        t = self.now
        views = self.scanner.snapshot()
        items = []
        for v in views:
            # Bản dịch bằng luật (tiêu đề chương) không có tiền tố của bộ dịch giả: là bản chính.
            kind = "draft" if "[nháp]" in v.text else "final"
            # Tiêu đề dịch bằng luật ("CHƯƠNG II."): đổi lại từ khoá để so với chữ gốc.
            src = v.text.replace("[nháp] ", "").replace("[vi] ", "")
            src = src.replace("CHƯƠNG", "CHAPTER").replace("Chương", "Chapter")
            items.append((v.region_id, v.rect, kind, _words(src)))
        visible = []
        for k, p in enumerate(self.paras):
            top = p.y - y
            if top >= 0 and top + p.h <= h_:
                visible.append(k)
        # Khung vẽ kẹt sai chỗ: chữ của nó không khớp chữ các đoạn đang nằm dưới nó. Đoạn được che
        # đúng: một khung vẽ phủ phần lớn đoạn và mang phần lớn chữ của đoạn (vùng gộp nhiều đoạn
        # thì che đúng cả các đoạn đó).
        frame_rects = {k: (p.x, p.y - y, p.w, p.h) for k, p in enumerate(self.paras)}

        def inter(rect, k: int) -> float:  # noqa: ANN001
            x, yy, w, h = frame_rects[k]
            ix = max(0.0, min(rect.right, x + w) - max(rect.x, x))
            iy = max(0.0, min(rect.bottom, yy + h) - max(rect.y, yy))
            return ix * iy

        stale = 0
        hit: dict[int, set[str]] = {}
        bad: set[int] = set()
        for rid, rect, kind, words in items:
            if not words:
                continue
            under = [k for k in range(len(self.paras)) if inter(rect, k) > 0]
            union = (
                frozenset().union(*(self.paras[k].words for k in under)) if under else frozenset()
            )
            if len(words & union) < 0.6 * len(words):
                stale += 1
                bad.add(rid)
                if rid not in self.stale_since:
                    self.stale_since[rid] = t
                    if self.args.debug:
                        region = self.scanner._tracker.get(rid)
                        print(
                            f"~~ kẹt? vùng {rid} lúc {t:.2f} s {rect} khớp {len(words & union)}/"
                            f"{len(words)} đoạn dưới {under}"
                            f" v{region.version if region else '-'}"
                            f" chữ {' '.join(sorted(words))[:70]!r}"
                        )
                continue
            for k in under:
                p = self.paras[k]
                # Khung đoạn trong truth rộng hết cột (760 px) còn chữ tiêu đề, lời thoại ngắn chỉ
                # chiếm một phần: so với phần nhỏ hơn giữa khung đoạn và khung vẽ.
                need = 0.5 * min(p.w * p.h, rect.w * rect.h)
                if inter(rect, k) >= need and len(p.words & words) >= 0.6 * len(p.words):
                    hit.setdefault(k, set()).add(kind)
        for rid in list(self.stale_since):
            if rid not in bad:
                run = t - self.stale_since.pop(rid)
                self.stale_runs.append(run)
                if self.args.debug and run >= 0.5:
                    print(f"~~ vùng {rid} kẹt {run:.2f} s, hết lúc {t:.2f} s")
        self.items_total += len(items)
        self.stale_items += stale
        self.stale_frames += stale > 0
        rects = [r for _, r, _, _ in items]
        if any(
            a.intersection(b) is not None and a.intersection(b).area > 0.2 * min(a.area, b.area)
            for n, a in enumerate(rects)
            for b in rects[n + 1 :]
        ):
            self.overlap_frames += 1
        for k in list(self.stint):
            if k not in visible:
                start = self.stint.pop(k)
                if not self.covered.pop(k, set()):
                    self.never.append((self.phase(start), t - start))
                    if self.args.debug:
                        head = self.paras[k].text[:60]
                        print(f"-- đoạn {k} thấy trọn {start:.2f}-{t:.2f} s: {head!r}")
                        print(self.notes.pop(k, "   (không có ghi chú)"))
                self.notes.pop(k, None)
        for k in visible:
            if k not in self.stint:
                self.stint[k] = t
                self.covered[k] = set()
            elif self.args.debug and k not in self.notes and t - self.stint[k] >= 1.5:
                if not self.covered[k] and not hit.get(k):
                    self.notes[k] = self._explain(k, y, items)
            got = hit.get(k, set())
            for kind in ("draft", "final"):
                if kind in got and kind not in self.covered[k]:
                    self.covered[k].add(kind)
                    self.lat[kind].append((self.phase(self.stint[k]), t - self.stint[k]))
                    if kind == "final" and "draft" not in self.covered[k]:
                        self.covered[k].add("draft")
                        self.lat["draft"].append((self.phase(self.stint[k]), t - self.stint[k]))

    def _explain(self, k: int, y: float, items) -> str:  # noqa: ANN001
        """Các vùng của tracker và khung đang vẽ nằm trên một đoạn chưa có bản dịch (1,5 s sau khi
        đoạn hiện trọn): để tìm nguyên nhân."""
        p = self.paras[k]
        top = p.y - y
        lines = [f"   lúc {self.now:.2f} s đoạn ở y={top:.0f}-{top + p.h:.0f}"]
        for r in self.scanner._tracker.regions():
            if r.rect.bottom < top or r.rect.y > top + p.h:
                continue
            lines.append(
                f"   vùng {r.region_id} v{r.version} y={r.rect.y}-{r.rect.bottom}"
                f" dịch={bool(r.translated_text)} nháp={r.draft} cũ={r.stale_text is not None}"
                f" {r.source_text[:50]!r}"
            )
        job = self.draft_job
        lines.append(f"   nháp đang làm: {[s.region_id for s in job.batch] if job else None}")
        return "\n".join(lines)

    def finish(self) -> None:
        for k, start in self.stint.items():
            if not self.covered.get(k):
                self.never.append((self.phase(start), self.now - start))
        self.stint.clear()

    def report(self) -> dict:
        def stats(xs: list[float]) -> dict:
            if not xs:
                return {"n": 0}
            xs = sorted(xs)
            return {
                "n": len(xs),
                "p50": round(statistics.median(xs), 2),
                "p90": round(xs[int(0.9 * (len(xs) - 1))], 2),
                "max": round(xs[-1], 2),
            }

        out: dict = {"phases": {}}
        for name, _, _ in PHASES:
            out["phases"][name] = {
                "nháp": stats([d for ph, d in self.lat["draft"] if ph == name]),
                "dịch chính": stats([d for ph, d in self.lat["final"] if ph == name]),
                "không kịp có gì": stats([d for ph, d in self.never if ph == name]),
            }
        runs = [r for r in self.stale_runs if r >= 0.5]
        out["kẹt sai chỗ >= 0,5 s"] = {
            "lần": len(runs),
            "tổng s": round(sum(runs), 2),
            "lâu nhất": round(max(self.stale_runs, default=0.0), 2),
        }
        out["chồng (khung)"] = self.overlap_frames
        out["lượt model chính"] = self.calls
        out["khung"] = len(self.frames)
        return out


def run(args: argparse.Namespace) -> int:
    from replay_trace import make_engine

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    sim = WebSim(args.folder, make_engine(args.ocr, "en"), args)
    sim.run()
    rep = sim.report()
    rep["giây chạy"] = round(time.perf_counter() - t0)
    text = json.dumps(rep, ensure_ascii=False, indent=1)
    print(text)
    if args.json:
        Path(args.json).write_text(text, encoding="utf-8")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--paras", type=int, default=80)
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--width", type=int, default=1280)
    c.add_argument("--height", type=int, default=800)
    r = sub.add_parser("run")
    r.add_argument("folder", type=Path)
    r.add_argument("--ocr", choices=("windows", "rapid"), default="rapid")
    r.add_argument("--ocr-s", type=float, default=0.2, help="thời gian một lần quét đầy đủ")
    r.add_argument("--main-base", type=float, default=0.8, help="độ trễ cố định model chính")
    r.add_argument("--main-cps", type=float, default=120.0, help="ký tự/giây model chính")
    r.add_argument("--draft-base", type=float, default=0.12)
    r.add_argument("--draft-cpc", type=float, default=0.0012, help="giây mỗi ký tự bản nháp")
    r.add_argument("--no-draft", dest="draft", action="store_false")
    r.add_argument("--json", default="")
    r.add_argument("--debug", action="store_true", help="in nguyên nhân đoạn không kịp có gì")
    args = ap.parse_args(argv)
    return capture(args) if args.cmd == "capture" else run(args)


if __name__ == "__main__":
    sys.exit(main())
