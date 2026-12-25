"""Thử nghe một cuộc hội thoại dài, không phát ra loa: `--voice-dialogue-test`.

Windows đọc một đoạn hội thoại hai giọng (câu ngắn, nói liền nhau như người thật) ra tệp WAV,
rồi tệp được đưa vào bộ dịch giọng nói đúng nhịp thời gian thật như đang nghe loa. Whisper và
bộ dịch là thật (theo Cài đặt), bộ nhớ dịch thì không dùng.

Chạy hai lượt để so: "kiểu cũ" (từng câu một, hàng chờ 3 câu như bản trước 24/12) và "kiểu
mới" (gộp câu đang chờ). Hết tệp thì nguồn không gửi mẫu nào nữa, giống loa ngừng phát: câu
cuối phải vẫn được chốt.
"""

from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from dichtat.app.settings import Settings
from dichtat.engines.audio.capture import StreamResampler
from dichtat.engines.audio.vad import SAMPLE_RATE

# Hội thoại mẫu: câu ngắn đan xen, chỗ khó nhất với bản cũ (mỗi câu tốn 3-4 s nhận giọng).
DIALOGUE = (
    ("David", "Hey, are you still at the office?"),
    ("Zira", "Yes, I'm finishing the report. Why?"),
    ("David", "The client called again."),
    ("Zira", "Again? What did they want this time?"),
    ("David", "They want the meeting moved to Friday morning."),
    ("Zira", "Friday is fine for me."),
    ("David", "Great. Can you send them the new numbers before then?"),
    ("Zira", "Sure. Which numbers exactly?"),
    ("David", "The sales from last month, and the plan for next quarter."),
    ("Zira", "Okay. I'll send them tonight."),
    ("David", "Thanks. Did you eat yet?"),
    ("Zira", "Not yet. I'm starving."),
    ("David", "Let's get noodles after work."),
    ("Zira", "Good idea. The place near the station?"),
    ("David", "No, that one closed last week."),
    ("Zira", "Really? That's too bad."),
    ("David", "There's a new one across the street from the bank."),
    ("Zira", "I've seen it. Is it expensive?"),
    ("David", "Not really. About the same price."),
    ("Zira", "All right. Meet me downstairs at seven."),
    ("David", "Seven is a bit early. How about seven thirty?"),
    ("Zira", "Fine. Don't be late this time."),
    ("David", "I promise I won't."),
    ("Zira", "You said that last time too."),
    ("David", "That was the traffic, not me."),
    ("Zira", "Sure it was. See you later."),
)


def synth_dialogue_wav(lines: tuple[tuple[str, str], ...], path: Path, pause_ms: int = 300) -> str:
    """Đọc hội thoại bằng các giọng tiếng Anh có sẵn của Windows ra WAV 16 kHz mono.

    Mỗi câu một giọng theo tên (David, Zira...); không có giọng đó thì dùng giọng đầu tiên.
    Trả về "" nếu được, không thì lý do lỗi.
    """
    import subprocess

    from dichtat.app.self_test import _ps_quote

    text_file = path.with_suffix(".txt")
    text_file.write_text("\n".join(f"{who}|{text}" for who, text in lines), encoding="utf-8")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$vs = @($s.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo } | "
        "Where-Object { $_.Culture.Name -eq 'en-US' }); "
        "if ($vs.Count -eq 0) { exit 3 }; "
        "$p = New-Object System.Speech.Synthesis.PromptBuilder; "
        f"$lines = [IO.File]::ReadAllLines({_ps_quote(str(text_file))}, [Text.Encoding]::UTF8); "
        "foreach ($l in $lines) { $parts = $l.Split('|', 2); "
        "$vi = $vs | Where-Object { $_.Name -like ('*' + $parts[0] + '*') } | "
        "Select-Object -First 1; if (-not $vi) { $vi = $vs[0] }; "
        "$p.StartVoice($vi); $p.AppendText($parts[1]); $p.EndVoice(); "
        f"$p.AppendBreak([TimeSpan]::FromMilliseconds({pause_ms})) }}; "
        "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, "
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
        "[System.Speech.AudioFormat.AudioChannel]::Mono); "
        f"$s.SetOutputToWaveFile({_ps_quote(str(path))}, $fmt); $s.Speak($p); $s.Dispose()"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=180
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"không chạy được PowerShell: {e}"
    if res.returncode == 3:
        return "Windows chưa có giọng đọc tiếng Anh"
    if res.returncode != 0 or not path.exists() or path.stat().st_size < 1000:
        return f"tạo giọng đọc lỗi (mã {res.returncode})"
    return ""


def load_wav_16k(path: Path) -> np.ndarray:
    """Đọc WAV PCM 16-bit, trộn về một kênh, đổi về 16 kHz float32."""
    with wave.open(str(path), "rb") as w:
        if w.getsampwidth() != 2:
            raise ValueError("chỉ đọc WAV 16-bit")
        channels, rate = w.getnchannels(), w.getframerate()
        raw = w.readframes(w.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        data = data[: data.size - data.size % channels].reshape(-1, channels).mean(axis=1)
    return StreamResampler(rate)(data) if rate != SAMPLE_RATE else data


def synth_music(n: int, seed: int = 7) -> np.ndarray:
    """Nhạc nền tổng hợp (hợp âm đổi mỗi 2 s, bass, trống, hi-hat), để thử nghe khi nhạc to mà
    không cần tệp nhạc có bản quyền. Không giống nhạc thật hoàn toàn: chỉ để so cũ/mới."""
    rng = np.random.default_rng(seed)
    sr = SAMPLE_RATE
    t = np.arange(n, dtype=np.float32) / sr
    out = np.zeros(n, dtype=np.float32)
    chords = (
        (220.0, 277.2, 329.6),
        (196.0, 246.9, 293.7),
        (174.6, 220.0, 261.6),
        (196.0, 233.1, 293.7),
    )
    bar = 2 * sr
    for i, start in enumerate(range(0, n, bar)):
        seg = slice(start, min(n, start + bar))
        tt = t[seg]
        for f in chords[i % len(chords)]:
            for k, amp in ((1, 1.0), (2, 0.5), (3, 0.25)):  # vài hoạ âm cho giống đàn
                out[seg] += amp * np.sin(2 * np.pi * f * k * tt)
        out[seg] += 1.5 * np.sin(2 * np.pi * chords[i % len(chords)][0] / 2 * tt)  # bass
    beat = sr // 2
    kick_len, hat_len = int(0.15 * sr), int(0.05 * sr)
    kick_t = np.arange(kick_len, dtype=np.float32) / sr
    kick = 6.0 * np.sin(2 * np.pi * 60 * kick_t) * np.exp(-kick_t * 25)
    for start in range(0, n, beat):
        m = min(kick_len, n - start)
        out[start : start + m] += kick[:m]
        h = start + beat // 2
        if h < n:
            m = min(hat_len, n - h)
            out[h : h + m] += (
                1.2
                * rng.standard_normal(m).astype(np.float32)
                * np.exp(-np.arange(m, dtype=np.float32) / (0.01 * sr))
            )
    return out / max(1e-6, float(np.sqrt(np.mean(out**2))))


def mix_music(speech: np.ndarray, db: float, seed: int = 7) -> np.ndarray:
    """Trộn nhạc nền to hơn giọng `db` dB (so độ to trung bình của những đoạn có tiếng nói)."""
    frames = speech[: speech.size - speech.size % 512].reshape(-1, 512)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    voiced = rms[rms > 0.1 * float(rms.max(initial=0.0))]
    level = float(np.sqrt(np.mean(voiced**2))) if voiced.size else 0.05
    music = synth_music(speech.size, seed) * level * (10 ** (db / 20))
    mixed = speech + music
    peak = float(np.max(np.abs(mixed), initial=0.0))
    return (mixed / peak * 0.95 if peak > 0.95 else mixed).astype(np.float32)


class WavFileSource:
    """Nguồn âm thanh từ mảng có sẵn, nhả từng mẩu `chunk_s` đúng nhịp thời gian thật.

    Hết dữ liệu thì không trả mẫu nào nữa (như WASAPI khi loa ngừng phát).
    """

    name = "tệp hội thoại thử"

    def __init__(self, audio: np.ndarray, chunk_s: float = 0.1) -> None:
        self.audio = audio.astype(np.float32)
        self.chunk = max(1, int(chunk_s * SAMPLE_RATE))
        self.pos = 0
        self.t0: float | None = None

    @property
    def length_s(self) -> float:
        return self.audio.size / SAMPLE_RATE

    def start(self) -> None:
        self.pos = 0
        self.t0 = None  # bắt đầu tính giờ ở lần đọc thật đầu tiên (sau khi nạp xong model)

    def read(self, timeout: float) -> np.ndarray:
        empty = np.zeros(0, dtype=np.float32)
        if timeout <= 0:
            return empty
        if self.t0 is None:
            self.t0 = time.monotonic()
        if self.pos >= self.audio.size:
            time.sleep(timeout)
            return empty
        end = min(self.audio.size, self.pos + self.chunk)
        wait = self.t0 + end / SAMPLE_RATE - time.monotonic()
        if wait > timeout:
            time.sleep(timeout)
            return empty
        if wait > 0:
            time.sleep(wait)
        out = self.audio[self.pos : end]
        self.pos = end
        return out

    def stop(self) -> None:
        pass


class _OneByOne:
    """Bọc bộ nhận giọng, giấu transcribe_many: nhận từng câu một như bản cũ."""

    def __init__(self, engine) -> None:  # noqa: ANN001
        self._engine = engine
        self.name = engine.name
        self.filter_limits = getattr(engine, "filter_limits", None)

    def load(self) -> None:
        self._engine.load()

    def transcribe(self, audio, language):  # noqa: ANN001
        return self._engine.transcribe(audio, language)


def _run_once(  # noqa: ANN001
    app: QApplication,
    settings: Settings,
    audio: np.ndarray,
    engine,
    old: bool,
    denoise: Path | None = None,
) -> dict:
    from dichtat.app.self_test import wait_until
    from dichtat.app.snip_app import build_translator, live_min_call_s
    from dichtat.app.voice_mode import VoiceTranslator
    from dichtat.context.profiles import default_profile
    from dichtat.engines.audio.vad import UtteranceSegmenter, default_vad
    from dichtat.storage.db import Database

    source = WavFileSource(audio)
    voice = VoiceTranslator(
        source_factory=lambda: source,
        engine_factory=(lambda: _OneByOne(engine)) if old else (lambda: engine),
        translator_factory=lambda name: build_translator(name, settings),
        db_factory=lambda: Database(":memory:"),
        segmenter_factory=lambda: UtteranceSegmenter(vad=default_vad(denoise=denoise)),
        min_call_s=live_min_call_s(settings),
        **({"max_pending_audio": 3} if old else {}),
    )
    heard: dict[int, tuple[str, float]] = {}
    translated: dict[int, tuple[str, float]] = {}
    states: list[str] = []
    finished: list[str] = []
    joined: dict[int, str] = {}  # câu nói tiếp câu trước: chữ của cả câu
    voice.line_heard.connect(lambda i, t: heard.__setitem__(i, (t, time.monotonic())))
    voice.line_joined.connect(lambda i, before, whole: joined.__setitem__(i, whole))
    merged: set[int] = set()  # mẩu đã gộp vào câu sau: có thể không có bản dịch riêng
    voice.line_joined.connect(lambda i, before, whole: merged.add(before))
    voice.line_translated.connect(lambda i, t: translated.__setitem__(i, (t, time.monotonic())))
    voice.state_changed.connect(states.append)
    voice.finished.connect(finished.append)
    max_backlog = 0.0
    try:
        voice.start(settings.translator, default_profile().context("en"), "en")
        if not wait_until(app, lambda: "listening" in states or bool(finished), 120_000):
            return {"error": "không bắt đầu nghe được"}
        if finished:
            return {"error": finished[0]}
        deadline = time.monotonic() + source.length_s + 60
        while time.monotonic() < deadline:
            app.processEvents()
            now = time.monotonic()
            with voice._audio_cv:
                oldest = voice._audio[0][0] if voice._audio else None
            if oldest is not None:
                max_backlog = max(max_backlog, now - oldest)
            ended = source.t0 is not None and now > source.t0 + source.length_s + 3.0
            idle = not voice._audio and not voice._pending
            last = max((t for _, t in heard.values()), default=0.0)
            if (
                ended
                and idle
                and now > last + 2.0
                and all(i in translated or i in merged for i in heard)
            ):
                break
            time.sleep(0.05)
        end_at = source.t0 + source.length_s if source.t0 is not None else time.monotonic()
        last_tr = max((t for _, t in translated.values()), default=end_at)
    finally:
        voice.stop()
    return {
        "lines": [heard[i][0] for i in sorted(heard)],
        "translated": sum(1 for i in heard if i in translated or i in merged),
        "dropped": voice.stats["dropped_audio"],
        "filtered": voice.stats["filtered"],
        "stt_calls": voice.stats["stt_calls"],
        "utterances": voice.stats["utterances"],
        "max_backlog": max_backlog,
        "tail": max(0.0, last_tr - end_at),
        "samples": [
            (joined.get(i, heard[i][0]), translated.get(i, ("", 0))[0]) for i in sorted(heard)
        ][:4],
    }


def run_dialogue_test(
    app: QApplication,
    settings: Settings,
    light: bool = False,
    models: list[str] | None = None,
    denoise: list[bool] | None = None,
    music_db: float | None = None,
) -> int:
    """light=True: chỉ chạy kiểu mới, bộ nhận giọng 2 luồng, bản dịch giả (không dùng card đồ
    họa). Laptop từng màn hình xanh (0x133) khi bài đầy đủ chạy Whisper 4 luồng cùng Ollama.

    models: các bộ nhận giọng cần so (vd. ["small", "sensevoice"]), chạy lần lượt từng cái;
    bỏ trống là bộ trong Cài đặt.
    denoise: các kiểu lọc nhạc nền cần so (vd. [False, True]); bỏ trống là theo Cài đặt.
    music_db: trộn nhạc nền tổng hợp to hơn giọng chừng này dB (vd. 3, 6)."""
    import shutil
    import tempfile
    from dataclasses import replace

    from dichtat.app.self_test import _Report, word_accuracy
    from dichtat.config import data_dir
    from dichtat.engines.stt.factory import SENSEVOICE, make_stt_engine, stt_label

    r = _Report()
    print("== Dịch Tất: thử nghe hội thoại dài (không phát ra loa) ==", flush=True)
    data_dir().mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="dialogue-test-", dir=data_dir()))
    try:
        wav = tmp / "hoi-thoai.wav"
        err = synth_dialogue_wav(DIALOGUE, wav)
        if not r.check("Tạo hội thoại mẫu bằng giọng Windows", not err, err):
            return 1
        audio = load_wav_16k(wav)
        r.info(f"Hội thoại {len(DIALOGUE)} câu, dài {audio.size / SAMPLE_RATE:.1f} s")
        if music_db is not None:
            audio = mix_music(audio, music_db)
            r.info(f"Trộn nhạc nền tổng hợp to hơn giọng {music_db:g} dB")
        denoise_model = None
        modes = denoise if denoise else [settings.voice_denoise]
        if any(modes):
            from dichtat.engines.audio.denoise import ensure_model

            denoise_model = ensure_model()
            ok = denoise_model is not None
            if not r.check("Có model lọc nhạc nền", ok, "" if ok else "tải không được"):
                modes = [m for m in modes if not m] or [False]
        if light:
            settings = replace(settings, translator="mock")
            r.info("Bản nhẹ: bộ nhận giọng 2 luồng, bản dịch giả, chỉ chạy kiểu mới")
        expected = " ".join(text for _, text in DIALOGUE)
        for model in models or [settings.voice_model]:
            name = stt_label(model)
            try:
                engine = make_stt_engine(model, threads=2 if light else None)
            except ValueError as e:
                r.check(f"Bộ nhận giọng {model}", False, str(e))
                continue
            t0 = time.perf_counter()
            try:
                engine.load()
            except Exception as e:  # noqa: BLE001
                r.check(f"Nạp {name}", False, str(e))
                continue
            r.info(f"Nạp {name}: {time.perf_counter() - t0:.1f} s")
            # Kiểu cũ (nhận từng câu, hàng chờ 3 câu) chỉ có nghĩa với Whisper.
            with_old = not light and model != SENSEVOICE
            runs = [("kiểu cũ", True, False)] if with_old else []
            runs += [("kiểu mới" + (", lọc nhạc" if d else ""), False, d) for d in modes]
            new = None
            for mode, old, use_denoise in runs:
                label = f"{name}, {mode}"
                r.info(f"--- Lượt {label} ---")
                res = _run_once(
                    app, settings, audio, engine, old, denoise_model if use_denoise else None
                )
                if "error" in res:
                    r.check(f"[{label}] Nghe được", False, res["error"])
                    continue
                acc = word_accuracy(" ".join(res["lines"]), expected)
                res["acc"] = acc
                r.info(
                    f"[{label}] {len(res['lines'])} dòng, đúng {acc:.0%} số từ, bỏ vì máy chậm "
                    f"{res['dropped']}, nghi bịa {res['filtered']}, {res['stt_calls']} lượt nhận "
                    f"cho {res['utterances']} câu, chờ lâu nhất {res['max_backlog']:.1f} s, dịch "
                    f"xong {res['tail']:.1f} s sau khi hết tiếng, có bản dịch "
                    f"{res['translated']}/{len(res['lines'])}"
                )
                for src, vi in res["samples"]:
                    r.info(f"  {src} => {vi}")
                if not old:
                    new = res
            if new is None:
                continue
            r.check(
                f"[{name}] Không bỏ câu nào vì máy chậm",
                new["dropped"] == 0,
                f"bỏ {new['dropped']}",
            )
            r.check(
                f"[{name}] Nghe đúng hội thoại", new["acc"] >= 0.85, f"đúng {new['acc']:.0%} số từ"
            )
            r.check(
                f"[{name}] Câu nào nghe được cũng có bản dịch",
                new["translated"] == len(new["lines"]) and new["lines"],
                f"{new['translated']}/{len(new['lines'])}",
            )
            r.check(
                f"[{name}] Dịch xong ngay sau khi hết tiếng",
                new["tail"] <= 12.0,
                f"{new['tail']:.1f} s",
            )
            r.info(f"[{name}] chờ lâu nhất {new['max_backlog']:.1f} s")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(
        "== Kết quả:",
        "TẤT CẢ ĐẠT ==" if not r.failed else f"{len(r.failed)} mục lỗi ==",
        flush=True,
    )
    for name in r.failed:
        print(f"   - {name}", flush=True)
    return 0 if not r.failed else 1
