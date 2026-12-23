"""Thử nghiệm dịch giọng nói: nghe tiếng máy phát ra rồi chuyển thành chữ (chỉ để đo).

Việc làm:
1. Tạo câu nói mẫu bằng giọng đọc có sẵn của Windows (System.Speech), lưu WAV.
2. Vừa phát WAV đó ra loa vừa thu lại bằng WASAPI loopback (thu "tiếng máy đang phát").
3. Tìm đoạn có tiếng nói (Silero VAD đi kèm faster-whisper).
4. Chuyển thành chữ bằng faster-whisper (CPU int8, nhiều cỡ model) và bằng Ollama (model có
   nghe được, vd gemma4:e2b), đo thời gian và in kết quả.

    pip install pyaudiowpatch faster-whisper
    python tools/spike_voice.py
    python tools/spike_voice.py --models base small --ollama-model gemma4:e2b

Model faster-whisper tải từ huggingface.co lần đầu (base ~150 MB, small ~480 MB) vào
~/.dichtat/models. Không cần key, không tốn lượt Gemini.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
import wave
from pathlib import Path

import numpy as np

SAMPLES = {
    "en": (
        "Brother, I will protect you no matter what. "
        "The blacksmith says your sword needs repair. Come back tomorrow."
    ),
    "ja": "鍛冶屋は剣の修理が必要だと言った。明日また来てください。",
    "zh": "铁匠说你的剑需要修理。明天再来吧。",
    "ko": "대장장이가 검을 고쳐야 한다고 말했다. 내일 다시 오세요.",
}
CULTURES = {"en": "en-US", "ja": "ja-JP", "zh": "zh-CN", "ko": "ko-KR"}


def models_dir() -> Path:
    d = Path.home() / ".dichtat" / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


# ----------------------------------------------------------------- giọng đọc mẫu
def list_voices() -> list[str]:
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$s.GetInstalledVoices() | ForEach-Object "
        "{ $_.VoiceInfo.Culture.Name + '|' + $_.VoiceInfo.Name }"
    )
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=60
    )
    return [ln.strip() for ln in out.stdout.splitlines() if "|" in ln]


def synth(text: str, culture: str, path: Path) -> bool:
    """Đọc câu bằng giọng Windows của ngôn ngữ đó. False nếu máy không có giọng."""
    text_file = path.with_suffix(".txt")
    text_file.write_text(text, encoding="utf-8")
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$v = $s.GetInstalledVoices() | Where-Object "
        f"{{ $_.VoiceInfo.Culture.Name -eq '{culture}' }}"
        " | Select-Object -First 1; "
        "if (-not $v) { exit 3 }; "
        "$s.SelectVoice($v.VoiceInfo.Name); "
        f"$s.SetOutputToWaveFile('{path}'); "
        f"$s.Speak([IO.File]::ReadAllText('{text_file}', [Text.Encoding]::UTF8)); $s.Dispose()"
    )
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=120
    )
    return r.returncode == 0 and path.exists() and path.stat().st_size > 1000


# ----------------------------------------------------------------- âm thanh
def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        rate, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"cần WAV 16-bit, file là {width * 8}-bit")
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, rate


def to_16k(x: np.ndarray, rate: int) -> np.ndarray:
    """Đổi tần số lấy mẫu về 16 kHz (lọc trung bình rồi nội suy, đủ cho tiếng nói)."""
    if rate == 16000:
        return x.astype(np.float32)
    ratio = rate / 16000
    k = max(1, int(round(ratio)))
    if k > 1:  # lọc thông thấp đơn giản trước khi lấy mẫu thưa, tránh méo tiếng
        x = np.convolve(x, np.ones(k) / k, mode="same")
    n = int(len(x) / ratio)
    return np.interp(np.arange(n) * ratio, np.arange(len(x)), x).astype(np.float32)


def write_wav16(path: Path, x: np.ndarray) -> None:
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


def record_loopback_while_playing(wav: Path, extra_s: float = 1.0) -> tuple[np.ndarray, int, str]:
    import winsound

    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        dev = p.get_default_wasapi_loopback()
        rate = int(dev["defaultSampleRate"])
        ch = int(dev["maxInputChannels"])
        frames: list[bytes] = []
        stop = threading.Event()

        def cb(in_data, frame_count, time_info, status):  # noqa: ANN001, ARG001
            frames.append(in_data)
            return (None, pyaudio.paComplete if stop.is_set() else pyaudio.paContinue)

        stream = p.open(
            format=pyaudio.paInt16,
            channels=ch,
            rate=rate,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=1024,
            stream_callback=cb,
        )
        stream.start_stream()
        duration = read_wav(wav)[0].size / read_wav(wav)[1]
        winsound.PlaySound(str(wav), winsound.SND_FILENAME | winsound.SND_ASYNC)
        time.sleep(duration + extra_s)
        stop.set()
        time.sleep(0.2)
        stream.stop_stream()
        stream.close()
        data = np.frombuffer(b"".join(frames), dtype=np.int16).astype(np.float32) / 32768.0
        if ch > 1:
            data = data.reshape(-1, ch).mean(axis=1)
        return data, rate, str(dev["name"])
    finally:
        p.terminate()


# ----------------------------------------------------------------- chuyển thành chữ
def vad_segments(x16: np.ndarray) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    ts = get_speech_timestamps(x16, VadOptions(min_silence_duration_ms=500))
    return [(t["start"] / 16000, t["end"] / 16000) for t in ts]


def whisper(
    x16: np.ndarray, size: str, lang: str | None, device: str = "cpu"
) -> tuple[str, float, float]:
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    compute = "int8" if device == "cpu" else "int8_float16"
    model = WhisperModel(size, device=device, compute_type=compute, download_root=str(models_dir()))
    load_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    segs, info = model.transcribe(
        x16, language=lang, beam_size=1, vad_filter=True, condition_on_previous_text=False
    )
    text = " ".join(s.text.strip() for s in segs)
    run_s = time.perf_counter() - t1
    return f"[{info.language} {info.language_probability:.2f}] {text}", load_s, run_s


def ollama_transcribe(x16: np.ndarray, model: str, url: str) -> tuple[str, float]:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(x16, -1, 1) * 32767).astype(np.int16).tobytes())
    boundary = uuid.uuid4().hex
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="model"\r\n\r\n{model}\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
        + buf.getvalue()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/audio/transcriptions",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:  # noqa: S310
        data = json.loads(resp.read().decode("utf-8"))
    return str(data.get("text", data)), time.perf_counter() - t0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["en", "ja", "zh", "ko"])
    ap.add_argument("--models", nargs="+", default=["base", "small"])
    ap.add_argument("--ollama-model", default="gemma4:e2b", help="'' để bỏ qua Ollama")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--cuda", action="store_true", help="thử thêm faster-whisper trên card NVIDIA")
    args = ap.parse_args()
    cuda_broken = False

    print("Giọng đọc Windows có sẵn:", list_voices())
    tmp = Path(tempfile.mkdtemp(prefix="dichtat-voice-"))
    print("Thư mục tạm:", tmp)
    for lang in args.langs:
        print(f"\n===== {lang}: {SAMPLES[lang]}")
        src = tmp / f"tts_{lang}.wav"
        if not synth(SAMPLES[lang], CULTURES[lang], src):
            print(f"  Máy không có giọng đọc {CULTURES[lang]}: bỏ qua")
            continue
        try:
            rec, rate, dev = record_loopback_while_playing(src)
        except Exception as e:  # noqa: BLE001
            print(f"  Thu loopback lỗi: {type(e).__name__}: {e}")
            continue
        x16 = to_16k(rec, rate)
        write_wav16(tmp / f"loopback_{lang}.wav", x16)
        peak = float(np.abs(x16).max()) if x16.size else 0.0
        print(f"  Thu từ '{dev}' {rate} Hz: {x16.size / 16000:.1f} s, mức to nhất {peak:.2f}")
        if peak < 0.01:
            print("  Gần như im lặng: loa đang tắt tiếng hoặc thiết bị phát khác mặc định?")
        try:
            print("  Đoạn có tiếng nói (VAD):", [f"{a:.1f}-{b:.1f}s" for a, b in vad_segments(x16)])
        except Exception as e:  # noqa: BLE001
            print(f"  VAD lỗi: {e}")
        for size in args.models:
            for device in ["cpu", *(["cuda"] if args.cuda else [])]:
                for name, audio in (("loopback", x16), ("file gốc", to_16k(*read_wav(src)))):
                    if device == "cuda" and cuda_broken:
                        continue
                    try:
                        text, load_s, run_s = whisper(audio, size, None, device)
                        print(
                            f"  whisper {size}/{device} ({name}): nạp {load_s:.1f}s, "
                            f"chạy {run_s:.2f}s -> {text}"
                        )
                    except Exception as e:  # noqa: BLE001
                        print(f"  whisper {size}/{device} ({name}) lỗi: {type(e).__name__}: {e}")
                        if device == "cuda":
                            # Laptop 23/12: sau lỗi thiếu cublas64_12.dll, lần gọi CUDA tiếp theo
                            # trong cùng tiến trình treo vĩnh viễn. Lỗi một lần là bỏ hẳn CUDA.
                            cuda_broken = True
                            print("  Bỏ qua các lần thử CUDA còn lại")
        if args.ollama_model:
            try:
                text, s = ollama_transcribe(x16, args.ollama_model, args.ollama_url)
                print(f"  ollama {args.ollama_model}: {s:.2f}s -> {text}")
            except Exception as e:  # noqa: BLE001
                print(f"  ollama {args.ollama_model} lỗi: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
