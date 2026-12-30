"""Đọc lại câu tiếng Hàn bằng TinyASR (mã và model của dkaraush, Telegram, Apache-2.0).

Đo trên 60 câu Hàn người thật (FLEURS test, 30/12/2026), chữ sai SenseVoice -> TinyASR: tiếng sạch
3,5% -> 1,7%, lẫn nhạc to bằng lời 11,9% -> 4,5%. Đoạn dưới 3 giây thì không hơn. Tiếng Anh kém hơn
SenseVoice, tiếng Trung và Nhật không hơn, nên chỉ dùng cho tiếng Hàn.

Thư viện tinyasr.dll nằm cạnh tệp này (cách dựng: tinyasr.NGUON.txt). Model 36 MB tải lần đầu nghe
tiếng Hàn. Thiếu thư viện hay model thì giữ nguyên câu của SenseVoice.
"""

from __future__ import annotations

import ctypes
import gzip
import hashlib
import json
import logging
import shutil
import sys
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
MIN_S = 3.0  # đoạn ngắn hơn: SenseVoice nghe bằng hoặc hơn
COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
URL = f"https://raw.githubusercontent.com/dkaraush/tinyasr/{COMMIT}/models/"
# Tên tệp trên máy -> mã SHA256 sau khi giải nén (đo 30/12/2026). Khác là hỏng: không dùng.
FILES = {
    "ko.tzf": "e35c44fd5da9f41daed7a7a2f18ef5cf3c00946a828de698258a28dce367dc4b",
    "silero_vad.onnx": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
}
API_VERSION = 10
_CHUNK = 1 << 20
_TAIL = np.zeros(SAMPLE_RATE // 2, np.float32)  # lặng cuối câu để không cụt chữ cuối


def library_path() -> Path:
    name = "tinyasr.dll" if sys.platform == "win32" else "libtinyasr.so"
    return Path(__file__).with_name(name)


def model_dir() -> Path:
    from dichtat.engines.stt.sensevoice import models_dir

    return models_dir() / "tinyasr-ko"


def is_downloaded(folder: Path) -> bool:
    return all((folder / name).is_file() for name in FILES)


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "DichTat"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, _CHUNK)


def install_model(folder: Path, fetch: Callable[[str, Path], None] = _download) -> None:
    """Tải, giải nén, kiểm mã rồi mới đặt vào `folder`. OSError nếu tải hỏng."""
    work = folder.with_name(folder.name + ".tai-ve")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        for name, digest in FILES.items():
            packed = work / (name + ".gz")
            fetch(URL + name + ".gz", packed)
            sha = hashlib.sha256()
            with gzip.open(packed, "rb") as src, (work / name).open("wb") as out:
                while block := src.read(_CHUNK):
                    sha.update(block)
                    out.write(block)
            packed.unlink()
            if sha.hexdigest() != digest:
                raise OSError(f"tệp {name} sai mã kiểm tra")
        shutil.rmtree(folder, ignore_errors=True)
        work.rename(folder)
    except EOFError as e:  # gói .gz cụt
        raise OSError(str(e)) from e
    finally:
        shutil.rmtree(work, ignore_errors=True)


class TinyAsr:
    """Một model TinyASR đã nạp. Chỉ gọi từ một luồng một lúc."""

    def __init__(self, folder: Path, threads: int, library: Path | None = None) -> None:
        lib = ctypes.CDLL(str(library or library_path()))
        ptr, text, size = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t

        def bind(name: str, result: object, *args: object):  # noqa: ANN202
            fn = getattr(lib, "tinyasr_" + name)
            fn.restype, fn.argtypes = result, args
            return fn

        version = bind("version", ctypes.c_uint32)()
        if version != API_VERSION:
            raise OSError(f"tinyasr bản {version}, cần bản {API_VERSION}")
        self._new = bind("file_new", ptr, ptr, text, ctypes.c_uint32, text, size)
        self._push = bind("file_push", None, ptr, ptr, size)
        self._finish = bind("file_finish", None, ptr)
        self._next = bind("file_next", text, ptr)
        self._close = bind("file_free", None, ptr)
        self._err = ctypes.create_string_buffer(300)
        # Đọc tệp bằng Python rồi đưa cả khối: đường dẫn có dấu tiếng Việt vẫn mở được.
        load = bind("load", ptr, text, size, text, size, text, size)
        asr, vad = ((folder / name).read_bytes() for name in FILES)
        self._model = load(asr, len(asr), vad, len(vad), self._err, len(self._err))
        if not self._model:
            raise OSError(self._err.value.decode("utf-8", "replace"))
        bind("set_threads", None, ptr, ctypes.c_uint32)(self._model, threads)

    def read(self, audio: np.ndarray) -> str:
        """Chữ nghe được của một câu 16 kHz mono."""
        job = self._new(self._model, b"ko", 0, self._err, len(self._err))
        if not job:
            raise OSError(self._err.value.decode("utf-8", "replace"))
        try:
            pcm = np.concatenate([np.asarray(audio, np.float32).reshape(-1), _TAIL])
            self._push(job, pcm.ctypes.data, pcm.size)
            self._finish(job)
            out = ""
            while (piece := self._next(job)) is not None:
                for word in json.loads(piece):
                    out += ("" if word.get("join") else " ") + word["text"]
            return " ".join(out.split())
        finally:
            self._close(job)


class KoreanReader:
    """Tải và nạp TinyASR ở luồng nền khi gặp câu Hàn đầu tiên; chưa xong hay hỏng thì trả None."""

    def __init__(
        self,
        threads: int,
        folder: Path | None = None,
        library: Path | None = None,
        fetch: Callable[[str, Path], None] | None = None,
    ) -> None:
        self._threads, self._folder = threads, folder
        self._library = library or library_path()
        self._fetch = fetch or _download
        self._asr: TinyAsr | None = None
        self.state = "idle" if self._library.is_file() else "failed"

    def read(self, audio: np.ndarray) -> str | None:
        if audio.size < MIN_S * SAMPLE_RATE:
            return None
        if self.state == "idle":
            self.state = "loading"
            threading.Thread(target=self._load, name="tinyasr-load", daemon=True).start()
        if self.state != "ready" or self._asr is None:
            return None
        try:
            return self._asr.read(audio)
        except (OSError, ValueError):
            log.exception("TinyASR lỗi: từ giờ chỉ dùng SenseVoice")
            self.state = "failed"
            return None

    def _load(self) -> None:
        folder = self._folder or model_dir()
        try:
            if not is_downloaded(folder):
                log.info("Tải model nghe tiếng Hàn TinyASR (36 MB) từ %s", URL)
                install_model(folder, self._fetch)
            self._asr = TinyAsr(folder, self._threads, self._library)
            self.state = "ready"
            log.info("Đã nạp TinyASR cho tiếng Hàn")
        except (OSError, AttributeError) as e:  # AttributeError: thư viện thiếu hàm
            log.warning("Không dùng được TinyASR, tiếng Hàn vẫn nghe bằng SenseVoice: %s", e)
            self.state = "failed"
