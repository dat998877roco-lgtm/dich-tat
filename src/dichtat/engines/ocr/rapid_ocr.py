"""OCR chạy trên máy bằng RapidOCR (mô hình PaddleOCR, onnxruntime). Không cần quyền admin.

Dùng cho chữ Nhật, Trung, Hàn: Windows OCR cần cài gói ngôn ngữ bằng quyền Administrator,
còn RapidOCR chỉ cần `pip install rapidocr onnxruntime`.

- Nhật, Trung giản thể, Trung phồn thể, Anh: mô hình PP-OCRv6 small, có sẵn trong gói pip
  rapidocr 3.10 (không tải gì thêm).
- Nhật kiểu game: OverOCR-JA-PP-OCRv6 (Hon-Lu, Apache-2.0, PP-OCRv6 small học thêm chữ game và
  giao diện tiếng Nhật), 21 MB, app tải về lần đầu cần; chưa có thì dùng mô hình sẵn trong gói.
  Đo 31/12 trên cảnh dựng, đọc cả khung: đúng cả dòng 717 -> 770 trên 811, lẫn số và tiếng Anh
  212 -> 233 trên 241, thời gian như cũ. Chỗ kém hơn: câu dài có lúc sót một chữ kana.
- Hàn: PaddleOCR chưa có PP-OCRv6 tiếng Hàn, dùng korean-ppocrv6-small-rec (Beeam9, Apache-2.0,
  PP-OCRv6 small học thêm tiếng Hàn; dữ liệu học từ AI Hub và Wikipedia), 18 MB, app tải về lần
  đầu cần. Trong lúc tải hoặc khi tải hỏng dùng korean_PP-OCRv5_rec_mobile do RapidOCR tự tải.
  Thread nghiên cứu đo 25/12, đọc cả khung 80 ảnh game giả, 241 dòng: đúng cả dòng 199 -> 213,
  đúng cả dấu cách 155 -> 202, thời gian như cũ; riêng bước nhận chữ trên dòng cắt sẵn 200 -> 228.
  Từ 31/12 mỗi dòng đọc thêm bằng korean_PP-OCRv5_mobile_rec của PaddlePaddle (Apache-2.0, 13 MB,
  tải về lần đầu cần) rồi ghép hai lần đọc (two_readers.py).

Đo trên máy ảo Linux 23/12/2026 (vài lõi CPU, không GPU), ảnh chữ mẫu 2 dòng, chữ tối
trên nền sáng và chữ sáng trên nền tối: Nhật/Trung đọc đúng 100% từ cỡ 12 px, cỡ 10 px sai
1 ký tự; khoảng 90 ms mỗi vùng chữ nhỏ, khoảng 1 giây cho cả khung 1920x1080.
Chưa đo trên laptop Windows.

Truyện tranh Hàn (chữ viết tay trong bong bóng): `recognize_comic` dùng model nhận dạng
korean-handwriting-rec (VerifiedIdiot, Apache-2.0, PP-OCRv5 học thêm chữ viết tay; dữ liệu học
từ AI Hub). Thread nghiên cứu đo 24/12 trên 108 câu: viết tay 80 -> 100 đúng, chữ đậm 97 -> 98,
chữ sát dòng 90 -> 90; nhưng chữ in nhỏ kiểu game kém hơn (85 -> 78 trên 96, hay sai chữ
Latin) nên chỉ dùng ở chế độ truyện tranh. Model 15 MB tải về lần đầu cần, trong lúc tải dùng
model thường.
"""

from __future__ import annotations

import hashlib
import logging
import re
import shutil
import threading
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from dichtat.core.models import OcrLine, Rect
from dichtat.core.tilt import box_tilt
from dichtat.engines.ocr.char_sense import plain_reading, use_char_sense
from dichtat.engines.ocr.inner_dash import DASHES, dashes_between, restore_dashes
from dichtat.engines.ocr.line_ends import cover_ends
from dichtat.engines.ocr.look_alike import fix_look_alikes
from dichtat.engines.ocr.pixel_text import soften_pixels
from dichtat.engines.ocr.two_readers import add_second_reader
from dichtat.engines.ocr.windows_ocr import clean_cjk_spaces

log = logging.getLogger(__name__)

# Mã ngôn ngữ của app -> (tên ngôn ngữ nhận dạng của RapidOCR, phiên bản mô hình, cỡ mô hình)
_REC_MODELS: dict[str, tuple[str, str, str]] = {
    "ja": ("japan", "PP-OCRv6", "small"),
    "zh": ("ch", "PP-OCRv6", "small"),
    "zh-tw": ("chinese_cht", "PP-OCRv6", "small"),
    "en": ("en", "PP-OCRv6", "small"),
    "ko": ("korean", "PP-OCRv5", "mobile"),
}
SUPPORTED_LANGS = tuple(_REC_MODELS)
# Tiếng có model tải thêm đọc tốt hơn mô hình thường (_EXTRA_FILES)
_BETTER = {"ko": "ko-v6", "ja": "ja-game"}
# Ngôn ngữ mà mô hình có sẵn trong gói pip, không phải tải
BUNDLED_LANGS = ("ja", "zh", "zh-tw", "en")
# Kích thước ảnh đưa vào bước tìm chữ. Mặc định của RapidOCR phóng ảnh nhỏ lên cạnh ngắn
# 736 px (vùng chữ 300x80 thành 2760x736): chậm gấp ~7 lần mà không đọc tốt hơn. Giữ nguyên
# ảnh nhỏ, chỉ thu ảnh có cạnh dài trên 1920 px (cửa sổ game 1080p đọc ở kích thước gốc).
_MAX_SIDE = 1920
_DET_SIZE: dict[str, object] = {
    "Det.limit_type": "max",
    "Det.limit_side_len": _MAX_SIDE,
    "Global.max_side_len": 4096,
}


# Model chữ Hàn viết tay cho truyện tranh: tệp ở commit cố định, kiểm SHA256 trước khi dùng.
KO_HW_COMMIT = "394816989a52e38a34f28e8a760ee8520011856d"
KO_HW_URL = (
    "https://raw.githubusercontent.com/VerifiedIdiot/korean-handwriting-rec/{commit}/model/{name}"
)
KO_HW_FILES = {
    "rec_korean_hw.onnx": "30b50029ba534c22ee34b4a250f7cd79b6a74ff1439e6487835520710fbb314b",
    "ppocrv5_korean_dict.txt": "94fc752de57272187764adaee70f02370ab6567feb9ea8ca0a03270835c707b1",
}
KO_HW_DIR = "korean-handwriting-rec"

# Model chữ Hàn PP-OCRv6 cho game và web, cũng tải ở commit cố định.
KO_V6_COMMIT = "d47e7e9279e7e403b66f61106b2b828e17255b43"
KO_V6_URL = "https://huggingface.co/Beeam9/korean-ppocrv6-small-rec/resolve/{commit}/{name}"
KO_V6_FILES = {
    "model.onnx": "22727987388a77f450b1cef20bea435f427d3aca63ed5b52c9fe2687b077e941",
    "inference.yml": "a494b6cdf5e864473644c54903bc56ceeb197486476230f361393704b5cab635",
}
KO_V6_DIR = "korean-ppocrv6-small-rec"
KO_V6_KEYS = "keys.txt"  # bảng chữ RapidOCR cần, rút ra từ inference.yml lúc cài

# Model chữ Hàn thứ hai, đọc cùng PP-OCRv6 (two_readers.py): bản ONNX của chính PaddlePaddle.
KO_V5_COMMIT = "5c6f574b8e2230adf4287b33e736d71b9fabd28e"
KO_V5_URL = (
    "https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx/resolve/{commit}/{name}"
)
KO_V5_FILES = {
    "inference.onnx": "92f0b7785e64fc9090106a241cf4c1eb97472824558272751b88a2a4476d3a08",
    "inference.yml": "f757fa1c40e99edcf27e9cce879b93eb2a51fa46f5ef39095689b8c37dd75998",
}
KO_V5_DIR = "korean-ppocrv5-mobile-rec"

# Model chữ Nhật trong game và giao diện (github.com/Hon-Lu/OverOCR), bản v1.0.1.
JA_GAME_COMMIT = "d0d7c97943fff80cd538af6d6cba7bf2b2e7728c"
JA_GAME_URL = "https://huggingface.co/hon-lu/OverOCR-JA-PP-OCRv6/resolve/{commit}/{name}"
JA_GAME_FILES = {
    "rec.onnx": "20db6454ef6d89638cf0f8bf581469544e61a0ea9853714b596a88983d217427",
    "dict.txt": "4f0f8971ecb95e3a4d278985d6eaac154413e81fda0b4c941db17389580e9e9b",
}
JA_GAME_DIR = "overocr-ja-ppocrv6"

# Model tải thêm: tên phiên đọc -> (ngôn ngữ, tệp model, bảng chữ)
_EXTRA_FILES = {
    "ko-hw": ("ko", "rec_korean_hw.onnx", "ppocrv5_korean_dict.txt"),
    "ko-v6": ("ko", "model.onnx", KO_V6_KEYS),
    "ko-v5": ("ko", "inference.onnx", KO_V6_KEYS),
    "ja-game": ("ja", "rec.onnx", "dict.txt"),
}
_CHUNK = 1 << 16


def _model_dir(name: str) -> Path:
    from dichtat.config import data_dir

    return data_dir() / "models" / name


def ko_hw_dir() -> Path:
    return _model_dir(KO_HW_DIR)


def ko_hw_ready(folder: Path) -> bool:
    return all((folder / name).is_file() for name in KO_HW_FILES)


def ko_v6_dir() -> Path:
    return _model_dir(KO_V6_DIR)


def ko_v6_ready(folder: Path) -> bool:
    return all((folder / name).is_file() for name in (*KO_V6_FILES, KO_V6_KEYS))


def ko_v5_dir() -> Path:
    return _model_dir(KO_V5_DIR)


def ko_v5_ready(folder: Path) -> bool:
    return all((folder / name).is_file() for name in (*KO_V5_FILES, KO_V6_KEYS))


def ja_game_dir() -> Path:
    return _model_dir(JA_GAME_DIR)


def ja_game_ready(folder: Path) -> bool:
    return all((folder / name).is_file() for name in JA_GAME_FILES)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "DichTat"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, _CHUNK)


def _install(
    target: Path,
    files: dict[str, str],
    url: str,
    label: str,
    fetch: Callable[[str, Path], None],
    finish: Callable[[Path], None] | None = None,
) -> None:
    """Tải các tệp của một model, kiểm mã rồi mới đặt vào `target`. `url` còn chỗ trống {name};
    `finish` làm nốt việc trong thư mục tạm trước khi đặt. Thư mục tạm nằm cạnh `target` (cùng ổ
    với dữ liệu app, không dùng Temp trên ổ C); lỗi thì không để lại gì."""
    target.parent.mkdir(parents=True, exist_ok=True)
    work = target.with_name(target.name + ".tai-ve")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    try:
        for name, digest in files.items():
            fetch(url.format(name=name), work / name)
            if _sha256(work / name) != digest:
                raise OSError(f"Tệp {name} của {label} bị hỏng (sai mã kiểm tra)")
        if finish is not None:
            finish(work)
        shutil.rmtree(target, ignore_errors=True)
        work.rename(target)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def install_ko_hw(target: Path, fetch: Callable[[str, Path], None] = _download) -> None:
    """Tải model chữ Hàn viết tay."""
    url = KO_HW_URL.format(commit=KO_HW_COMMIT, name="{name}")
    _install(target, KO_HW_FILES, url, "model chữ Hàn viết tay", fetch)


def install_ko_v6(target: Path, fetch: Callable[[str, Path], None] = _download) -> None:
    """Tải model chữ Hàn PP-OCRv6 và rút bảng chữ của nó ra tệp riêng cho RapidOCR."""
    url = KO_V6_URL.format(commit=KO_V6_COMMIT, name="{name}")
    _install(target, KO_V6_FILES, url, "model chữ Hàn PP-OCRv6", fetch, _write_v6_keys)


def install_ko_v5(target: Path, fetch: Callable[[str, Path], None] = _download) -> None:
    """Tải model chữ Hàn PP-OCRv5 (đọc cùng PP-OCRv6) và rút bảng chữ của nó."""
    url = KO_V5_URL.format(commit=KO_V5_COMMIT, name="{name}")
    _install(target, KO_V5_FILES, url, "model chữ Hàn PP-OCRv5", fetch, _write_v6_keys)


def install_ja_game(target: Path, fetch: Callable[[str, Path], None] = _download) -> None:
    """Tải model chữ Nhật trong game."""
    url = JA_GAME_URL.format(commit=JA_GAME_COMMIT, name="{name}")
    _install(target, JA_GAME_FILES, url, "model chữ Nhật trong game", fetch)


def _write_v6_keys(folder: Path) -> None:
    import yaml  # có sẵn cùng rapidocr

    config = yaml.safe_load((folder / "inference.yml").read_text(encoding="utf-8"))
    keys = [str(c) for c in config["PostProcess"]["character_dict"]]
    if keys and keys[-1] == " ":  # RapidOCR tự thêm dấu cách vào cuối bảng
        keys.pop()
    (folder / KO_V6_KEYS).write_text("\n".join(keys) + "\n", encoding="utf-8", newline="\n")


class _ExtraModel:
    """Model tải thêm: có rồi thì dùng, chưa có thì tải nền một lần. Trong lúc tải, hoặc khi hỏng,
    phiên đó dùng model thường."""

    def __init__(
        self,
        label: str,
        folder: Callable[[], Path],
        ready: Callable[[Path], bool],
        install: Callable[[Path], None],
    ) -> None:
        self.label = label
        self.folder = folder
        self._ready = ready
        self._install = install
        self._lock = threading.Lock()
        self.state: str | None = None  # None (chưa thử), "loading", "ready", "failed"

    def available(self) -> bool:
        with self._lock:
            if self.state is None:
                if self._ready(self.folder()):
                    self.state = "ready"
                else:
                    self.state = "loading"
                    threading.Thread(
                        target=self._download, name="ocr-model-download", daemon=True
                    ).start()
            return self.state == "ready"

    def installed(self) -> bool:
        """Đã có trên máy (không tải)."""
        return self._ready(self.folder())

    def broken(self, error: Exception) -> None:
        log.warning("Không nạp được %s: %s", self.label, error)
        with self._lock:
            self.state = "failed"

    def _download(self) -> None:
        try:
            self._install(self.folder())
        except Exception as e:  # noqa: BLE001 - mạng, ổ đầy, sai mã: dùng model thường
            log.warning("Không tải được %s (%s), dùng model thường", self.label, e)
            state = "failed"
        else:
            log.info("Đã tải %s vào %s", self.label, self.folder())
            state = "ready"
        with self._lock:
            self.state = state


def is_available() -> bool:
    try:
        import onnxruntime  # noqa: F401
        import rapidocr  # noqa: F401
    except ImportError:
        return False
    return True


def polygon_rect(box: Any) -> Rect:
    """Hộp 4 điểm (có thể hơi nghiêng) -> hình chữ nhật bao, toạ độ nguyên."""
    pts = np.asarray(box, dtype=np.float64).reshape(-1, 2)
    x0, y0 = np.floor(pts.min(axis=0)).astype(int)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    return Rect(x0, y0, max(1, int(x1) - x0), max(1, int(y1) - y0))


# Bước tìm chữ hay bỏ sót nét ngang mảnh ở đầu dòng: 一切 đọc thành 切, 一緒に thành 緒に (120 dòng
# Trung, Nhật bắt đầu bằng 一: mất chữ này ở 52 dòng). Nới hai đầu khung chừng này lần chiều cao
# dòng trước khi đọc. Chỉ cho tiếng Nhật, Trung: tiếng Anh, Hàn không mất chữ kiểu này.
END_MARGIN = 0.35
YI_MARGIN = 0.6  # dòng đọc ra bắt đầu bằng 一: khung che bản gốc nới chừng này cho kín cả chữ
WIDEN_LANGS = frozenset({"ja", "ja-game", "zh", "zh-tw"})


def widen_ends(boxes: Any, width: int, margin: float = END_MARGIN) -> np.ndarray:
    """Nới hai đầu các khung chữ ngang. Bên nào có khung khác nằm sát trên cùng dòng thì giữ
    nguyên bên đó, để không đọc trùng chữ của khung kia. Khung đứng hoặc nghiêng giữ nguyên."""
    out = np.array(boxes, dtype=np.float32)
    if out.ndim != 3 or out.shape[1:] != (4, 2):
        return out
    bounds = [(*b.min(axis=0), *b.max(axis=0)) for b in out]
    for i, (x0, y0, x1, y1) in enumerate(bounds):
        h = y1 - y0
        if x1 - x0 < h or abs(out[i, 0, 1] - out[i, 1, 1]) > 0.2 * h:
            continue
        left, right = max(0.0, x0 - margin * h), min(float(width - 1), x1 + margin * h)
        for j, (a0, b0, a1, b1) in enumerate(bounds):
            if j == i or min(b1, y1) - max(b0, y0) <= 0.3 * min(h, b1 - b0):
                continue
            if a0 < x0 and a1 > x0 - 2 * h:
                left = x0
            if a1 > x1 and a0 < x1 + 2 * h:
                right = x1
        out[i, (0, 3), 0] -= max(0.0, x0 - left)
        out[i, (1, 2), 0] += max(0.0, right - x1)
    return out


def _widen_crops(engine: Any, whole_ends: bool) -> None:
    """Cho RapidOCR cắt ảnh từng dòng theo khung đã nới: kín dấu …… ―― ở hai đầu (line_ends.py),
    và rộng thêm một chút khi `whole_ends`. Khung trả về vẫn là khung gốc."""
    crop = getattr(engine, "crop_text_regions", None)
    if crop is None:  # bản RapidOCR khác không có bước này: đọc như cũ
        return

    def crop_wide(img: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        # RapidOCR 3.10 gọi crop_text_regions(img, boxes). Bản khác gọi kiểu khác thì để nguyên.
        if args:
            boxes = cover_ends(img, args[0])
            if whole_ends:
                boxes = widen_ends(boxes, img.shape[1])
            args = (boxes, *args[1:])
        return crop(img, *args, **kwargs)

    engine.crop_text_regions = crop_wide


_TILE = 32  # bước tìm chữ chỉ nhận ảnh có cạnh là bội số của số này
_SQUASH = 0.02  # lệch tỉ lệ dưới mức này thì không đáng kể


def keep_shape(bgr: np.ndarray) -> np.ndarray:
    """Ảnh đệm thêm bên phải và dưới cho cạnh tròn bội số 32, toạ độ giữ nguyên.

    RapidOCR ép từng cạnh về bội số 32 gần nhất: vùng cao 80 px bị nén còn 64 px, chữ bẹt đi nên
    đọc sai hay mất dòng. Chỗ đệm lặp lại điểm ảnh ở mép, không tạo thành nét mới. Đo 31/12 trong
    máy ảo, năm lượt vùng cắt 1-3 dòng: Nhật, Hàn đúng thêm vài dòng mỗi lượt, Trung không đổi rõ,
    dòng mất hẳn ít đi; ảnh rộng cả khung không đổi. Ý tưởng học từ Hon-Lu/OverTranslate (MIT);
    mã viết riêng."""
    h, w = bgr.shape[:2]
    if max(h, w) > _MAX_SIDE - _TILE:
        return bgr  # ảnh lớn bị thu lại theo cạnh dài, đệm không giúp gì

    def more(side: int) -> int:
        squashed = max(_TILE, round(side / _TILE) * _TILE)
        return -side % _TILE if abs(squashed - side) > _SQUASH * side else 0

    down, right = more(h), more(w)
    if not down and not right:
        return bgr
    return cv2.copyMakeBorder(bgr, 0, down, 0, right, cv2.BORDER_REPLICATE)


def to_bgr(image: np.ndarray) -> np.ndarray:
    """BGRA/BGR/xám -> BGR liên tục trong bộ nhớ (RapidOCR nhận BGR như OpenCV)."""
    if image.ndim == 2:
        return np.ascontiguousarray(np.repeat(image[:, :, None], 3, axis=2))
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError(f"Ảnh không hợp lệ: shape={image.shape}")
    return np.ascontiguousarray(image[:, :, :3])


# Khoảng trắng giữa hai chữ (cột không có nét) từ chừng này lần chiều cao nét chữ của dòng thì coi
# là dấu cách. Thử 24/12 trên chữ Hàn in (một phông, WenQuanYi Zen Hei) cỡ 20-44 px, 10 câu: không
# thêm thì đúng hệt 6/80 dòng; 0,33 -> 72/80 (7 dấu cách thừa), 0,36 -> 76/80 (thừa 2, thiếu 2),
# 0,40 -> 74/80 (thiếu 6); khe giữa chữ lệch ngẫu nhiên tới 0,08, khe giữa từ 0,28-0,45 cỡ chữ.
# Đo 02/01 trên truyện (ba phông, sau khi có _own_row): khe giữa từ hẹp hơn phông kiểu game, 0,30
# trả lại thêm dấu cách mà không thừa dấu nào và 10 câu thử cũ vẫn đúng.
WORD_GAP = 0.30
_NO_SPACE_BEFORE = set(".,!?~…)]}」』:;%")


def _blank_run(cols: np.ndarray) -> int:
    """Số cột trống liền nhau dài nhất."""
    best = run = 0
    for has_ink in cols:
        run = 0 if has_ink else run + 1
        best = max(best, run)
    return best


def _own_row(ink: np.ndarray) -> np.ndarray:
    """Chỉ giữ dải nét của chính dòng này: chữ in sít thì khung dòng lẫn mép dòng trên, dưới, làm
    chiều cao nét tăng và lấp mất khe giữa hai từ."""
    filled = np.flatnonzero(ink.any(axis=1))
    if filled.size == 0:
        return ink
    bands = np.split(filled, np.flatnonzero(np.diff(filled) > 1) + 1)
    main = max(bands, key=lambda b: ink[b].sum())
    if main.size < 0.6 * filled.size:  # nét rời từng mảng nhỏ: không phải dòng bên cạnh
        return ink
    own = np.zeros_like(ink)
    own[main] = ink[main]
    return own


_KO_STOP = re.compile(r"(?<=[가-힣][.!?])(?=[가-힣])")


def space_after_stop(text: str) -> str:
    """ "알았어.하지만" -> "알았어. 하지만": khe sau dấu chấm hẹp nên model hay bỏ dấu cách."""
    return _KO_STOP.sub(" ", text)


def add_word_spaces(text: str, chars: list[tuple[str, Any]], gray: np.ndarray) -> str:
    """Thêm dấu cách vào chỗ khe giữa hai chữ rộng như khe giữa hai từ.

    Model chữ Hàn viết tay gần như không ra dấu cách ("코모나가정말좋았어!"; laptop 24/12: câu
    dính liền nên dịch sai). `chars` là từng chữ (không kể dấu cách) với hộp 4 điểm của nó như
    RapidOCR trả về khi bật return_single_char_box. Đo khe trên chính ảnh (cột không có nét
    chữ), không trên hộp của model (hộp đó chia theo bước 8 px của model). Dấu cách có sẵn được
    giữ. Dòng dọc, dòng không đo được hoặc số chữ không khớp: trả về nguyên văn."""
    plain = [c for c in text if not c.isspace()]
    if len(chars) < 2 or [c for c, _ in chars] != plain:
        return text
    pts = np.asarray([b for _, b in chars], dtype=np.float64).reshape(-1, 2)
    x0, y0 = np.maximum(np.floor(pts.min(axis=0)).astype(int), 0)
    x1, y1 = np.ceil(pts.max(axis=0)).astype(int)
    crop = gray[y0:y1, x0:x1].astype(np.int16)
    if crop.size == 0 or crop.shape[0] > 1.5 * crop.shape[1]:
        return text
    # Màu nền: trung vị viền quanh dòng (nới ra một chút), không phải trung vị trong dòng: chữ đậm
    # có thể phủ quá nửa khung chữ.
    pad = max(2, round(0.2 * crop.shape[0]))
    ya, xa = max(0, y0 - pad), max(0, x0 - pad)
    around = gray[ya : y1 + pad, xa : x1 + pad]
    border = np.concatenate(
        [around[:2].ravel(), around[-2:].ravel(), around[:, :2].ravel(), around[:, -2:].ravel()]
    )
    diff = np.abs(crop - int(np.median(border)))
    ink = diff > max(40, int(0.4 * diff.max()))
    ink = _own_row(ink)
    rows = np.flatnonzero(ink.any(axis=1))
    if rows.size == 0 or rows[-1] - rows[0] + 1 < 6:
        return text
    min_gap = WORD_GAP * (rows[-1] - rows[0] + 1)
    cols = ink.any(axis=0)
    centres = [
        int(np.asarray(b, dtype=np.float64).reshape(-1, 2)[:, 0].mean()) - x0 for _, b in chars
    ]
    out: list[str] = []
    k = 0  # chữ thứ k (không kể dấu cách)
    for ch in text:
        if ch.isspace():
            out.append(ch)
            continue
        if k > 0 and out and not out[-1].isspace() and ch not in _NO_SPACE_BEFORE:
            a, b = sorted((centres[k - 1], centres[k]))
            if b > a and _blank_run(cols[a:b]) >= min_gap:
                out.append(" ")
        out.append(ch)
        k += 1
    return "".join(out)


class RapidOcr:
    name = "rapidocr"
    # Mô hình đọc tốt chữ 14 px: không cần đọc lại ở ảnh phóng 2x (tốn gấp đôi thời gian).
    handles_small_text = True

    def __init__(
        self,
        lang: str | None = "ja",
        min_score: float = 0.5,
        hw_dir: Path | None = None,
        v6_dir: Path | None = None,
        fetch: Callable[[str, Path], None] | None = None,
        ja_dir: Path | None = None,
        v5_dir: Path | None = None,
    ) -> None:
        if not is_available():
            raise RuntimeError(
                "Chưa cài bộ đọc chữ RapidOCR. Trong thư mục app chạy: "
                ".venv\\Scripts\\pip install rapidocr onnxruntime"
            )
        self._default_lang = self._check_lang(lang or "ja")
        self._min_score = min_score
        self._engines: dict[str, Any] = {}
        self._lock = threading.Lock()
        get = fetch or _download
        self._hw = _ExtraModel(
            "model chữ Hàn viết tay",
            lambda: hw_dir or ko_hw_dir(),
            ko_hw_ready,
            lambda folder: install_ko_hw(folder, get),
        )
        self._v6 = _ExtraModel(
            "model chữ Hàn PP-OCRv6",
            lambda: v6_dir or ko_v6_dir(),
            ko_v6_ready,
            lambda folder: install_ko_v6(folder, get),
        )
        self._v5 = _ExtraModel(
            "model chữ Hàn PP-OCRv5",
            lambda: v5_dir or ko_v5_dir(),
            ko_v5_ready,
            lambda folder: install_ko_v5(folder, get),
        )
        self._ja_game = _ExtraModel(
            "model chữ Nhật trong game",
            lambda: ja_dir or ja_game_dir(),
            ja_game_ready,
            lambda folder: install_ja_game(folder, get),
        )
        self._extras = {
            "ko-hw": self._hw,
            "ko-v6": self._v6,
            "ko-v5": self._v5,
            "ja-game": self._ja_game,
        }
        # Tạo sớm để báo lỗi (thiếu mô hình) ngay khi mở.
        better = _BETTER.get(self._default_lang)
        if better is not None and self._extras[better].installed():
            try:
                self._engine(better)
                return
            except RuntimeError as e:
                self._extras[better].broken(e)
        self._engine(self._default_lang)

    @staticmethod
    def _check_lang(lang: str) -> str:
        key = lang.lower()
        if key not in _REC_MODELS:
            raise ValueError(
                f"RapidOCR chưa hỗ trợ ngôn ngữ '{lang}'. Hỗ trợ: {', '.join(SUPPORTED_LANGS)}"
            )
        return key

    def _engine(self, lang: str) -> Any:
        with self._lock:
            eng = self._engines.get(lang)
            if eng is not None:
                return eng
            from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

            extra = self._extras.get(lang)
            base = _EXTRA_FILES[lang][0] if extra else lang
            rec_lang, rec_version, rec_type = _REC_MODELS[base]
            params = {
                "Global.log_level": "warning",
                "Global.use_cls": False,  # chữ game nằm ngang: bỏ bước xoay ảnh cho nhanh
                **_DET_SIZE,
                "Det.lang_type": LangDet.CH,
                "Det.ocr_version": OCRVersion.PPOCRV6,
                "Det.model_type": ModelType.SMALL,
                "Rec.lang_type": LangRec(rec_lang),
                "Rec.ocr_version": OCRVersion(rec_version),
                "Rec.model_type": ModelType(rec_type),
            }
            if extra is not None:
                folder = extra.folder()
                _, model, keys = _EXTRA_FILES[lang]
                params["Rec.model_path"] = str(folder / model)
                params["Rec.rec_keys_path"] = str(folder / keys)
            try:
                eng = RapidOCR(params=params)
            except Exception as e:
                hint = " (lần đầu cần mạng để tải mô hình)" if lang not in BUNDLED_LANGS else ""
                raise RuntimeError(f"Không nạp được mô hình đọc chữ {lang}{hint}: {e}") from e
            if lang != "ko-hw":
                _widen_crops(eng, lang in WIDEN_LANGS)
            if use_char_sense(eng, base) and lang == "ko-v6":
                add_second_reader(eng, self._second_korean, base)
            if extra is not None:  # để xem log biết đang đọc bằng model nào (laptop 24/12)
                log.info("Đã nạp %s: %s", extra.label, folder.name)
            self._engines[lang] = eng
            return eng

    def _second_korean(self) -> Any:
        """Bước nhận chữ của model chữ Hàn thứ hai, None khi chưa tải xong hoặc hỏng."""
        if not self._v5.available():
            return None
        try:
            return self._engine("ko-v5")._load_rec_model()
        except Exception as e:  # noqa: BLE001 - tệp model hỏng, lỗi đủ loại
            self._v5.broken(e)
            return None

    def _read_extra(self, engine: str, image: np.ndarray) -> list[OcrLine] | None:
        """Đọc bằng model tải thêm. None khi chưa có, hoặc hỏng: cả phiên bỏ model đó."""
        extra = self._extras[engine]
        if not extra.available():
            return None
        try:
            return self._read(image, engine, _EXTRA_FILES[engine][0])
        except Exception as e:  # noqa: BLE001 - RapidOCR nạp tệp model lúc đọc, lỗi đủ loại
            extra.broken(e)
            return None

    def recognize_comic(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        """Đọc chữ trong bong bóng truyện tranh. Tiếng Hàn: model học thêm chữ viết tay nếu đã
        có (chữ in nhỏ kiểu game thì model này kém hơn, nên chỉ dùng ở đây)."""
        code = self._check_lang(lang) if lang else self._default_lang
        if code == "ko":
            lines = self._read_extra("ko-hw", image)
            if lines is not None:
                return lines
        return self.recognize(image, code)

    def recognize(self, image: np.ndarray, lang: str | None = None) -> list[OcrLine]:
        code = self._check_lang(lang) if lang else self._default_lang
        if code in _BETTER:
            lines = self._read_extra(_BETTER[code], image)
            if lines is not None:
                return lines
        return self._read(image, code, code)

    def line_crops(self, image: np.ndarray, limit: int) -> list[np.ndarray]:
        """Ảnh cắt của tối đa `limit` dòng chữ to nhất trong ảnh (chữ dọc đã xoay ngang)."""
        if image.size == 0:
            return []
        eng = self._engine(self._default_lang)
        img, record = eng.preprocess_img(to_bgr(image))
        try:
            crops, _ = eng.detect_and_crop(img, record)
        except Exception as e:  # noqa: BLE001 - RapidOCR báo lỗi khi ảnh không có chữ
            log.debug("Không thấy dòng chữ nào: %s", e)
            return []
        return sorted(crops, key=lambda c: c.shape[0] * c.shape[1], reverse=True)[:limit]

    def read_crops(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        """Đọc các dòng đã cắt: (chữ, độ chắc) theo đúng thứ tự, kể cả dòng đọc không chắc. Dùng
        để nhận ra tiếng trên màn hình (spotter.py): các ngưỡng ở đó đo bằng mô hình thường, nên
        tiếng Nhật vẫn đọc bằng mô hình thường, và không chọn lại chữ theo câu (char_sense.py)."""
        if not crops:
            return []
        code = self._default_lang
        if code == "ko" and self._v6.available():
            code = "ko-v6"
        with plain_reading():
            result = self._engine(code).recognize_txt(crops)
        return [(str(t), float(s)) for t, s in zip(result.txts, result.scores, strict=True)]

    def _read(self, image: np.ndarray, engine: str, code: str) -> list[OcrLine]:
        if image.size == 0:
            return []
        bgr = soften_pixels(to_bgr(image))
        hw = engine == "ko-hw"
        if hw:  # cần hộp từng chữ để thêm lại dấu cách (add_word_spaces)
            result = self._engine(engine)(bgr, return_word_box=True, return_single_char_box=True)
        else:
            result = self._engine(engine)(keep_shape(bgr))
        boxes = getattr(result, "boxes", None)
        txts = getattr(result, "txts", None) or ()
        scores = getattr(result, "scores", None) or ()
        if boxes is None or not len(txts):
            return []
        words = getattr(result, "word_results", None) or () if hw else ()
        gray = bgr.mean(axis=2).astype(np.uint8) if words else None
        if not hw:  # khung không lấn ra phần đệm của keep_shape
            limit = np.array([bgr.shape[1], bgr.shape[0]], dtype=np.float32)
            boxes = cover_ends(bgr, np.minimum(np.asarray(boxes, dtype=np.float32), limit))
        wide = widen_ends(boxes, bgr.shape[1], YI_MARGIN) if engine in WIDEN_LANGS else boxes
        if code in DASHES:
            txts = self._with_dashes(bgr, boxes, txts, scores, engine, DASHES[code])
        lines: list[OcrLine] = []
        for i, (box, text, score) in enumerate(zip(boxes, txts, scores, strict=False)):
            text = str(text)
            if gray is not None and i < len(words) and words[i]:
                chars = [(str(w[0]), w[2]) for w in words[i] if len(w) >= 3]
                text = add_word_spaces(text, chars, gray)
            text = clean_cjk_spaces(text).strip()
            if code == "ja":
                text = fix_look_alikes(text)
            elif code == "ko":
                text = space_after_stop(text)
            if not text or float(score) < self._min_score:
                continue
            if engine in WIDEN_LANGS and text[0] == "一":
                # Chữ 一 thường nằm ngoài khung gốc: khung phải che cả nó. Chỉ nới bên trái.
                box = np.array([wide[i][0], box[1], box[2], wide[i][3]])
            # Một chữ lẻ thường là vạch xéo của hình nền đọc thành "1", "一": góc của nó vô nghĩa.
            tilt = box_tilt(box) if sum(c.isalnum() for c in text) > 1 else None
            lines.append(OcrLine(text, polygon_rect(box), float(score), code, tilt))
        # Thứ tự đọc: trên xuống, trái sang
        lines.sort(key=lambda ln: (ln.rect.y, ln.rect.x))
        return lines

    def _with_dashes(  # noqa: ANN202
        self,
        bgr: np.ndarray,
        boxes,
        txts,
        scores,
        engine: str,
        dash: str,  # noqa: ANN001
    ) -> list[str]:
        """Chữ từng dòng, có lại dấu —— mà mô hình bỏ sót (inner_dash.py)."""

        def read(crops: list[np.ndarray]) -> list[str]:
            result = self._engine(engine).recognize_txt(crops)
            return [clean_cjk_spaces(str(t)) for t in result.txts or ()]

        out = [
            restore_dashes(bgr, box, clean_cjk_spaces(str(text)).strip(), dash, read)
            if float(score) >= self._min_score
            else ""
            for box, text, score in zip(boxes, txts, scores, strict=False)
        ]
        dashes_between(bgr, list(boxes)[: len(out)], out, dash)
        return out

    def close(self) -> None:
        with self._lock:
            self._engines.clear()
