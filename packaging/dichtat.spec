# -*- mode: python ; coding: utf-8 -*-
"""Đóng gói Dịch Tất bằng PyInstaller (chạy trên Windows, xem tools/build_windows.ps1).

Ra thư mục dist/DichTat/ gồm:
- DichTat.exe: app, không có cửa sổ dòng lệnh.
- DichTat-kiemtra.exe: cùng app nhưng có cửa sổ dòng lệnh, để chạy --self-test, --e2e, --version.
Hai file dùng chung thư viện trong _internal/ nên không tốn thêm dung lượng.
"""

from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

ROOT = Path(SPECPATH).parent  # noqa: F821 - SPECPATH do PyInstaller đặt
SRC = ROOT / "src"

datas = []
binaries = []
hiddenimports = collect_submodules("dichtat")

# RapidOCR: model .onnx có sẵn và file cấu hình yaml nằm trong gói.
datas += collect_data_files("rapidocr")
hiddenimports += collect_submodules("rapidocr", filter=lambda m: "inference_engine" not in m)
hiddenimports += collect_submodules("rapidocr.inference_engine.onnxruntime")
hiddenimports += ["rapidocr.inference_engine.base"]

# Dịch giọng nói: faster-whisper (model Silero VAD .onnx đi kèm gói), CTranslate2 (DLL chạy
# Whisper), PyAudioWPatch (thu tiếng loa). Model Whisper không đóng gói: tải khi bật lần đầu.
datas += collect_data_files("faster_whisper")
# Bảng chữ phồn thể sang giản thể cho bản nháp tiếng Trung (HachimiMT), đọc cạnh hachimi_mt.py.
datas += [
    (str(SRC / "dichtat/engines/translate" / name), "dichtat/engines/translate")
    for name in (
        "phon_gian.txt",
        "idioms_en.txt",
        "idioms_cjk.txt",
        "phrases.txt",
        "ten_rieng_en.txt",
        "ten_rieng_en.NGUON.txt",
    )
]
# Mạng nhận chữ có chân hay không chân, đọc cạnh serif.py; tệp NGUON ghi nguồn phông đã luyện.
datas += [
    (str(SRC / "dichtat/render/serif.onnx"), "dichtat/render"),
    (str(SRC / "dichtat/render/serif.NGUON.txt"), "dichtat/render"),
]
# Danh sách từ ghép tiếng Việt để xuống dòng không cắt đôi từ, đọc cạnh tidy_wrap.py.
datas += [
    (str(SRC / "dichtat/render/tu_ghep.txt.gz"), "dichtat/render"),
    (str(SRC / "dichtat/render/tu_ghep.NGUON.txt"), "dichtat/render"),
]
# Bảng đếm cụm chữ Hàn, Nhật, Trung, đọc cạnh char_sense.py; tệp NGUON ghi nguồn.
datas += [
    (str(SRC / f"dichtat/engines/ocr/{name}"), "dichtat/engines/ocr")
    for name in ("cum_chu_ko.npz", "cum_chu_ja.npz", "cum_chu_zh.npz", "cum_chu.NGUON.txt")
]
# TinyASR đọc lại câu tiếng Hàn, nạp cạnh tinyasr.py; tệp NGUON ghi nguồn và cách dựng.
binaries += [(str(SRC / "dichtat/engines/stt/tinyasr.dll"), "dichtat/engines/stt")]
datas += [(str(SRC / "dichtat/engines/stt/tinyasr.NGUON.txt"), "dichtat/engines/stt")]
# Bảng cách đọc tên người Nhật, đọc cạnh names_ja.py; tệp NGUON giữ thông báo bản quyền.
datas += [
    (str(SRC / "dichtat/context/ten_nhat.tsv.gz"), "dichtat/context"),
    (str(SRC / "dichtat/context/ten_nhat.NGUON.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/tu_han.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/tu_han.NGUON.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/tu_thuong_en.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/tu_thuong_en.NGUON.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/tu_thuong_ja.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/tu_thuong_zh.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/am_han.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/tu_thuong_cjk.NGUON.txt"), "dichtat/context"),
    (str(SRC / "dichtat/context/am_han.NGUON.txt"), "dichtat/context"),
]

# Windows OCR (winrt), chụp cửa sổ (windows_capture), thu tiếng loa (pyaudiowpatch),
# CTranslate2: có thư viện gốc .pyd/.dll.
# comtypes: đọc chữ Live Captions qua UI Automation (module comtypes.gen sinh lúc chạy).
# sentencepiece: tách từ cho bản dịch nháp khi đọc web (model dịch Firefox).
for pkg in ("winrt", "windows_capture", "pyaudiowpatch", "ctranslate2", "comtypes", "sentencepiece"):
    try:
        d, b, h = collect_all(pkg)
    except Exception as e:  # noqa: BLE001 - gói chưa cài: báo rồi bỏ qua
        print(f"[dichtat.spec] bỏ qua {pkg}: {e}")
        continue
    datas += d
    binaries += b
    hiddenimports += h

# Thư viện Qt không dùng tới: bỏ để bộ cài nhỏ hơn.
EXCLUDES = [
    "tkinter",
    "matplotlib",
    "IPython",
    "pytest",
    "torch",
    "paddle",
    "openvino",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtQuick",
    "PySide6.QtQuick3D",
    "PySide6.QtQml",
    "PySide6.QtMultimedia",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "PySide6.QtPdf",
    "PySide6.QtDesigner",
]

a = Analysis(  # noqa: F821
    [str(ROOT / "packaging" / "launch.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

ICON = str(ROOT / "packaging" / "dichtat.ico")
common = dict(exclude_binaries=True, debug=False, strip=False, upx=False, icon=ICON)

app_exe = EXE(pyz, a.scripts, [], name="DichTat", console=False, **common)  # noqa: F821
check_exe = EXE(pyz, a.scripts, [], name="DichTat-kiemtra", console=True, **common)  # noqa: F821

coll = COLLECT(  # noqa: F821
    app_exe,
    check_exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="DichTat",
)
