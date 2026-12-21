# Dịch Tất - Sprint 0

Khung code và công cụ đo của sprint 0 (S0) theo kế hoạch.
Mục tiêu S0 là qua cổng G0: dịch được 1 hộp thoại dưới 2 giây, và overlay không bị chụp lại.

## Trạng thái kiểm thử

| Phần | File | Đã kiểm thử |
| --- | --- | --- |
| Gom dòng OCR thành khối | `core/grouping.py` | Có, unit test (Linux) |
| Theo dõi vùng chữ, version, stale guard | `core/tracker.py` | Có, unit test |
| Phát hiện vùng thay đổi | `core/frame_diff.py` | Có, unit test |
| Cache dịch, bản sửa, lịch sử (SQLite) | `storage/db.py`, `core/service.py` | Có, unit test |
| Pipeline quét liên tục | `core/pipeline.py` | Có, với OCR giả và dịch giả |
| Prompt + dịch bằng Claude | `engines/translate/claude.py` | Có với client giả. **Chưa gọi API thật (máy chưa có API key)** |
| Overlay PySide6 | `render/overlay.py` | Windows 11: không bị chụp lại (đạt). Chưa thử click xuyên qua, 2 màn khác scale |
| Windows OCR | `engines/ocr/windows_ocr.py` | Windows 11, tiếng Anh: 63 ms/ảnh. Chưa đo độ chính xác |
| Chụp cửa sổ WGC, mss | `engines/capture/` | Windows 11: WGC 16,5 ms, mss 20,6 ms, đa màn hình đúng |
| Win32 (DPI, liệt kê cửa sổ, loại khỏi ảnh chụp) | `platform/win32.py` | Windows 11: chạy đúng |
| Game Translator bản thử | `app/game_demo.py` | **Chưa chạy trên Windows** |

Kết quả gần nhất: 55 test đạt trên Linux (Python 3.13) và trên laptop Windows 11 (Python 3.12.10).

## Cài đặt trên Windows

Yêu cầu: Windows 10 bản 2004 trở lên hoặc Windows 11, Python 3.12 64-bit.

```powershell
cd M:\dowlCOC\dich-tat   # nơi đã clone repo
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[windows,dev]"
pytest
```

Gói OCR tiếng Nhật, Trung, Hàn (chạy PowerShell quyền Administrator, chỉ cài thứ cần):

```powershell
Add-WindowsCapability -Online -Name "Language.OCR~~~ja~0.0.1.0"
Add-WindowsCapability -Online -Name "Language.OCR~~~zh-Hans-CN~0.0.1.0"
Add-WindowsCapability -Online -Name "Language.OCR~~~ko~0.0.1.0"
```

API key Claude: tự nhập một lần trong PowerShell của mình, key không hiện khi gõ
và được lưu ở `%USERPROFILE%\.dichtat\anthropic_api_key`, ngoài repo.

```powershell
python tools/set_api_key.py           # nhập hoặc thay key
python tools/set_api_key.py --check   # kiểm tra đã có key, chỉ hiện vài ký tự đầu/cuối
```

App tìm key theo thứ tự: biến `DICHTAT_ANTHROPIC_API_KEY`, tệp trên, rồi mặc định của
SDK (`ANTHROPIC_API_KEY`). Không nên đặt `ANTHROPIC_API_KEY` toàn máy vì Claude Code
trên cùng máy cũng đọc biến đó và có thể tính phí vào key.

## Chạy các bài đo S0

Chạy lần lượt, gửi lại toàn bộ chữ in ra màn hình và thư mục `reports/`.

| Bước | Lệnh | Đạt khi |
| --- | --- | --- |
| SP-02 chụp cửa sổ | `python tools/spike_capture.py` rồi `python tools/spike_capture.py --pick <số>` | Ảnh `reports/capture_wgc.png` đúng cửa sổ, không đen |
| SP-03 OCR | `python tools/spike_ocr.py samples/ocr/en --lang en` | In ra độ trễ p50, p90 và CER |
| SP-04 overlay | `python tools/spike_overlay.py` | In "ĐẠT"; click xuyên qua dòng chữ vẫn trúng cửa sổ bên dưới |
| SP-05 dịch | `python tools/spike_translate.py --batch 10` | 20 câu có bản dịch, thuật ngữ đúng từ điển |
| G0 thử trọn luồng | `python -m dichtat.app.game_demo --list` rồi `--pick <số> --translator mock` | Chữ `[vi] ...` hiện đúng chỗ chữ gốc |

Với SP-03, cần tự chuẩn bị ảnh: chụp 10 ảnh màn hình game cho mỗi ngôn ngữ, bỏ vào `samples/ocr/<ngôn ngữ>/`. Ảnh nào có thêm file `.txt` cùng tên (gõ lại đúng chữ trong ảnh) thì được tính độ chính xác.

Chạy game thật với Claude:

```powershell
python -m dichtat.app.game_demo --pick 3 --lang en --translator claude --hint "game nhập vai giả tưởng"
```

Dừng bằng Ctrl+C.

## Cấu trúc

```text
src/dichtat/
  core/        models, grouping, tracker, frame_diff, pipeline, service, metrics
  context/     chuẩn hóa văn bản, khóa cache, prompt
  engines/     capture (wgc, mss), ocr (windows), translate (claude, mock)
  render/      overlay, toạ độ DPI, màu nền
  storage/     SQLite
  platform/    Win32 qua ctypes
  app/         game_demo (Game Translator bản thử)
tools/         script đo S0
samples/       câu thoại mẫu, thư mục ảnh OCR
tests/         unit test
```

Dữ liệu (cache, lịch sử) lưu tại `%USERPROFILE%\.dichtat\dichtat.sqlite3`.
