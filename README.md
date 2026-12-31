# Dịch Tất

App Windows đọc chữ trên màn hình (OCR) và dịch sang tiếng Việt.

## Bản chạy thử hiện tại: chọn vùng, đọc chữ, dịch

Bấm đúp `Mo Dich Tat.bat`, hoặc chạy `python -m dichtat.app.snip_app`.

| Phím tắt | Việc |
| --- | --- |
| Ctrl+Alt+D | Chọn vùng mới: màn hình đứng hình, kéo chuột quanh chữ. Esc hoặc chuột phải để huỷ |
| Ctrl+Alt+R | Đọc lại vùng gần nhất (khi câu thoại trong game đổi) |
| Ctrl+Alt+H | Ẩn/hiện bản dịch đè lên chữ |
| Ctrl+Alt+W | Bật/tắt tự đọc lại: chữ trong vùng đổi là tự đọc và dịch lại |
| Ctrl+Alt+G | Bật/tắt dịch cả cửa sổ game: bấm khi đang ở trong game, không cần khoanh vùng |
| Ctrl+Alt+V | Bật/tắt dịch giọng nói: nghe tiếng game/video đang phát trên máy, hiện phụ đề tiếng Việt ở dưới màn hình |

Bản dịch được vẽ đè đúng chỗ chữ gốc, nền lấy theo màu quanh chữ. Lớp phủ không chặn chuột
và không lọt vào ảnh chụp, nên game vẫn bấm được và app không đọc lại chữ của chính nó.
Muốn xem chữ gốc, sao chép hoặc sửa trước khi dịch: bật "Hiện cửa sổ kết quả" ở cửa sổ chính.

Bộ dịch:

- **Gemini (miễn phí)**: cần key miễn phí từ Google AI Studio, bấm "Nhập key Gemini..." trong
  cửa sổ chính. Bậc miễn phí có giới hạn số lần gọi, và Google được dùng nội dung gửi lên để
  cải thiện sản phẩm. Kiểm tra key và chọn model: `python tools/check_gemini.py`.
  Cùng chữ cần dịch, app gửi kèm vài câu vừa dịch (để giữ xưng hô) và, khi hồ sơ game chưa có
  mô tả, tên cửa sổ đang dịch (tên game, tên video). Tắt phần tên cửa sổ trong Cài đặt > Dịch.
- **Giả lập**: chỉ thêm `[vi]`, để thử luồng không cần mạng.

Dịch giọng nói (Ctrl+Alt+V): app nghe tiếng đang phát ra loa/tai nghe (không dùng micro),
cắt thành từng câu, chuyển thành chữ bằng Whisper chạy ngay trên máy (miễn phí, âm thanh không
gửi đi đâu), rồi dịch như chữ trên màn hình và hiện phụ đề ở giữa phía dưới cửa sổ game. Lần đầu
bật sẽ tải model Whisper về `%USERPROFILE%\.dichtat\models` (mặc định "small", khoảng 480 MB).
Đổi model, ngôn ngữ nói, cỡ chữ phụ đề trong Cài đặt. Thử nhanh: `--voice-test` (Windows tự đọc
câu mẫu tiếng Anh qua loa, app nghe và dịch).

Cách nghe (Cài đặt > Giọng nói): **Whisper** chạy trên máy như trên, hoặc **Live Captions của
Windows 11** (Win+Ctrl+L): Windows tự nhận giọng trên máy (Anh, Nhật, Hàn, Trung...), app đọc chữ
của nó để dịch, gần như không tốn CPU và không phải tải model. Lần đầu cần mở Live Captions một lần
để đồng ý và tải gói ngôn ngữ. Câu thoại được dịch kèm vài câu trước đó để giữ xưng hô.

Dịch chữ được chép (Ctrl+Alt+C): câu nào được chép vào clipboard thì dịch và hiện phụ đề, dùng
chung khung phụ đề với dịch giọng nói (bật cái này thì cái kia tắt). Hợp nhất với visual novel và
game nhiều chữ khi dùng kèm công cụ móc chữ: công cụ đọc thẳng câu thoại trong game nên chữ đúng
100%, không phụ thuộc OCR. Với [Textractor](https://github.com/Artikash/Textractor): mở bản x86
hoặc x64 đúng với game, gắn vào tiến trình game, chọn dòng chữ đang chạy theo lời thoại, bật tiện
ích "Copy to Clipboard" (có sẵn trong danh sách Extensions). Công cụ khác có tùy chọn tự chép câu
vào clipboard cũng dùng được, hoặc tự bôi đen rồi Ctrl+C. App tự gỡ lỗi chữ hay gặp khi móc chữ
(mỗi ký tự lặp vài lần, cả câu lặp hai lần, câu bị ngắt dòng), bỏ qua chữ do chính app chép và
đoạn dài quá 500 ký tự. Thử nhanh: `--clip-test`.

Hiển thị (Cài đặt > Hiển thị): nền bản dịch "hoà theo ảnh gốc" (dựng lại nền dưới chữ, khung thoại
chuyển màu trông như chữ in sẵn) hoặc màu trơn; chọn phông có đủ dấu tiếng Việt, in đậm; kiểu song
ngữ và phụ đề có thể dùng chữ viền không nền; phụ đề đặt trên hoặc dưới màn hình. Chữ tự co cho
vừa khung nhưng không nhỏ hơn "Cỡ chữ tối thiểu" (mặc định 12 px; dưới mức này chữ hai dấu như Ỗ, Ẫ,
Ữ dính dấu ở mọi phông, Tahoma đọc rõ nhất ở cỡ nhỏ); câu dài hơn khung thì khung nới ra.

Lịch sử dịch (nút ở cửa sổ chính hoặc khay): tìm câu đã dịch, sao chép, bấm đúp để sửa bản dịch.
Bản sửa được dùng cho đúng câu đó trong cùng hồ sơ game ở các lần sau.

Câu đã dịch được lưu trong `%USERPROFILE%\.dichtat\dichtat.sqlite3`; gặp lại câu cũ thì lấy từ
bộ nhớ, không gọi API.

Giữ mọi dữ liệu của app ở ổ khác (cài đặt, key, bộ nhớ dịch, lịch sử, hồ sơ game, nhật ký, model
Whisper): đặt biến môi trường `DICHTAT_HOME`, ví dụ `setx DICHTAT_HOME M:\dowlCOC\DichTat-data`,
chép thư mục `.dichtat` cũ sang đó rồi mở lại app. Bộ cài cho chọn thư mục cài (lần cài đầu) hoặc
`DichTat-Setup.exe /DIR="M:\dowlCOC\DichTat"`.

- Game phải chạy ở chế độ cửa sổ hoặc cửa sổ không viền; toàn màn hình độc quyền sẽ che màn chọn.
- Đổi phím tắt, ngôn ngữ, model: sửa `%USERPROFILE%\.dichtat\settings.json` rồi mở lại app.
- Nhật ký lỗi: `%USERPROFILE%\.dichtat\dichtat.log`. Các lệnh `--*-test` ghi riêng ra
  `dichtat-test.log` cùng thư mục.
- Tự kiểm tra: `python -m dichtat.app.snip_app --self-test` (không cần thao tác tay) và
  `--e2e` (giả lập phím tắt và kéo chuột trên chữ mẫu, không chạm chuột trong lúc chạy).

## Trạng thái kiểm thử

| Phần | File | Đã kiểm thử |
| --- | --- | --- |
| Gom dòng OCR thành khối | `core/grouping.py` | Có, unit test (Linux) |
| Theo dõi vùng chữ, version, stale guard | `core/tracker.py` | Có, unit test |
| Phát hiện vùng thay đổi | `core/frame_diff.py` | Có, unit test |
| Cache dịch, bản sửa, lịch sử (SQLite) | `storage/db.py`, `core/service.py` | Có, unit test |
| Pipeline quét liên tục | `core/pipeline.py` | Có, với OCR giả và dịch giả |
| Prompt + dịch bằng Claude | `engines/translate/claude.py` | Có với client giả. **Chưa gọi API thật (máy chưa có API key)** |
| Overlay PySide6 | `render/overlay.py` | Windows 11: không bị chụp lại, bấm chuột xuyên qua trúng cửa sổ bên dưới (đạt). Chưa thử 2 màn khác scale |
| Windows OCR | `engines/ocr/windows_ocr.py` | Windows 11, tiếng Anh: 63 ms/ảnh. Chưa đo độ chính xác |
| Chụp cửa sổ WGC, mss | `engines/capture/` | Windows 11: WGC 16,5 ms, mss 20,6 ms, đa màn hình đúng |
| Win32 (DPI, liệt kê cửa sổ, loại khỏi ảnh chụp) | `platform/win32.py` | Windows 11: chạy đúng |
| Game Translator bản thử đầu tiên | `app/game_demo.py` | Đã thay bằng chế độ dịch cả cửa sổ (`app/window_mode.py`), giữ lại để tham khảo |
| Chọn vùng, phím tắt, cửa sổ kết quả (S1) | `app/snip_app.py`, `render/selector.py`, `platform/hotkey.py` | Windows 11: --self-test và --e2e đạt, đọc đúng 100% chữ mẫu trên 2 màn hình (1 màn 125%) |
| Bản dịch đè lên chữ, tự đọc lại khi chữ đổi | `app/overlay_items.py`, `app/snip_app.py` | Windows 11: --e2e đạt (đè đúng chữ mẫu, đổi chữ là đọc lại) |
| Dịch cả cửa sổ game (tự quét, giãn nhịp gọi Gemini, lùi lại khi 429) | `app/window_mode.py` | Windows 11: --e2e đạt trên cửa sổ game mẫu; 503 chuyển sang model dự phòng đạt |
| Đọc chữ Nhật, Trung, Hàn bằng RapidOCR (không cần admin) | `engines/ocr/rapid_ocr.py` | Windows 11: --self-test đạt cả 4 thứ tiếng, Wikipedia ja/zh đọc gần như từng ký tự |
| Dịch trên máy bằng Ollama, tự dùng khi Gemini hết lượt/bận/mất mạng | `engines/translate/ollama.py`, `tools/check_ollama.py` | Windows 11 + RTX 3050 4 GB: gemma4:e2b 0,9-1,7 s/lượt, chuyển dự phòng đạt. Lần đầu nạp model 14-20 s |
| Cửa sổ Cài đặt (áp dụng ngay), biểu tượng ở khay hệ thống | `app/settings_dialog.py`, `app/tray.py` | Windows 11: thử tay đạt (lưu là áp dụng, đổi phím tắt, thu xuống khay, thoát ở khay) |
| Hồ sơ theo từng game: từ điển, tên riêng, xưng hô, tự chọn theo file .exe | `context/profiles.py`, `app/profile_dialog.py` | Windows 11: nhận đúng game (cả app Microsoft Store), Gemini dùng đúng từ điển, tên riêng, xưng hô |
| Bộ cài Windows (PyInstaller + Inno Setup), chỉ mở một bản | `packaging/`, `tools/build_windows.ps1`, `app/single_instance.py` | Windows 11: dựng 4,8 phút, bộ cài 195 MB (có dịch giọng nói); cài không cần admin, mở lần hai không ra bản thứ hai, gỡ cài giữ dữ liệu; bản đóng gói --self-test, --e2e, --voice-test đạt |
| Dịch giọng nói thành phụ đề (thu tiếng loa, Silero VAD cắt câu, Whisper trên máy, lọc câu bịa) | `app/voice_mode.py`, `engines/audio/`, `engines/stt/`, `render/subtitle.py` | Windows 11 (i5-11300H, CPU): `--voice-test` đạt cả bản dev và bản đóng gói, nghe đúng 100% từ câu mẫu tiếng Anh, Whisper small 1,6-1,7 s mỗi câu, câu đầu hiện sau ~5,7 s. Chưa thử trong game thật và tiếng Nhật/Trung/Hàn (máy chỉ có giọng đọc tiếng Anh) |
| Dịch chữ được chép (clipboard, công cụ móc chữ) | `app/clipboard_mode.py`, `app/voice_mode.py` (nguồn chữ) | Windows 11: `--clip-test` đạt cả bản dev và bản đóng gói (bỏ qua chữ app tự chép, làm sạch câu lặp ký tự, dịch Anh/Nhật đúng, trả lại clipboard cũ). Chưa thử với Textractor trong game thật |
| Dịch Gemini, lưu câu đã dịch | `engines/translate/gemini.py`, `app/ocr_worker.py` | Windows 11, key miễn phí, gemini-3.5-flash-lite: 3 câu trong 1,1-1,4 s; đọc lại lấy từ bộ nhớ |
| Model chính hết lượt ngày thì dùng model Gemini dự phòng (hạn mức riêng), mỗi giờ thử lại | `engines/translate/gemini.py` | Windows 11: thử thật lúc gemini-3.5-flash-lite hết lượt, chuyển sang gemini-3.1-flash-lite và dịch đúng |
| Chữ bản dịch: không viền màu ClearType, không mất dấu, cỡ tối thiểu, nhãn ngắn nới sang phải | `render/text_style.py`, `render/overlay.py` | Windows 11: `--render-test` đạt (61 phông đủ chữ Việt, viền màu 0/255, menu 64x22 gọn một dòng cỡ 13 px) |
| Ngữ cảnh gửi kèm: câu trước, tiêu đề cửa sổ, tên người nói, thành ngữ, thuật ngữ kiếm hiệp | `context/prompt.py`, `context/idioms.py`, `context/terms.py` | Windows 11, `tools/eval_translation.py`: Gemini 174/174 (3 lần), gemma4:e2b 60/63 |

Kết quả gần nhất: 350 test đạt trên Linux (Python 3.13). Laptop Windows 11 (Python 3.12.10) đạt 349 test + 1 bỏ qua ở commit 7ddca2a; bản đóng gói --self-test, --render-test, --e2e đạt.

Dịch cả cửa sổ và giới hạn miễn phí của Gemini: Google không công bố con số cố định, xem
giới hạn của key ở trang Rate limit trong AI Studio. App gọi tối đa 1 lượt mỗi 4 giây
(`window_min_call_ms` trong settings.json), gom mọi đoạn mới vào một lượt, câu đã dịch lấy
từ bộ nhớ không tốn lượt. Máy chủ báo 429 thì đợi đúng số giây được đề nghị. Hạn mức ngày
tính riêng từng model: model chính hết lượt thì app dùng model dự phòng (`gemini_fallback_model`,
mặc định gemini-3.1-flash-lite) và cứ mỗi giờ thử lại model chính; cả hai hết lượt thì dùng
model trên máy (nếu bật) hoặc ngừng gọi, câu đã dịch vẫn hiện.

## Bộ cài cho người dùng

Bộ cài `DichTat-Setup-<phiên bản>.exe` cài cho riêng tài khoản đang dùng, không cần quyền
admin, vào `%LOCALAPPDATA%\Programs\DichTat`. Có lối tắt ở menu Start, tuỳ chọn lối tắt
ngoài màn hình nền và tự mở cùng Windows (mở thẳng xuống khay). Gỡ cài trong Settings >
Apps; key, cài đặt, hồ sơ game và bộ nhớ bản dịch ở `%USERPROFILE%\.dichtat` được giữ lại.
Bộ dịch trên máy (Ollama) không nằm trong bộ cài, cài riêng nếu cần.

Tự kiểm tra bản đã cài: `"%LOCALAPPDATA%\Programs\DichTat\DichTat-kiemtra.exe" --self-test`.

Dựng bộ cài (trên Windows, trong thư mục repo, cần `.venv` như mục dưới và Inno Setup):

```powershell
winget install --id JRSoftware.InnoSetup -e --scope user   # một lần
powershell -ExecutionPolicy Bypass -File tools\build_windows.ps1
```

Kết quả ở `dist\`. Đổi phiên bản: sửa `src/dichtat/version.py` và `pyproject.toml`.

## Cài đặt trên Windows (để phát triển)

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

## Mã nguồn mở tham khảo

Chỉ lấy ý tưởng và cách làm từ dự án có giấy phép cho phép dùng lại; code trong repo này viết lại
bằng Python. Không lấy code từ dự án GPL (LunaTranslator, RSTGameTranslation...).

| Dự án | Giấy phép | Dùng vào |
| --- | --- | --- |
| [MORT](https://github.com/kmonkeyhead/MORT) | MIT | Ý tưởng nền "phục hồi" dưới chữ: `render/style.py` (`background_patch`) |
| [cs2-chat-translator](https://github.com/tibrusjer/cs2-chat-translator) (tibrusjer) | MIT | Cách xử lý tiếng lóng trong chat game, vài mục tiếng Trung, `context/chat_slang.py`; mã và bảng viết riêng |
| [LiveCaptions-Translator](https://github.com/SakiRinn/LiveCaptions-Translator) | Apache-2.0 | Cách đọc cửa sổ Live Captions (tên lớp, AutomationId, ẩn cửa sổ), cách tách câu: `engines/stt/live_captions.py` |
| [whisper_streaming](https://github.com/ufal/whisper_streaming) | MIT | Tham khảo cho hướng phụ đề hiện dần từng chữ (chưa làm) |
| [Textractor](https://github.com/Artikash/Textractor) | GPL-3.0 | Chỉ tham khảo ý tưởng (không lấy code): tiện ích "Copy to Clipboard" để nối với app, cách gỡ ký tự/câu lặp trong `app/clipboard_mode.py` |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper), Silero VAD | MIT | Thư viện dùng trực tiếp |
| [Firefox Translations](https://github.com/mozilla/translations) (model Anh sang Việt, Trung/Nhật/Hàn sang Anh của Mozilla) | MPL-2.0 | Bản dịch nháp tức thì khi đọc web `engines/translate/firefox_mt.py`; model tải về lần đầu dùng (Anh-Việt ~32 MB, mỗi model xx-Anh ~44 MB) |
| [MTranServer](https://github.com/xxnuo/MTranServer) | Apache-2.0 | Cách đọc tệp model Marian và thứ tự phép tính (src/converter/release.ts, graph.ts), viết lại bằng numpy trong `firefox_mt.py` |
| [OverTranslate](https://github.com/Hon-Lu/OverTranslate) (Hon-Lu) | MIT | Ý tưởng đo độ giãn dòng của chính trang để gom dòng khi đọc web `core/page_layout.py`; ý nới khung dòng chữ cho kín …… và ―― ở hai đầu `engines/ocr/line_ends.py`; ý đệm ảnh nhỏ trước khi tìm chữ `engines/ocr/rapid_ocr.py`; cách tìm lại dấu —— giữa dòng `engines/ocr/inner_dash.py`; cách nhận furigana chữ ngang `core/furigana.py`; mã viết lại, không chép |
| [Hachimi2-30-QT](https://huggingface.co/ngocdang83/Hachimi2-30-QT) (ngocdang83, bản CTranslate2 int8) | CC BY-SA 4.0 | Bản dịch nháp tiếng Trung sang tiếng Việt `engines/translate/hachimi_mt.py`; model tải về lần đầu dùng (33 MB). Xưng hô luôn kiểu truyện convert (ta/ngươi); bản dịch của model chính thay vào sau |
| [OpenCC](https://github.com/BYVoid/OpenCC) (BYVoid) | Apache-2.0 | Bảng đổi chữ phồn thể sang giản thể (data/dictionary/TSCharacters.txt) trong `engines/translate/phon_gian.txt`, cho bản nháp tiếng Trung |
| [MAGPIE](https://github.com/hslh/magpie-corpus) (Haagsma và cộng sự) | CC BY 4.0 | Chỉ xem thành ngữ tiếng Anh nào hay bị dùng theo nghĩa đen, để chọn mục cho `engines/translate/idioms_en.txt`; không chép câu nào. Ý viết lại thành ngữ trước khi dịch, và lưu ý không đưa nghĩa cho model tự hiểu: [spoken-idioms-mt](https://github.com/chessy795/spoken-idioms-mt) (MIT). Các bảng `idioms_en.txt`, `idioms_cjk.txt`, `phrases.txt` tự soạn |
| [sentencepiece](https://github.com/google/sentencepiece) | Apache-2.0 | Thư viện dùng trực tiếp (tách từ cho model dịch nháp) |
| [comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector) (ogkalu) | Apache-2.0 | Model dò bong bóng thoại cho chế độ truyện tranh `engines/detect/comic.py`; tải về lần đầu bật (11 MB) |
| [JVR](https://github.com/lilyzono-rs/JVR) (lilyzono-rs) | Apache-2.0 | Phần lớn bảng chữ tượng thanh tiếng Nhật (data/sfx_lexicon.json, bản 79bcce3) trong `context/sound_effects.py`, cho chế độ truyện tranh; đã đổi cách ghi, bỏ từ dễ nhầm, thêm từ |
| [manga-ocr-charspot](https://huggingface.co/muscgab/manga-ocr-charspot) (muscgab, thư mục base) | Apache-2.0 | Model đọc cả lời thoại truyện Nhật (chữ dọc, furigana, viết tay) `engines/ocr/manga_ocr.py`; tải về lần đầu đọc truyện Nhật (177 MB). Tiền xử lý và nối thứ tự đọc viết lại theo manga_ocr_charspot/core.py, backends/onnx.py của kho github.com/muscgab/manga-ocr-charspot (Apache-2.0). Tác giả ghi nhãn chữ dùng để học lấy từ bộ animetext-ocr (CC BY-NC-SA 4.0) |
| [MoFu](https://github.com/minh282906/MoFu) | MIT | Cách gọi model dò bong bóng (đầu vào, đầu ra) theo src/mofu/core/detectors.py, viết lại trong `comic.py` |
| [SenseVoice](https://github.com/FunAudioLLM/SenseVoice) (model SenseVoiceSmall của FunAudioLLM/FunASR, Alibaba), bản ONNX int8 của [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Mã MIT; trọng số theo [FunASR Model License 1.1](https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE) (ghi nguồn, giữ tên model) | Bộ nhận giọng nhanh `engines/stt/sensevoice.py`; model tải về lần đầu dùng, không kèm trong bộ cài. Cách tính đặc trưng âm thanh viết lại bằng numpy theo sherpa-onnx (Apache-2.0) |
| [TinyASR](https://github.com/dkaraush/tinyasr) của dkaraush (Telegram), commit `c2e03f2` | Apache-2.0; model học từ [YODAS v3](https://huggingface.co/datasets/espnet/yodas3) (CC BY 3.0); kèm Silero VAD (MIT) | Đọc lại câu tiếng Hàn từ 3 giây `engines/stt/tinyasr.py`; `tinyasr.dll` kèm trong bộ cài (cách dựng: `tinyasr.NGUON.txt`), model 36 MB tải khi gặp tiếng Hàn lần đầu |
| [Peel Listen 1](https://huggingface.co/BananaPeelLabs/peel-listen-1) (BananaPeelLabs, bản `e0b0d51`, thư mục 71mb) | Apache-2.0 | Đọc lại câu tiếng Anh từ 1,5 giây `engines/stt/peel.py`, giải mã viết lại bằng numpy theo sherpa-onnx (Apache-2.0); đổi số thành chữ số `engines/stt/spoken_numbers.py` chép từ `peel_listen.py`; model 71 MB tải khi nghe tiếng Anh lần đầu |
| [Edge-Punct-Casing](https://github.com/frankyoujian/Edge-Punct-Casing) (Jian You, Cisco) | Apache-2.0 | Thêm dấu câu cho phụ đề tiếng Anh tự tạo trước khi cắt câu và dịch `engines/translate/sentence_marks.py`; model 7,5 MB tải khi gặp phụ đề đầu tiên, từ [bản sao](https://huggingface.co/jiangzhuo9357/edge-punct-casing-en-onnx) giống từng byte với gói của tác giả. Biết tới nhờ [Sokuji](https://github.com/kizuna-ai-lab/sokuji), không dùng mã của kho đó |
| [YumeMiru](https://github.com/Aashay-Git/yumemiru) (Aashay-Git) | MIT | Chỉ học ý tưởng tô bản dịch theo màu từng cụm từ của chữ gốc; cách nhận màu `render/word_colors.py` và tìm cụm từ trong bản dịch `core/word_links.py` viết riêng |
| [koharu](https://github.com/koharu-rs/koharu) (MIT hoặc Apache-2.0), [pyvi](https://github.com/trungtv/pyvi) (MIT), Wikipedia tiếng Việt (CC BY-SA 3.0) | Chỉ học ý tưởng của koharu; pyvi và Wikipedia dùng để lập danh sách từ | Giữ từ ghép tiếng Việt trên một dòng `render/tidy_wrap.py`; danh sách `tu_ghep.txt.gz` (nguồn: `tu_ghep.NGUON.txt`) |
| [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (Cohere), bản ONNX 4-bit do [whisperian](https://huggingface.co/whisperian) chuyển, [melser](https://huggingface.co/melser/cohere-transcribe-2.0-nano-onnx) đăng lại | Apache-2.0 | Bộ nhận giọng `engines/stt/cohere.py`; model tải về lần đầu dùng (kèm LICENSE, NOTICE), không kèm trong bộ cài |
| [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) (Rong Xiaobin), bản ONNX `gtcrn_simple.onnx` của [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | MIT, Copyright (c) 2024 Rong Xiaobin | Lọc nhạc nền trước khi tìm lời thoại `engines/audio/denoise.py`; model 535 KB tải về lần đầu bật nghe giọng |
| [CAM++ / 3D-Speaker](https://github.com/modelscope/3D-Speaker) (model speech_campplus_sv_zh_en_16k-common_advanced của Alibaba), bản ONNX của [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Apache-2.0 | Nhận ra ai đang nói, tách lời hai người bị dính một câu khi nghe giọng `engines/audio/speaker.py`; model 28 MB tải về lần đầu dùng |
| [realtime-subtitles](https://github.com/Preygle/realtime-subtitles) (Preygle) | MIT, Copyright (c) 2026 Preygle | Ý nối các mẩu câu trước khi dịch `context/unfinished.py`, viết riêng cho app |
| [streaming-asr-diarization](https://github.com/mostafizurdev/streaming-asr-diarization) (mostafizurdev) | MIT | Cách gom câu cùng giọng tới đâu biết tới đó trong `engines/audio/speaker.py`, viết lại |
| [korean-handwriting-rec](https://github.com/VerifiedIdiot/korean-handwriting-rec) (VerifiedIdiot, commit 3948169) | Apache-2.0 | Model đọc chữ Hàn viết tay trong bong bóng thoại, chỉ ở chế độ truyện tranh `engines/ocr/rapid_ocr.py` (`recognize_comic`); tải về lần đầu cần (15 MB). Model học thêm trên dữ liệu AI Hub (aihub.or.kr) do Bộ Khoa học và CNTT Hàn Quốc tài trợ, Cơ quan Xã hội Thông tin Quốc gia Hàn Quốc (NIA) hỗ trợ xây dựng |
| [korean-ppocrv6-small-rec](https://huggingface.co/Beeam9/korean-ppocrv6-small-rec) (Beeam9, commit d47e7e9) | Apache-2.0 | Model đọc chữ Hàn trong game và trang web `engines/ocr/rapid_ocr.py` (`recognize`); tải về lần đầu cần (18 MB). PP-OCRv6 small của PaddleOCR học thêm trên dữ liệu AI Hub số 81 (aihub.or.kr, Bộ Khoa học và CNTT Hàn Quốc và NIA) và Wikipedia tiếng Hàn (CC BY-SA 4.0) |
| [korean_PP-OCRv5_mobile_rec_onnx](https://huggingface.co/PaddlePaddle/korean_PP-OCRv5_mobile_rec_onnx) (PaddlePaddle, commit 5c6f574) | Apache-2.0 | Model chữ Hàn thứ hai, đọc lại dòng còn phân vân rồi ghép `engines/ocr/two_readers.py`; tải về lần đầu cần (13 MB) |
| Wikipedia tiếng Hàn, Nhật, Trung ([wikimedia/wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia), bản 20231101) | CC BY-SA 3.0 | Chỉ lấy số lần gặp của cụm hai và ba chữ, để chọn chữ model đọc màn hình còn phân vân `engines/ocr/char_sense.py`; bảng `cum_chu_*.npz` (nguồn: `cum_chu.NGUON.txt`) |
| [OverOCR-JA-PP-OCRv6](https://github.com/Hon-Lu/OverOCR) (Hon-Lu, v1.0.1, commit d0d7c97 trên Hugging Face) | Apache-2.0 | Model đọc chữ Nhật trong game và giao diện `engines/ocr/rapid_ocr.py` (`recognize`); tải về lần đầu cần (21 MB). PP-OCRv6 small của PaddleOCR và PP-OCRv6_manga của Kellenok (Apache-2.0, có học trên bộ Manga109-s) học thêm chữ dựng sẵn |
| [mecab-ipadic](https://github.com/taku910/mecab) (NAIST, ICOT) | Giấy phép NAIST/ICOT, cho phép phát hành lại kèm thông báo bản quyền | Cách đọc họ, tên người Nhật trong `context/ten_nhat.tsv.gz`; thông báo đầy đủ ở `context/ten_nhat.NGUON.txt` |
| [liveTranslation](https://github.com/StevenLi-phoenix/liveTranslation) (Steven Li) | MIT, Copyright (c) 2026 Steven Li | Ý giữ ảnh của chữ lúc đọc rồi so khớp quanh chỗ cũ để bản dịch bám theo chữ di chuyển trong game `core/follow.py`; mã viết riêng |
| [glossover](https://github.com/mortrop/glossover) (mortrop) | MIT | Ý thử lại đoạn dời của chữ khác trước khi tìm, cũng trong `core/follow.py`; mã viết riêng |
| [japanese-personal-name-dataset](https://github.com/shuheilocale/japanese-personal-name-dataset) (shuheilocale) | MIT | Thêm tên gọi mới hơn và thứ tự cách đọc cho cùng bảng đó |
| [wordfreq](https://github.com/rspeer/wordfreq) 3.1.1 (Robyn Speer) | Dữ liệu CC BY-SA 4.0 | Danh sách từ thường tiếng Hàn hai âm tiết `context/tu_han.txt` (cũng CC BY-SA 4.0, nguồn và thay đổi ghi trong `tu_han.NGUON.txt`), để bộ dò tên người Hàn `context/names_ko.py` không nhận nhầm từ thường thành tên; 6.000 từ thường tiếng Anh `context/tu_thuong_en.txt` (cùng giấy phép, nguồn trong `tu_thuong_en.NGUON.txt`), để `context/heard_names.py` không đổi nhầm từ thường thành tên riêng; 3.000 từ katakana tiếng Nhật `context/tu_thuong_ja.txt` và 10.000 từ thường tiếng Trung `context/tu_thuong_zh.txt` (cùng giấy phép, nguồn trong `tu_thuong_cjk.NGUON.txt`) cho `context/heard_names_cjk.py`; 476 tên riêng hay gặp `engines/translate/ten_rieng_en.txt` (cùng giấy phép, nguồn trong `ten_rieng_en.NGUON.txt`), để `engines/translate/letter_case.py` không đổi tên về chữ thường |
| [pinyin-data](https://github.com/mozillazg/pinyin-data) (mozillazg, commit 5294a27) | MIT; dữ liệu gốc Unihan theo Unicode License v3 | Bảng âm đọc chữ Hán `context/am_han.txt`, thông báo đầy đủ ở `context/am_han.NGUON.txt` |
| [zASR-zh-context](https://github.com/PassByYou888/zASR-zh-context) (PassByYou888, commit ddd2fba) | Apache-2.0 | Cách so tên tiếng Trung theo âm và gộp âm hay lẫn trong `context/heard_names_cjk.py`, viết lại |
| [PolyglotUnity](https://github.com/agens-no/PolyglotUnity) (agens-no, bảng Polyglot Gamedev) | MIT | Danh sách ý chữ giao diện game cần có cho bảng nút Anh, Nhật, Hàn, Trung `context/ui_words_table.py`; bảng tự soạn |
| [yumemiru](https://github.com/Aashay-Git/yumemiru) (Aashay-Git) | MIT | Cách làm bảng chữ menu dịch cố định, không gọi model (`context/ui_words.py`); ý và một phần quy tắc chọn lại chữ Nhật nhìn giống nhau (`engines/ocr/look_alike.py`, theo hàm `mend`); mã viết lại |
| [MangaTranslator](https://github.com/meangrinch/MangaTranslator) | Apache-2.0 | Ý tưởng tự nhớ tên riêng theo từng bộ truyện: model đề nghị tên mới, app chỉ nhận tên có trong chữ gốc (`core/service.py`, bảng `learned_names`); mã viết lại |
| OverSub | Giữ mọi quyền (chỉ học ý tưởng, không lấy mã) | Câu chỉ đổi con số dùng lại bản dịch theo mẫu (`context/numbers.py`) |
| [TA-LiveSub](https://github.com/AnhNgo18/TA-LiveSub) | MIT | Ý tưởng chặn lặp chữ vô tận (`context/repetition.py`), bỏ ngữ cảnh giọng nói cũ quá 45 s; cách tự tìm vùng phụ đề và các ngưỡng (`core/subtitle_roi.py`, viết lại theo `talivesub/autoroi.py`) |
| [vietgame-localizer](https://github.com/NhatJiroC/vietgame-localizer) (NhatJiroC) | MIT | Ý tưởng dò cặp xưng hô lệch trong một câu, `context/pairs.py`; mã viết riêng |
| [Live-Trans](https://github.com/wew571/Live-Trans) (wew571) | Apache-2.0 | Ý tưởng so câu cũ mà vẫn giữ dấu kana, dấu hỏi, con số, `meaning_key` trong `context/normalize.py`; mã viết riêng |
| [subglass](https://github.com/vadym-mykhalchuk/subglass) (vadym-mykhalchuk) | MIT | Ý tưởng bỏ chỗ ngập ngừng, nói lặp trước khi dịch (bản gốc chỉ có tiếng Anh), `context/disfluency.py`; mã viết riêng |
| [mojicast](https://github.com/ishiki-emo/mojicast) (ishiki-emo) | MIT | Số đo cho thấy ngưỡng 250 ms làm mất câu đáp ngắn (はい, うん), `engines/stt/short_reply.py`; mã viết riêng |

## Cấu trúc

```text
src/dichtat/
  core/        models, grouping, tracker, frame_diff, pipeline, service, metrics
  context/     chuẩn hóa văn bản, khóa cache, prompt
  engines/     capture (wgc, mss), ocr (windows), translate (gemini, claude, mock)
  render/      overlay, màn chọn vùng, toạ độ DPI, màu nền
  storage/     SQLite
  platform/    Win32 qua ctypes, phím tắt toàn cục
  app/         snip_app (chọn vùng, đọc chữ), game_demo (Game Translator bản thử)
tools/         script đo S0
samples/       câu thoại mẫu, thư mục ảnh OCR
tests/         unit test
```

Dữ liệu (cache, lịch sử) lưu tại `%USERPROFILE%\.dichtat\dichtat.sqlite3`.
