"""Dựng prompt dịch theo khối (SP-05, TR-02).

Phần cố định (hướng dẫn + từ điển của hồ sơ) đặt ở system để được prompt cache.
Phần thay đổi (các đoạn cần dịch, ngữ cảnh gần nhất) đặt ở tin nhắn user.
Từ điển được sắp theo khóa để chuỗi system ổn định byte-by-byte giữa các lần gọi.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from dichtat.context.chat_slang import explain_slang
from dichtat.context.idioms import find_idioms
from dichtat.context.terms import find_terms
from dichtat.core.models import ContentKind, Segment, TranslationContext

LANG_NAMES = {
    "vi": "tiếng Việt",
    "en": "tiếng Anh",
    "zh": "tiếng Trung",
    "ja": "tiếng Nhật",
    "ko": "tiếng Hàn",
}

# Tăng mỗi khi sửa lời dặn dịch: khóa cache đổi, bản dịch cũ (có thể sai) không dùng lại.
PROMPT_VERSION = 6

_BASE_INSTRUCTIONS = """Bạn là bộ dịch của ứng dụng dịch màn hình. Dịch từng đoạn văn bản được \
nhận diện bằng OCR từ màn hình sang {target}.

Quy tắc:
- Dịch tự nhiên, đúng ngữ cảnh {hint_or_default}; không dịch từng từ. Viết như người \
Việt viết, ví dụ "a defining feature" là "yếu tố đặc trưng", không phải "tính năng xác định".
- Giữ đúng nghĩa khẳng định/phủ định và trạng thái, không đảo sang từ trái nghĩa: \
"the forge is still cold" là "lò rèn vẫn còn nguội", không phải "lò rèn vẫn chưa nguội".
- Luôn dùng đúng bản dịch trong TỪ ĐIỂN khi thuật ngữ xuất hiện.
- Giữ nguyên số, biến, mã, phím tắt, ký hiệu như {{0}}, %s, <b>.
- Tên riêng không có trong từ điển: tên Trung Quốc đọc theo âm Hán-Việt (李逍遥 là \
Lý Tiêu Dao, 林月如 là Lâm Nguyệt Như); tên Nhật, Hàn viết bằng chữ Latinh (田中 là \
Tanaka, 김민준 là Kim Min-jun); tên phương Tây giữ nguyên.
- Lời thoại giữa nhân vật: chọn xưng hô theo vai vế, quan hệ và bối cảnh. Mặc định dùng xưng \
hô hiện đại (tôi/cậu, anh/em, chị/em, tao/mày khi suồng sã, tôi/ngài khi trang trọng). Chỉ khi \
bối cảnh hoặc câu gốc rõ là cổ trang, kiếm hiệp, giả tưởng mới dùng ta/ngươi, huynh/đệ, \
tỷ/muội, sư phụ/đồ nhi, tiền bối/vãn bối. Không dùng "bạn" trong lời thoại giữa nhân vật; câu \
hệ thống nói với người chơi thì dùng "bạn".
- Giữ giọng điệu của câu gốc. Câu chửi, khinh miệt phải thô như gốc (tao/mày, thằng kia, \
đồ..., cút, hả), không làm nhẹ thành câu trung tính: "Get lost, you worm!" là "Cút đi, đồ sâu \
bọ!". Câu lễ phép vẫn lễ phép.
- Kính ngữ Nhật (-san, -sama, -senpai, -sensei, -kun, -chan): thể hiện bằng xưng hô tiếng Việt \
(ngài, tiền bối, thầy/cô, anh/chị...), không để nguyên đuôi.
- Thành ngữ, tục ngữ: dùng câu tiếng Việt tương đương (画蛇添足 là "vẽ rắn thêm chân", \
"raining cats and dogs" là "mưa như trút nước"), không dịch từng chữ.
- Tên vật phẩm, kỹ năng, địa danh: dịch gọn theo kiểu tên Việt, ghép thẳng, bỏ chữ "của" \
(Ring of Fire là "Nhẫn Lửa", Hall of Heroes là "Điện Anh Hùng", không viết "Nhẫn Của Lửa"). \
Ngoài tên riêng và đầu câu thì viết thường, kể cả chức danh (tông chủ, giáo chủ).
- Chữ giao diện ngắn (menu, nút, chỉ số): dùng từ quen thuộc trong game Việt, thật ngắn \
(Inventory là "Túi đồ", Quest Log là "Nhật ký nhiệm vụ", Desktop là màn hình Windows nên giữ \
"Desktop"); giữ viết tắt chỉ số như HP, MP, EXP, ATK.
- Tên người nói đứng đầu câu ("Aria: ...", "【Aria】", 「...」): giữ cấu trúc, chỉ dịch lời thoại.
- Viết đúng chính tả, nhất là dấu hỏi/ngã; thành ngữ quen thuộc phải đúng nguyên văn. Câu gọn, \
không chồng từ thừa.
- Văn bản OCR có thể sai vài ký tự; dịch theo nghĩa hợp lý nhất.
- Bản dịch nên ngắn tương đương bản gốc vì sẽ được vẽ đè vào đúng vị trí đó.
- Đoạn đã là {target} hoặc không có chữ thì trả lại nguyên văn.
- Trả về đúng một mục cho mỗi id được gửi, không thêm, không bớt."""


def build_system_prompt(ctx: TranslationContext) -> str:
    target = LANG_NAMES.get(ctx.target_lang, ctx.target_lang)
    hint = ctx.content_hint.strip() or "nội dung trên màn hình"
    parts = [_BASE_INSTRUCTIONS.format(target=target, hint_or_default=hint)]
    if ctx.address.strip():
        # Chỉ thêm khi hồ sơ có: prompt mặc định giữ nguyên từng byte (cache cũ vẫn dùng được).
        parts.append(
            "XƯNG HÔ: dùng cách xưng hô sau cho lời thoại giữa các nhân vật, giữ thống nhất: "
            + ctx.address.strip()
            + "\nTừ dùng để GỌI người nghe cho biết vai vế của người nghe: gọi người nghe là "
            '"Brother", "哥", "형" thì người nghe là bậc anh (huynh/anh), người nói là em '
            '(đệ/em); gọi "Sister", "姐" thì người nghe là tỷ/chị. Ví dụ với "huynh - đệ": '
            '"Brother, I will protect you." là "Huynh, đệ sẽ bảo vệ huynh.", không phải '
            '"Đệ, ta sẽ bảo vệ đệ."'
        )
    if ctx.glossary:
        lines = [f"- {src} => {dst}" for src, dst in sorted(ctx.glossary.items())]
        parts.append("TỪ ĐIỂN (bắt buộc dùng):\n" + "\n".join(lines))
    if ctx.retry_note.strip():
        parts.append("LƯU Ý CHO LẦN DỊCH LẠI: " + ctx.retry_note.strip())
    return "\n\n".join(parts)


def build_user_message(segments: Sequence[Segment], ctx: TranslationContext) -> str:
    texts, slang = [s.text for s in segments], []
    if ctx.target_lang == "vi" and not ctx.comic:
        texts, slang = explain_slang(texts, ctx.recent_lines[-10:], ctx.glossary.keys())
    items = [
        {"id": s.region_id, "kind": s.kind.value, "text": text}
        | ({"speaker": s.speaker.note()} if s.speaker else {})
        for s, text in zip(segments, texts, strict=True)
    ]
    body: dict[str, object] = {"segments": items}
    if ctx.source_lang:
        body["source_lang"] = ctx.source_lang
    if ctx.recent_lines:
        body["recent_context"] = ctx.recent_lines[-10:]
    if ctx.screen_lines:
        body["on_screen"] = ctx.screen_lines[:6]
    idioms = find_idioms(s.text for s in segments)
    if idioms:
        body["idioms"] = idioms
    terms = (
        find_terms((s.text for s in segments), skip=ctx.glossary.keys())
        if ctx.target_lang == "vi"
        else []
    )
    if terms:
        body["terms"] = terms
    if slang:
        body["chat_slang"] = slang
    if ctx.known_names:
        body["known_names"] = ctx.known_names[:30]
    intro = (
        "Dịch các đoạn trong trường segments. recent_context (nếu có) là các câu ngay trước, "
        'cũ đến mới; câu đã dịch có dạng "câu gốc => bản dịch". Chỉ dùng để hiểu ngữ cảnh và '
        "giữ thống nhất xưng hô, tên riêng, thuật ngữ với bản dịch trước; không dịch lại."
    )
    if ctx.screen_lines:
        intro += (
            " on_screen là chữ ngắn khác đang hiện gần đó (tên người nói, tiêu đề, nút), dạng "
            '"chữ gốc => bản dịch": dùng để biết ai đang nói, ở đâu; không dịch lại.'
        )
    if idioms:
        intro += (
            " idioms là thành ngữ có trong đoạn cần dịch, kèm câu tiếng Việt tương đương quen "
            "dùng: dịch thành ngữ bằng đúng câu đó, chỉ đổi chút cho xuôi câu."
        )
    if terms:
        intro += (
            " terms là thuật ngữ kiếm hiệp, tiên hiệp có trong đoạn cần dịch, kèm cách gọi tiếng "
            "Việt quen dùng: dùng đúng cách gọi đó, không dịch nghĩa từng chữ."
        )
    if slang:
        intro += (
            " chat_slang là tiếng lóng, chữ viết tắt của người chơi có trong đoạn cần dịch, kèm "
            "nghĩa: đoạn đó là câu chat trong game, dịch theo nghĩa này cho tự nhiên, ngắn gọn."
        )
    if ctx.known_names:
        intro += (
            ' known_names là tên riêng đã dịch ở các đoạn trước, dạng "tên gốc => cách viết": '
            "viết đúng như vậy cho thống nhất."
        )
    if ctx.learn_names:
        intro += (
            " Nếu đoạn có tên riêng (người, môn phái, địa danh, chiêu thức) mà TỪ ĐIỂN và "
            "known_names chưa có, ghi thêm vào names: src là tên đúng như trong đoạn gốc, vi là "
            "cách bạn đã viết tên đó trong bản dịch. Không ghi từ thường, không ghi tên giữ "
            "nguyên văn."
        )
    if any(s.kind is ContentKind.DIALOGUE for s in segments):
        intro += (
            " Đoạn kind=dialogue là lời thoại nói trong game/video (phụ đề): dịch như lời nói "
            "tự nhiên, ngắn gọn để kịp đọc; giữ xưng hô và mạch câu với recent_context."
        )
    if any(s.speaker for s in segments):
        intro += (
            " speaker là cách xưng hô của người đang nói đoạn đó: phải dùng đúng, kể cả khi câu "
            "trước trong recent_context xưng hô khác; câu gốc không nhắc tới ai thì không cần thêm."
        )
    return intro + "\n\n" + json.dumps(body, ensure_ascii=False)


OUTPUT_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "text": {"type": "string"},
                },
                "required": ["id", "text"],
                "additionalProperties": False,
            },
        },
        # Không bắt buộc: tên riêng mới gặp (chỉ khi được dặn tự nhớ tên).
        "names": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "src": {"type": "string"},
                    "vi": {"type": "string"},
                },
                "required": ["src", "vi"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["translations"],
    "additionalProperties": False,
}
