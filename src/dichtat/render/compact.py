"""Rút gọn câu tiếng Việt khi khung chữ gốc quá hẹp: bỏ từ thừa thay vì thu nhỏ chữ hay cắt "…".

Câu tiếng Trung, Hàn một dòng ngắn hơn câu tiếng Việt nhiều, mà chữ dịch phải nằm trong khung chữ
gốc. Ở đây chỉ thay bằng cách nói ngắn hơn cùng nghĩa ("sử dụng" thành "dùng", "ngay lập tức"
thành "ngay"), không đụng số, tên riêng, xưng hô, phủ định. Chỉ dùng lúc vẽ và chỉ khi nhờ đó chữ to
hơn: bản dịch lưu trong bộ nhớ, lịch sử vẫn là câu đầy đủ.
"""

from __future__ import annotations

import re
from functools import lru_cache

# cách nói dài = cách nói ngắn. Bên phải trống là bỏ hẳn.
_SAME = """
ngay bây giờ = ngay
vào lúc này = lúc này
tại thời điểm này = lúc này
vào thời điểm này = lúc này
ngày hôm nay = hôm nay
ngày hôm qua = hôm qua
vào ngày mai = ngày mai
sử dụng = dùng
bởi vì = vì
tại vì = vì
mặc dù = dù
nhưng mà = nhưng
nếu như = nếu
hoặc là = hoặc
cho đến khi = tới khi
cho tới khi = tới khi
cho đến = đến
cho tới = tới
nhằm mục đích = để
với mục đích = để
để có thể = để
đối với = với
không cần phải = không cần
bắt buộc phải = phải
cần phải = phải
tất cả mọi người = mọi người
tất cả mọi = mọi
một vài = vài
một chút = chút
lại một lần nữa = lần nữa
một lần nữa = lần nữa
vẫn còn = còn
đang trong quá trình = đang
quay trở lại = quay lại
quay trở về = quay về
trở thành = thành
nghĩ rằng = nghĩ
biết rằng = biết
nói rằng = nói
tin rằng = tin
thấy rằng = thấy
chắc chắn rằng = chắc chắn
hy vọng rằng = mong
ở phía trước = phía trước
ở phía sau = phía sau
nhanh chóng = nhanh
như thế nào = thế nào
làm thế nào = làm sao
kẻ địch = địch
quân địch = địch
đã bị = bị
gây ra = gây
giống như = như
rất là = rất
ở bên trong = ở trong
ở bên ngoài = ở ngoài
đô la mỹ = đô
đô la = đô
đang trong thời gian hồi chiêu = đang hồi chiêu
thời gian hồi chiêu = hồi chiêu
điểm kinh nghiệm = EXP
tăng thêm = tăng
mất đi = mất
đánh bại = hạ
tiêu diệt = diệt
tìm kiếm = tìm
"""

_PEOPLE = (
    "bạn|anh|chị|em|cậu|ông|bà|cô|chú|bác|cháu|con|người|ngươi|vị|ngài|mày|hạ|đệ|huynh|tỷ|muội"
)
# Vật vô tri được làm gì đó: "đã được cập nhật" nói gọn "đã cập nhật". Động từ chỉ việc làm cho
# người (cứu, tha, mời, chọn) thì đổi nghĩa, không có ở đây.
_DONE = (
    "cập nhật|mở khóa|mở|lưu|sử dụng|dùng|trang bị|tạo|xóa|cường hóa|nâng cấp|kích hoạt|thiết lập"
    "|đặt|gửi|thay đổi|hoàn thành|tải|cài đặt|kết nối|bật|tắt|thêm|làm mới|sao chép|khôi phục"
)
_HOW = (
    "nhanh|nhẹ|dễ|cẩn thận|an toàn|chính xác|hiệu quả|rõ ràng|tự động|thành công|bí mật|tự nhiên"
    "|bình thường|đúng|chậm|lặng|bất ngờ|đột ngột|tàn nhẫn|dữ dội|mạnh|hoàn toàn|đáng kể|trực tiếp"
)
_EXTRA: tuple[tuple[str, str], ...] = (
    (rf"đã được (?={_DONE}\b)", "đã "),
    (r"trong vòng (?=\d)", "trong "),
    (r"rơi vào trạng thái (?=choáng|hôn mê|tê liệt|đóng băng|trúng độc|câm lặng)", "bị "),
    (r"(?<=\d )điểm (?=sát thương|máu|mana|giáp|năng lượng|kinh nghiệm)", ""),
    (r"(?<=\d )kinh nghiệm(?=[.,!?…]|$)", "EXP"),
    (r"ngay lập tức(?=[.,!?…]|$)", "ngay"),
    (r"(?:^|(?<=[.!?,] ))bây giờ ", "giờ "),
    (r"cái gì(?! (?:đó|khác))(?=\W|$)", "gì"),
    # "không nhận được" là không có, "không nhận" là từ chối: câu có "không", "chưa" thì để yên.
    (r"\b(?<!không )(?<!chưa )(?<!chẳng )(?<!thể )nhận được (?=\w)(?![^.!?]*\bkhông\b)", "nhận "),
    (r"\b(?<!không )(?<!chưa )(?<!chẳng )(?<!thể )đạt được (?=\w)(?![^.!?]*\bkhông\b)", "đạt "),
    (r"\b(?<!không )(?<!chưa )(?<!chẳng )(?<!thể )giành được (?=\w)(?![^.!?]*\bkhông\b)", "giành "),
    (r"trong khoảng thời gian (?=\d)", "trong "),
    (r"(?<!sự )gia tăng ", "tăng "),
    (r"tuy nhiên,? ", "nhưng "),
    (rf"một cách (?={_HOW}\b)", ""),
    (rf"tất cả các (?!(?:{_PEOPLE})\b)", "mọi "),
    (r"(?:^|(?<=[.!?] ))(?:vui lòng|hãy) (?!(?:đừng|cho|để|là|tha|chắc)\b)", ""),
    (r"(?:^|(?<=[.!?] ))xin (?:vui lòng|hãy) ", "xin "),
)


@lru_cache(maxsize=1)
def _rules() -> tuple[re.Pattern[str], dict[str, str]]:
    table: dict[str, str] = {}
    for line in _SAME.strip().splitlines():
        long, _, short = line.partition("=")
        table[long.strip()] = short.strip()
    longest_first = sorted(table, key=len, reverse=True)
    pattern = re.compile(rf"\b(?:{'|'.join(longest_first)})\b ?", re.IGNORECASE)
    return pattern, table


@lru_cache(maxsize=512)
def shorter(text: str) -> str:
    """Câu cùng nghĩa, ngắn hơn. Không có gì để bỏ thì trả lại nguyên câu."""
    pattern, table = _rules()

    def swap(m: re.Match[str]) -> str:
        found = m[0].rstrip(" ")
        short = table[found.lower()]
        space = m[0][len(found) :] if short else ""
        return _like(found, short) + space if short else ""

    out = text
    for rule, to in _EXTRA:
        out = re.sub(rule, lambda m, to=to: _like(m[0], to), out, flags=re.IGNORECASE)
    out = pattern.sub(swap, out)
    # Bỏ chữ đầu câu thì chữ kế tiếp thành chữ đầu câu.
    if text[:1].isupper() and out[:1].islower():
        out = out[:1].upper() + out[1:]
    return re.sub(
        r"([.!?] )([^\W\d_])",
        lambda m: m[1] + m[2].upper() if m[0] not in text else m[0],
        out,
    )


def _like(found: str, short: str) -> str:
    if not short:
        return short
    if len(found) > 1 and found.isupper():
        return short.upper()
    return short[0].upper() + short[1:] if found[0].isupper() else short
