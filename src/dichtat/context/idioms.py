"""Thành ngữ Trung Quốc thường gặp trong game/phim và câu tiếng Việt tương đương đã quen dùng.

Model nhỏ chạy trên máy (Ollama) hay dịch thành ngữ theo từng chữ hoặc bịa ra câu vô nghĩa
(对牛弹琴 thành "đàn voi cho trâu nghe", chấm trên laptop 24/12); Gemini đôi khi viết sai dấu.
Khi chữ gốc có thành ngữ trong bảng, app gửi kèm câu tương đương để model dùng đúng.

Chỉ ghi thành ngữ có câu tiếng Việt tương đương cố định, không phụ thuộc ngữ cảnh. So khớp
nguyên cụm chữ Hán (giản thể và phồn thể ghi riêng nếu khác chữ).
"""

from __future__ import annotations

from collections.abc import Iterable

IDIOMS_ZH: dict[str, str] = {
    "对牛弹琴": "đàn gảy tai trâu",
    "對牛彈琴": "đàn gảy tai trâu",
    "一石二鸟": "một mũi tên trúng hai đích",
    "一石二鳥": "một mũi tên trúng hai đích",
    "一箭双雕": "một mũi tên trúng hai đích",
    "一箭雙鵰": "một mũi tên trúng hai đích",
    "一举两得": "một công đôi việc",
    "一舉兩得": "một công đôi việc",
    "画蛇添足": "vẽ rắn thêm chân",
    "畫蛇添足": "vẽ rắn thêm chân",
    "守株待兔": "ôm cây đợi thỏ",
    "井底之蛙": "ếch ngồi đáy giếng",
    "坐井观天": "ếch ngồi đáy giếng",
    "坐井觀天": "ếch ngồi đáy giếng",
    "亡羊补牢": "mất bò mới lo làm chuồng",
    "亡羊補牢": "mất bò mới lo làm chuồng",
    "狐假虎威": "cáo mượn oai hùm",
    "班门弄斧": "múa rìu qua mắt thợ",
    "班門弄斧": "múa rìu qua mắt thợ",
    "掩耳盗铃": "bịt tai trộm chuông",
    "掩耳盜鈴": "bịt tai trộm chuông",
    "卧薪尝胆": "nằm gai nếm mật",
    "臥薪嘗膽": "nằm gai nếm mật",
    "入乡随俗": "nhập gia tùy tục",
    "入鄉隨俗": "nhập gia tùy tục",
    "塞翁失马": "tái ông thất mã",
    "塞翁失馬": "tái ông thất mã",
    "火上浇油": "đổ thêm dầu vào lửa",
    "火上澆油": "đổ thêm dầu vào lửa",
    "锦上添花": "thêu hoa trên gấm",
    "錦上添花": "thêu hoa trên gấm",
    "落井下石": "ném đá xuống giếng",
    "过河拆桥": "qua cầu rút ván",
    "過河拆橋": "qua cầu rút ván",
    "以卵击石": "trứng chọi đá",
    "以卵擊石": "trứng chọi đá",
    "杀鸡儆猴": "giết gà dọa khỉ",
    "殺雞儆猴": "giết gà dọa khỉ",
    "有眼不识泰山": "có mắt không thấy Thái Sơn",
    "有眼不識泰山": "có mắt không thấy Thái Sơn",
    "以牙还牙": "ăn miếng trả miếng",
    "以牙還牙": "ăn miếng trả miếng",
    "人山人海": "biển người",
    "自相矛盾": "tự mâu thuẫn",
}


def find_idioms(texts: Iterable[str], limit: int = 6) -> list[str]:
    """Các thành ngữ trong bảng xuất hiện trong texts, dạng "gốc => tiếng Việt"."""
    joined = "\n".join(texts)
    return [f"{src} => {vi}" for src, vi in IDIOMS_ZH.items() if src in joined][:limit]
