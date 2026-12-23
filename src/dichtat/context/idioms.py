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
    # Thêm 24/12: tục ngữ, thành ngữ hay gặp trong phim và game kiếm hiệp, có câu Việt quen dùng.
    "近朱者赤": "gần mực thì đen, gần đèn thì sáng",
    "近墨者黑": "gần mực thì đen, gần đèn thì sáng",
    "种瓜得瓜": "gieo nhân nào gặt quả nấy",
    "種瓜得瓜": "gieo nhân nào gặt quả nấy",
    "一山不容二虎": "một núi không thể có hai hổ",
    "百闻不如一见": "trăm nghe không bằng một thấy",
    "百聞不如一見": "trăm nghe không bằng một thấy",
    "欲速则不达": "dục tốc bất đạt",
    "欲速則不達": "dục tốc bất đạt",
    "知己知彼": "biết người biết ta",
    "水滴石穿": "nước chảy đá mòn",
    "铁杵磨成针": "có công mài sắt, có ngày nên kim",
    "鐵杵磨成針": "có công mài sắt, có ngày nên kim",
    "人外有人": "núi cao còn có núi cao hơn",
    "天外有天": "núi cao còn có núi cao hơn",
    "山外有山": "núi cao còn có núi cao hơn",
    "祸不单行": "họa vô đơn chí",
    "禍不單行": "họa vô đơn chí",
    "驷马难追": "nhất ngôn ký xuất, tứ mã nan truy",
    "駟馬難追": "nhất ngôn ký xuất, tứ mã nan truy",
    "浑水摸鱼": "thừa nước đục thả câu",
    "渾水摸魚": "thừa nước đục thả câu",
    "混水摸鱼": "thừa nước đục thả câu",
    "混水摸魚": "thừa nước đục thả câu",
    "指鹿为马": "chỉ hươu bảo ngựa",
    "指鹿為馬": "chỉ hươu bảo ngựa",
    "走为上计": "ba mươi sáu kế, chuồn là thượng sách",
    "走為上計": "ba mươi sáu kế, chuồn là thượng sách",
    "走为上策": "ba mươi sáu kế, chuồn là thượng sách",
    "走為上策": "ba mươi sáu kế, chuồn là thượng sách",
    "有钱能使鬼推磨": "có tiền mua tiên cũng được",
    "有錢能使鬼推磨": "có tiền mua tiên cũng được",
    "冤家路窄": "oan gia ngõ hẹp",
    "不打不相识": "không đánh không quen",
    "不打不相識": "không đánh không quen",
    "青出于蓝": "trò giỏi hơn thầy",
    "青出於藍": "trò giỏi hơn thầy",
    "恩将仇报": "lấy oán báo ân",
    "恩將仇報": "lấy oán báo ân",
    "无风不起浪": "không có lửa làm sao có khói",
    "無風不起浪": "không có lửa làm sao có khói",
    "这山望着那山高": "đứng núi này trông núi nọ",
    "這山望著那山高": "đứng núi này trông núi nọ",
    "竹篮打水一场空": "công dã tràng",
    "竹籃打水一場空": "công dã tràng",
    "差之毫厘": "sai một li, đi một dặm",
    "差之毫釐": "sai một li, đi một dặm",
    "失之毫厘": "sai một li, đi một dặm",
    "失之毫釐": "sai một li, đi một dặm",
    "百发百中": "bách phát bách trúng",
    "百發百中": "bách phát bách trúng",
    "不入虎穴": "không vào hang hổ sao bắt được hổ con",
    "船到桥头自然直": "thuyền đến đầu cầu tự nhiên thẳng",
    "船到橋頭自然直": "thuyền đến đầu cầu tự nhiên thẳng",
}


def find_idioms(texts: Iterable[str], limit: int = 6) -> list[str]:
    """Các thành ngữ trong bảng xuất hiện trong texts, dạng "gốc => tiếng Việt"."""
    joined = "\n".join(texts)
    found: list[str] = []
    seen_vi: set[str] = set()
    for src, vi in IDIOMS_ZH.items():
        # Hai nửa của một câu (近朱者赤，近墨者黑) cùng nghĩa Việt: chỉ gửi một lần.
        if src in joined and vi not in seen_vi:
            seen_vi.add(vi)
            found.append(f"{src} => {vi}")
    return found[:limit]
