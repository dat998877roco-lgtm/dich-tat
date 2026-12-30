"""Bản dịch nháp tiếng Trung: chữ Hán Việt khó hiểu đổi thành cách nói người Việt dùng.

HachimiMT học từ truyện mạng nên dịch chữ trong game, phần mềm ra "địa hạ thành", "tấm dán", "bội
suất", "chủ giới diện", "Đến hiệp của địch", gọi người chơi là "ngươi" ngay trong thông báo của máy
chủ, và "提升20%" (tăng thêm 20 %) thành "tăng lên 20%" (tăng tới mức 20 %).

Câu gốc có đúng từ Trung đó thì chữ Việt đi cùng được thay (`fix_chinese`). Từ còn dùng ở nghĩa
khác (回合 trong trận đấu tay đôi, 皮肤 là da thật) phải có dấu hiệu đi kèm. Bản dịch chính (Gemini,
Ollama) hiểu ngữ cảnh nên không qua đây.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from dichtat.engines.translate.game_sense import _like


class _Fix(NamedTuple):
    chinese: re.Pattern[str]
    unless: re.Pattern[str] | None
    wrong: re.Pattern[str]
    right: str


def _fix(chinese: str, wrong: str, right: str, unless: str = "") -> _Fix:
    return _Fix(
        re.compile(chinese),
        re.compile(unless) if unless else None,
        re.compile(rf"(?<!\w)(?:{wrong})(?!\w)", re.IGNORECASE),
        right,
    )


# Từ chỉ có trên màn hình game, phần mềm; truyện và hội thoại thường không dùng.
_SCREEN = (
    r"服务器|客户端|模组|账号|帐号|密码|下载|版本|网络|登录|设备|背包|装备|暴击|技能|天赋点|属性点|"
    r"存档|读档|玩家|游戏|点击|按钮|按键|选项|设置|界面|回合|副本|关卡|弹药|护甲|经验值|物品|道具|"
    r"钻石|充值|礼包|匹配|排位|赛季|公会|教程|解锁|升级|卷轴|"
    r"[你您]确[定认]要?(?:删除|退出|重置|离开|放弃|购买|重新|覆盖|清空|取消)"
)

_FIXES = [
    # Lượt chơi. "大战三百回合" là hiệp đấu thật.
    _fix(
        r"(?:每个?|本|该|此|当前|下一?个?|上一?个?|敌方|对方|对手|我方|己方|玩家|你|的|[0-9]+个?)回合|"
        r"回合(?:开始|结束|内|数|制|后|时)|[一二两三四五六七八九十]个?回合(?:内|后|的)",
        "hiệp",
        "lượt",
        r"战了|大战|交手|拳|斗了|打了|过招|谈判|比赛|搏击|选手|多哈",
    ),
    _fix(
        r"通关",
        "thông quan",
        "vượt ải",
        r"海关|报关|清关|货物|口岸|文书|批准|手续|贸易|运输|签证|通关系|政府|联合国|货柜|码头|延误|入境",
    ),
    _fix(r"地牢|地下城", "địa lao|địa hạ thành|thành phố ngầm", "hầm ngục", r"地下城市"),
    _fix(r"倍率", "bội suất", "hệ số"),
    _fix(r"护甲穿透|穿透护甲", "hộ giáp xuyên thấu|xuyên thấu hộ giáp", "xuyên giáp"),
    _fix(r"护甲", "hộ giáp", "giáp"),
    _fix(r"护盾", "hộ thuẫn", "khiên"),
    _fix(r"加成", "gia thành", "điểm cộng"),
    _fix(
        r"增益(?:效果|状态|图标|魔法|技能|/)|(?:获得|施加|移除|清除)[^，。]{0,4}增益|减益",
        "(?:hiệu quả |hiệu ứng )?(?:tăng ích|gia ích)",
        "hiệu ứng có lợi",
    ),
    _fix(r"减益", "(?:hiệu quả |hiệu ứng )?giảm ích", "hiệu ứng bất lợi"),
    _fix(r"附魔", "phụ ma", "phù phép"),
    _fix(r"召唤兽", "triệu hoán thú", "thú triệu hồi"),
    _fix(r"召唤", "triệu hoán", "triệu hồi"),
    _fix(r"坐骑", "tọa kỵ", "thú cưỡi"),
    _fix(r"卷轴", "cuộn trục|quyển trục", "cuộn giấy"),
    _fix(r"核心", "hạch tâm", "cốt lõi"),
    _fix(r"阵亡", "trận vong", "tử trận"),
    _fix(r"金币", "(?:đồng )?kim tệ", "đồng vàng"),
    _fix(
        r"公会",
        "công hội",
        "bang hội",
        r"圣公会|卫理|长老|教|律师|海运|[农商工]业|同业|国际|船|演员|犹太|联邦|耶稣",
    ),
    _fix(r"段位", "đoạn vị", "bậc hạng", r"围棋|跆拳道|柔道|空手道|黑带"),
    _fix(r"空投", "không vận", "hàng tiếp tế"),
    _fix(
        r"(?:使用|获得|购买|消耗|丢弃|拾取|制作|合成|鉴定|选择|领取|兑换|强化|出售|此|该|某个?|稀有|"
        r"新的?|你的|游戏|付费|任务|件)道具|道具(?:不足|栏|已|数量|卡|商店|效果|说明|列表|介绍|变)|^道具$",
        "đạo cụ",
        "vật phẩm",
        r"剧|拍|舞台|魔术|导演|电影|表演|摄影",
    ),
    _fix(r"兑换码", "mã đổi(?! (?:quà|thưởng))", "mã đổi quà"),
    _fix(
        r"战令(?:等级|奖励|经验|任务|已|解锁)|(?:购买|升级|解锁|赛季)战令",
        "chiến lệnh",
        "battle pass",
    ),
    _fix(
        r"(?:加入|离开|退出|创建|解散|组建)队伍|队伍(?:已满|人数|成员|列表|频道|满)|组队",
        "đội ngũ",
        "đội",
    ),
    _fix(
        r"(?:新|限定|更换|购买|获得|解锁|切换|选择|赢取|角色|武器|英雄)皮肤|皮肤(?:已?解锁|商店|碎片)",
        "làn da|(?:nước )?da",
        "trang phục",
        r"护肤|毛孔|皮肤病|皮肤细|过敏|干燥|白皙|受伤",
    ),
    # Phần mềm.
    _fix(r"主界面", "chủ giới diện|giao diện chính|giới diện chính", "màn hình chính"),
    _fix(r"界面", "giới diện", "giao diện"),
    _fix(r"剪[贴切]板", "(?:tấm|bảng|bản)(?: (?:cắt|dán|ghép))+", "bộ nhớ tạm"),
    _fix(r"模组", "mô[- ]đun", "mod", r"电源|相机|摄像|通信|电池|显示模组|硬件|框架|课程|培训"),
    _fix(
        r"菜单(?:按钮|栏|键|界面)|(?:主|暂停|开始|选项|设置|右键|下拉|游戏|打开|返回)菜单",
        "thực đơn",
        "menu",
        r"餐|菜单上的菜",
    ),
    _fix(r"存档", "văn kiện lưu trữ|(?:tệp|tập|bản) (?:tin )?lưu trữ", "bản lưu"),
    _fix(
        r"存档(?:已|文件|名|失|损|时间|位|丢)|(?:读取|加载|载入|覆盖|删除|当前|没有|找到|游戏|新的?|"
        r"导入|导出|选择)存档",
        "lưu trữ",
        "bản lưu",
    ),
    _fix(
        r"文件(?:已?损坏|名|夹|格式|大小|路径|不存在|丢失|类型)|(?:地图|存档|日志|配置|图片|数据|"
        r"加载|下载|上传|导入|导出|读取|保存|游戏|安装|删除|选择|打开|压缩|音频|视频)[^，。、]{0,3}文件",
        "văn kiện",
        "tệp",
        r"签署|签订|机密|法律|政府|会议|联合国|委员会|决议|工作文件|正式|检方|报告",
    ),
    _fix(
        r"垂直同步", "đồng bộ (?:thẳng đứng|theo chiều dọc|theo phương thẳng đứng)", "đồng bộ dọc"
    ),
    _fix(r"传送带", "băng(?: chuyền)? truyền tống|đai truyền tống", "băng chuyền"),
    _fix(r"传送点", "điểm truyền tống", "điểm dịch chuyển"),
    _fix(r"传送门", "cổng truyền tống|cửa truyền tống", "cổng dịch chuyển"),
    _fix(
        r"建筑",
        "(?:công trình )?kiến trúc",
        "công trình",
        r"建筑(?:学|师|风格|艺术|设计|史|业|公司|咨询|材料|工人|许可|部|和|[^，。]{0,4}的新)",
    ),
    # Máy nói với người dùng, không phải nhân vật nói với nhau.
    _fix(_SCREEN, "ngươi|ngài", "bạn", r"[我吾咱朕俺]|大人|阁下|陛下|殿下|老爷|小子"),
]

_BY = re.compile(
    r"(?:提升|提高|增加|上升|增长|加快|降低|减少|下降|缩短)了?(?:约|最多|最高|至多)?(?=\d+(?:\.\d+)?[%％])"
)
_TO = re.compile(r"(?:提升|提高|增加|上升|增长|加快|降低|减少|下降|缩短)了?(?:至|到|为)")
_BY_VI = re.compile(
    r"\b(tăng|giảm) (?:lên|xuống)(?: (?:đến|tới))? (?=[0-9][0-9.,]*%)", re.IGNORECASE
)

_SURE = re.compile(r"(?:确定|确认)要?[^？?]*[吗么]?[？?]")
_SURE_VI = re.compile(
    r"(?<!\w)(xác (?:định|nhận)(?: là)?|chắc chắn) (?:muốn|phải|cần)(?= )"
    r"([^.!?]*?)(?: (?:sao|chứ|hay không|không|à))?\?",
    re.IGNORECASE,
)


def fix_chinese(chinese: str, vietnamese: str) -> str:
    """Bản dịch của câu Trung (chữ giản thể) với các chữ khó hiểu đã thay."""
    for fix in _FIXES:
        if fix.wrong.search(vietnamese) and fix.chinese.search(chinese):
            if fix.unless is None or not fix.unless.search(chinese):
                vietnamese = fix.wrong.sub(lambda m, f=fix: _like(m.group(), f.right), vietnamese)
    if _BY.search(chinese) and not _TO.search(chinese):
        vietnamese = _BY_VI.sub(r"\1 ", vietnamese)
    if _SURE.search(chinese):
        vietnamese = _SURE_VI.sub(
            lambda m: _like(m[1], "có chắc muốn") + m[2] + " không?", vietnamese, count=1
        )
    return vietnamese
