"""Câu hệ thống nguyên dòng của game, tiếng Anh, Nhật, Hàn, Trung sang Việt.

Model nhanh đoán sai chủ ngữ ở những câu này ("아이템을 획득했습니다" thành "Tôi có đồ rồi"). Câu hệ
thống lặp lại giữa các game nên tra bảng. Chỉ khớp cả dòng: lời thoại chứa một phần câu vẫn để
model dịch. Chữ một từ trên nút đã có bảng context/ui_words.
"""

from __future__ import annotations

import re
import unicodedata

# (tiếng Việt, en, ja, ko, zh). Nhiều cách viết cách nhau bằng "/". {n} là số, {x} là tên.
_ROWS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "Nhận được vật phẩm!",
        "You obtained an item/Item obtained",
        "アイテムを手に入れた/アイテムを入手した",
        "아이템을 획득했습니다/아이템을 얻었다",
        "获得了道具/获得道具",
    ),
    (
        "Nhận được {x}!",
        "You obtained {x}/Obtained {x}",
        "{x}を手に入れた/{x}を入手した/{x}を獲得した",
        "{x}을 획득했습니다/{x}를 획득했습니다/{x}을 얻었다/{x}를 얻었다"
        "/{x}을 획득했다/{x}를 획득했다",
        "获得了{x}/獲得了{x}",
    ),
    ("Lên cấp!", "Level up", "レベルアップ", "레벨 업/레벨업", "升级/等级提升/升級"),
    (
        "Lên cấp {n}!",
        "You reached level {n}",
        "レベルが{n}になった/レベル{n}になった",
        "레벨 {n}이 되었습니다/레벨 {n}이 되었다",
        "升到了{n}级/升到了{n}級",
    ),
    (
        "Bạn muốn lưu không?",
        "Do you want to save/Save your game/Would you like to save",
        "セーブしますか/保存しますか",
        "저장하시겠습니까/저장할까요",
        "要保存吗/是否保存/是否存档/要保存嗎",
    ),
    (
        "Ghi đè dữ liệu đã lưu?",
        "Overwrite save data/Overwrite this save",
        "上書きしますか/データを上書きしますか",
        "덮어쓰시겠습니까",
        "是否覆盖存档/要覆盖吗",
    ),
    (
        "Đã lưu.",
        "Game saved/Saved successfully",
        "セーブしました/セーブが完了しました",
        "저장되었습니다/저장했습니다",
        "保存成功/存档成功",
    ),
    (
        "Đang lưu, đừng tắt máy.",
        "Saving, do not turn off the power",
        "セーブ中です。電源を切らないでください",
        "저장 중입니다. 전원을 끄지 마세요",
        "正在保存，请勿关闭电源",
    ),
    (
        "Đang tải",
        "Now loading",
        "ロード中/読み込み中",
        "로딩 중/불러오는 중",
        "加载中/读取中/載入中",
    ),
    (
        "Bạn muốn thoát game?",
        "Are you sure you want to quit/Quit the game",
        "ゲームを終了しますか",
        "게임을 종료하시겠습니까",
        "确定要退出游戏吗/是否退出游戏",
    ),
    (
        "Về màn hình chính?",
        "Return to title screen",
        "タイトルに戻りますか/タイトル画面に戻りますか",
        "타이틀 화면으로 돌아가시겠습니까",
        "是否返回标题画面/要返回标题吗",
    ),
    (
        "Không đủ tiền.",
        "Not enough money/Not enough gold",
        "お金が足りません/所持金が足りません",
        "돈이 부족합니다/소지금이 부족합니다/골드가 부족합니다",
        "金钱不足/金币不足",
    ),
    (
        "Không đủ MP.",
        "Not enough MP",
        "MPが足りません/MPが足りない",
        "MP가 부족합니다",
        "MP不足/魔力不足",
    ),
    (
        "Túi đồ đã đầy.",
        "Your inventory is full/Inventory full",
        "持ち物がいっぱいです/アイテムがいっぱいです",
        "인벤토리가 가득 찼습니다/가방이 가득 찼습니다",
        "背包已满/背包空间不足",
    ),
    (
        "HP đã hồi đầy.",
        "HP fully restored",
        "HPが全回復した/体力が全回復した",
        "HP가 모두 회복되었습니다/체력이 모두 회복되었다",
        "生命值已完全恢复/体力完全恢复了",
    ),
    (
        "Đã nhận nhiệm vụ.",
        "Quest accepted",
        "クエストを受注しました/クエストを受けた",
        "퀘스트를 수락했습니다",
        "已接受任务/任务已接受",
    ),
    (
        "Hoàn thành nhiệm vụ!",
        "Quest complete/Quest completed/Mission complete",
        "クエストクリア/クエスト達成/ミッションクリア",
        "퀘스트 완료/미션 완료",
        "任务完成/任務完成",
    ),
    (
        "Nhiệm vụ thất bại.",
        "Quest failed/Mission failed",
        "クエスト失敗/ミッション失敗",
        "퀘스트 실패/미션 실패",
        "任务失败/任務失敗",
    ),
    (
        "Đã mở khóa {x}!",
        "{x} unlocked/You unlocked {x}",
        "{x}が解放された/{x}が解放されました",
        "{x}이 해금되었습니다/{x}가 해금되었습니다",
        "已解锁{x}/{x}已解锁",
    ),
    (
        "{x} đã gia nhập đội!",
        "{x} joined the party/{x} has joined your party",
        "{x}が仲間になった",
        "{x}이 동료가 되었다/{x}가 동료가 되었다",
        "{x}加入了队伍",
    ),
    (
        "Mất kết nối với máy chủ.",
        "Disconnected from server/Connection to the server was lost",
        "サーバーとの接続が切れました/通信が切断されました",
        "서버와의 연결이 끊어졌습니다",
        "与服务器断开连接/与服务器的连接已断开",
    ),
    (
        "Bấm phím bất kỳ",
        "Press any key/Press any button",
        "何かキーを押してください/何かボタンを押してください",
        "아무 키나 누르세요/아무 버튼이나 누르세요",
        "按任意键继续/按任意键",
    ),
    (
        "Chạm để bắt đầu",
        "Tap to start/Touch to start",
        "タップしてスタート/画面をタップしてください",
        "터치하여 시작/화면을 터치하세요",
        "点击开始/触摸屏幕开始",
    ),
    (
        "Bạn đã gục ngã.",
        "You died/You were defeated",
        "あなたは死にました/力尽きた",
        "사망했습니다/당신은 죽었습니다",
        "你死了/你已阵亡",
    ),
    (
        "Không cho qua đâu!",
        "You shall not pass",
        "ここから先は通さない/ここは通さない",
        "여기서부터는 못 지나간다",
        "休想从这里过去",
    ),
    ("Trượt!", "Miss/Missed", "ミス", "빗나감", "未命中"),
    ("Đòn chí mạng!", "Critical hit", "会心の一撃", "치명타", "暴击/暴擊/会心一击"),
    ("Trùm", "Boss", "ボス", "보스", "首领/頭目"),
    ("Có", "Yes", "はい", "예/네", "是"),
    ("Không", "No", "いいえ", "아니오/아니요", "否"),
    ("Âm lượng chung", "Master Volume", "全体音量/マスター音量", "전체 음량/마스터 볼륨", "主音量"),
    (
        "Đã hồi máu.",
        "Health restored/HP restored",
        "HPが回復した",
        "체력이 회복되었다",
        "生命值已恢复",
    ),
    (
        "Đã tới điểm lưu.",
        "Checkpoint reached",
        "チェックポイントに到達した",
        "체크포인트에 도달했습니다",
        "到达检查点",
    ),
    ("Tháo ra", "Unequip", "外す", "해제", "卸下"),
    ("{x} đã gia nhập!", "", "{x}が加入した", "{x}이 합류했다/{x}가 합류했다", "{x}加入了"),
    ("Còn {x} con", "", "残り{x}体", "남은 적 {x}", "剩余{x}个敌人"),
    ("Tiền đang có: {x}", "", "所持金:{x}", "소지금:{x}", "持有金钱:{x}"),
    ("HP {x}", "", "", "", "生命值 {x}"),
    ("Cấp {n}", "", "レベル{n}", "레벨 {n}", "等级{n}"),
)
_NUMBER = r"(?P<n>\d[\d,.]*)"
# Tên không được vắt qua hai câu.
_NAME = r"(?P<x>(?:(?![.!?](?:\s|$)|[。！？])[^\n]){1,40}?)"
_END = " .!?。！？…~～"
_BOTH = re.compile(r"([을이은과])\((?:를|가|는|와)\)")
_LANGS = ("en", "ja", "ko", "zh")


def _key(text: str) -> str:
    """Bỏ khác biệt không đổi nghĩa: chữ rộng nửa/đầy, hoa thường, khoảng trắng, dấu cuối câu."""
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    return text.rstrip(_END).lower()


def _compile() -> dict[str, tuple[dict[str, str], list[tuple[re.Pattern[str], str]]]]:
    tables = {lang: ({}, []) for lang in _LANGS}
    for vi, *columns in _ROWS:
        for lang, column in zip(_LANGS, columns, strict=True):
            exact, patterns = tables[lang]
            for form in filter(None, column.split("/")):
                key = _key(form)
                if "{" not in key:
                    exact[key] = vi
                    continue
                regex = re.escape(key).replace(r"\{n\}", _NUMBER).replace(r"\{x\}", _NAME)
                patterns.append((re.compile(regex, re.IGNORECASE), vi))
    return tables


_TABLES = _compile()


def system_line(text: str, lang: str) -> str | None:
    """Bản dịch của một câu hệ thống, hoặc None. Tên trong câu (vật phẩm, nhân vật) giữ nguyên."""
    table = _TABLES.get((lang or "").split("-")[0].lower())
    if table is None:
        return None
    exact, patterns = table
    # "을(를)", "이(가)": tiếng Hàn viết cả hai trợ từ khi tên điền vào lúc chạy.
    text = _BOTH.sub(r"\1", unicodedata.normalize("NFKC", text))
    shown = " ".join(text.split()).rstrip(_END)
    key = shown.lower()
    if (vi := exact.get(key)) is not None:
        return vi
    for pattern, vi in patterns:
        if m := pattern.fullmatch(key):
            # Lấy tên từ câu gốc để giữ hoa thường.
            values = {name: shown[m.start(name) : m.end(name)] for name in m.groupdict()}
            return vi.format(**values)
    return None
