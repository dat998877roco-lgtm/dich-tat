"""Bảng chữ giao diện game: tiếng Việt | Anh | Nhật | Hàn | Trung (giản thể, phồn thể).

Tự soạn. Danh sách ý cần có tham khảo Polyglot Gamedev (qua agens-no/PolyglotUnity, MIT) và cách
làm của Aashay-Git/yumemiru (MIT). Chỉ ghi chữ không đổi nghĩa khi đứng một mình: "Right", "Miss",
"Health", "Apply" hay ミス không có ở đây vì trong lời thoại, trang web chúng nghĩa khác.
"""
# ruff: noqa: E501

TABLE = """
# menu chính
trò chơi mới | new game | はじめから; 最初から; ニューゲーム; 新しいゲーム | 새 게임; 새로 시작 | 新游戏; 新遊戲; 开始新游戏; 新的游戏
chơi tiếp | continue game; resume game | つづきから; 続きから; コンティニュー | 이어하기; 이어서 하기 | 继续游戏; 繼續遊戲
tiếp tục | continue; resume | 続ける; つづける; 再開 | 계속; 계속하기 | 继续; 繼續
bắt đầu | start | スタート; 開始; ゲームスタート | 시작; 시작하기; 게임 시작 | 开始; 開始; 开始游戏; 開始遊戲
cài đặt | settings; setting; config | 設定; 環境設定; コンフィグ; システム設定 | 설정; 환경 설정; 환경설정 | 设置; 設定; 设定; 系统设置; 系統設定
tùy chọn | options; option | オプション | 옵션 | 选项; 選項
lưu | save | セーブ; セーブする | 저장; 저장하기 | 保存; 存档; 存檔; 儲存
lưu trò chơi | save game | ゲームをセーブ | 게임 저장 | 保存游戏; 保存遊戲
tải | load | ロード; ロードする | 불러오기 | 加载; 載入
tải bản lưu | load game; load save | データロード | 게임 불러오기 | 读取; 读档; 讀檔; 读取存档; 載入遊戲; 载入游戏
bản lưu | save data | セーブデータ | 저장 데이터; 세이브 데이터 | 存档数据; 存檔資料
đang lưu | saving; autosaving | セーブ中; 保存中 | 저장 중; 저장하는 중 | 保存中; 存档中; 正在保存; 存檔中
đang tải | loading; now loading | ロード中; 読み込み中; ローディング中 | 불러오는 중; 로딩 중; 로딩중 | 加载中; 载入中; 讀取中; 读取中; 正在加载; 載入中
thoát | exit; quit | 終了する | 종료하기 | 退出; 離開
thoát trò chơi | exit game; quit game | ゲーム終了; ゲームを終了; ゲームを終了する; ゲームをやめる | 게임 종료; 게임 나가기 | 退出游戏; 退出遊戲; 結束遊戲; 结束游戏
thoát về màn hình máy tính | exit to desktop; quit to desktop | デスクトップに戻る; デスクトップへ戻る | 바탕화면으로 나가기; 바탕화면으로 | 退出到桌面; 返回桌面; 回到桌面
về màn hình tiêu đề | return to title; back to title; title screen | タイトルに戻る; タイトルへ戻る; タイトルへ; タイトル画面へ | 타이틀로; 타이틀로 돌아가기; 타이틀 화면으로 | 返回标题; 返回標題; 回到标题; 返回标题画面; 回到標題
menu chính | main menu | メインメニュー | 메인 메뉴; 메인메뉴 | 主菜单; 主選單; 主目錄
quay lại | back | 戻る; もどる | 뒤로; 뒤로 가기; 돌아가기 | 返回; 上一页; 上一頁
hủy | cancel | キャンセル; 取り消し | 취소 | 取消
xác nhận | confirm | 決定; 確認; 確定 | 확인; 결정 | 确认; 確認; 确定; 確定
đồng ý | accept; agree | 同意する; 承諾 | 수락; 동의 | 同意; 接受
từ chối | decline; reject | 拒否; 辞退 | 거절 | 拒绝; 拒絕
đóng | close | 閉じる; とじる | 닫기 | 关闭; 關閉
bỏ qua | skip | スキップ | 건너뛰기; 스킵 | 跳过; 跳過
thử lại | retry; try again | リトライ; 再挑戦; やり直す | 다시 시도; 재시도; 다시하기; 재도전 | 重试; 重試; 再试一次; 重新挑战
bắt đầu lại | restart | 最初からやり直す; リスタート | 재시작; 다시 시작 | 重新开始; 重新開始
tạm dừng | pause; paused | ポーズ; 一時停止; ポーズ中 | 일시정지; 일시 정지 | 暂停; 暫停
trợ giúp | - | ヘルプ | 도움말 | 帮助; 幫助; 說明
hướng dẫn | tutorial; how to play | チュートリアル; 遊び方; あそびかた | 튜토리얼; 게임 방법; 플레이 방법 | 教程; 教學; 新手教程; 玩法说明
điều khiển | controls | 操作方法; 操作設定; 操作説明; コントロール | 조작; 조작법; 조작 방법; 컨트롤 | 操作; 操控; 按键设置; 操作说明; 操作設定
ngôn ngữ | language | 言語; 言語設定 | 언어; 언어 설정 | 语言; 語言
âm thanh | sound; audio | サウンド; 音声設定 | 사운드 | 声音; 聲音; 音频; 音效设置
âm lượng | volume | 音量 | 음량; 볼륨 | 音量
nhạc nền | background music | - | 배경음악; 배경 음악 | 背景音乐; 背景音樂
đồ họa | graphics | グラフィック; グラフィックス; 画質 | 그래픽 | 画面设置; 图形; 圖形; 画质; 畫質
độ phân giải | resolution | 解像度 | 해상도 | 分辨率; 解析度
toàn màn hình | fullscreen; full screen | フルスクリーン | 전체 화면; 전체화면 | 全屏; 全螢幕
độ sáng | brightness | 明るさ | 밝기 | 亮度
phụ đề | subtitles | 字幕 | 자막 | 字幕
danh sách làm game | - | クレジット; スタッフロール | 크레딧; 제작진 | 制作人员; 製作人員; 制作名单; 製作名單
bật | - | オン | 켜기; 켬 | 开启; 開啟
tắt | - | オフ | 끄기; 끔 | -
áp dụng | - | 適用; 適用する | 적용; 적용하기 | 应用; 套用
đặt lại | reset | リセット | 초기화 | 重置
mặc định | default | デフォルト; 初期設定 | 기본값; 기본 설정 | 默认; 預設; 默认设置
kết thúc | the end | 終了; おわり | 종료; 끝 | 结束; 結束
mở | open | 開く; ひらく | 열기 | 打开; 打開
tiếp | next | 次へ | 다음 | 下一步; 下一页; 下一頁
# chọn chơi
nhiều người chơi | multiplayer | マルチプレイ; マルチプレイヤー | 멀티플레이; 멀티플레이어 | 多人游戏; 多人遊戲; 多人模式
bộ bài | deck | デッキ | 덱 | 牌组; 牌組; 卡组
chơi đơn | solo | ソロ | 솔로 | -
một người chơi | single player; singleplayer | シングルプレイ; シングルプレイヤー | 싱글플레이; 싱글플레이어; 싱글 플레이 | 单人游戏; 單人遊戲; 单人模式
chế độ cốt truyện | story mode | ストーリーモード | 스토리 모드 | 剧情模式; 劇情模式; 故事模式
độ khó | difficulty | 難易度 | 난이도 | 难度; 難度
rất dễ | very easy | とても易しい; ベリーイージー | 매우 쉬움 | 非常简单; 非常簡單
dễ | easy | イージー; かんたん; 易しい | 쉬움 | 简单; 簡單
thường | normal | ノーマル; ふつう | 보통; 노멀 | 普通
khó | hard | ハード; むずかしい; 難しい | 어려움; 하드 | 困难; 困難
rất khó | very hard | とても難しい; ベリーハード | 매우 어려움 | 非常困难; 非常困難
# màn hình nhân vật
nhân vật | character; characters | キャラクター | 캐릭터 | 角色; 人物
trạng thái | status | ステータス | 상태; 스테이터스 | 状态; 狀態
trang bị | equipment; equip | 装備; 装備する; そうび | 장비; 장착; 장착하기 | 装备; 裝備
tháo ra | unequip; remove equipment | 外す; はずす; 装備を外す | 장착 해제 | 卸下; 卸下装备; 卸下裝備
túi đồ | inventory; bag | インベントリ; 持ち物; もちもの; バッグ | 인벤토리; 가방; 소지품 | 背包; 物品栏; 物品欄; 行囊
vật phẩm | items; item | アイテム; 道具; どうぐ | 아이템 | 物品; 道具
vũ khí | weapon; weapons | 武器; ぶき | 무기 | 武器
giáp | armor; armour | 防具; 鎧; ぼうぐ | 방어구; 갑옷 | 护甲; 防具; 護甲; 盔甲
khiên | shield | 盾 | 방패 | 盾牌; 盾
phụ kiện | accessory; accessories | アクセサリー; 装飾品 | 액세서리; 장신구 | 饰品; 飾品; 配饰
mũ giáp | helmet | 兜; ヘルム | 투구 | 头盔; 頭盔
giày | boots | 靴; ブーツ | 신발; 부츠 | 靴子; 鞋子
kỹ năng | skill; skills | スキル | 스킬 | 技能
cây kỹ năng | skill tree | スキルツリー | 스킬 트리 | 技能树; 技能樹
phép thuật | magic; spells | 魔法; まほう | 마법 | 魔法; 法术; 法術
cấp độ | level | レベル | 레벨 | 等级; 等級
lên cấp | level up | レベルアップ | 레벨 업; 레벨업 | 升级; 升級
điểm kinh nghiệm | experience points | 経験値 | 경험치 | 经验值; 經驗值; 经验
máu | - | ヘルス | 체력 | 生命值; 血量
năng lượng | - | 魔力 | 마나; 마력 | 魔力; 法力; 魔力值; 法力值
sức mạnh | strength | 筋力; ちから; 力 | 힘; 근력 | 力量
sức tấn công | attack power | 攻撃力; こうげきりょく | 공격력 | 攻击力; 攻擊力
phòng thủ | defense; defence | 防御力; 防御; ぼうぎょ; しゅびりょく | 방어력; 방어 | 防御力; 防御; 防禦; 防禦力
nhanh nhẹn | agility | 敏捷; 素早さ; すばやさ; 敏捷性 | 민첩; 민첩성 | 敏捷; 敏捷度
trí tuệ | intelligence | 知力; かしこさ | 지능; 지력 | 智力
may mắn | luck | 運; うんのよさ; 幸運 | 행운 | 幸运; 幸運; 运气
tốc độ | speed | スピード; 速度 | 속도; 스피드 | 速度
thể lực | stamina | スタミナ; 体力 | 스태미나 | 耐力; 体力
chỉ số | stats; attributes | パラメータ; 能力値 | 능력치; 스탯 | 属性; 屬性; 能力值
# trạng thái xấu
trúng độc | poisoned | 毒状態 | 중독 | 中毒
bị choáng | stunned | スタン; 気絶 | 기절; 스턴 | 眩晕; 眩暈; 暈眩
tê liệt | paralyzed; paralysis | 麻痺; まひ | 마비 | 麻痹; 麻痺
đóng băng | - | 凍結 | 빙결; 동결 | 冰冻; 冰凍; 冻结; 凍結
bỏng | - | 火傷; やけど | 화상 | 灼烧; 灼燒; 燒傷
ngủ | - | 睡眠; ねむり | 수면 | 睡眠; 昏睡
chí mạng | critical hit | クリティカル; 会心; 会心の一撃; クリティカルヒット | 치명타; 크리티컬 | 暴击; 暴擊; 会心一击; 會心一擊
hụt | - | - | 빗나감 | 未命中; 落空
sát thương | damage | ダメージ | 피해; 데미지; 대미지 | 伤害; 傷害
hồi phục | recovery; heal | 回復; 回復する; かいふく | 회복; 회복하기 | 恢复; 恢復; 治疗; 治療
# giao chiến, nhiệm vụ
tấn công | attack | 攻撃; たたかう; こうげき | 공격; 공격하기 | 攻击; 攻擊
né tránh | dodge; evade | 回避; 避ける | 회피; 구르기 | 闪避; 閃避; 回避
nhảy | jump | ジャンプ | 점프 | 跳跃; 跳躍
ngồi xuống | crouch | しゃがむ; しゃがみ | 앉기; 웅크리기 | 蹲下
chạy nhanh | sprint | ダッシュ | 질주; 대시; 전력질주 | 冲刺; 衝刺
tương tác | interact | - | 상호작용 | 互动; 互動
xem xét | examine; inspect | 調べる; しらべる | 조사하기 | 查看; 檢視
nhặt | pick up | 拾う; ひろう | 줍기; 획득 | 拾取; 捡起; 撿起
bỏ | discard | 捨てる; すてる | 버리기 | 丢弃; 丟棄; 舍弃
sử dụng | use | 使う; つかう; 使用; 使用する | 사용; 사용하기 | 使用
nhiệm vụ | quest; quests; missions; mission | クエスト; ミッション; 任務 | 퀘스트; 임무; 미션 | 任务; 任務
nhiệm vụ chính | main quest | メインクエスト | 메인 퀘스트 | 主线任务; 主線任務
nhiệm vụ phụ | side quest; side quests | サブクエスト; サイドクエスト | 서브 퀘스트; 사이드 퀘스트 | 支线任务; 支線任務
mục tiêu | objective; objectives | 目標 | 목표 | 目标; 目標
phần thưởng | reward; rewards | 報酬 | 보상 | 奖励; 獎勵
nhận thưởng | claim reward; claim rewards | 受け取る; 報酬を受け取る | 받기; 보상 받기; 수령 | 领取; 領取; 领取奖励; 領取獎勵
hoàn thành | completed; complete | 完了; クリア; 達成 | 완료 | 完成; 已完成
nhận tất cả | claim all; collect all | すべて受け取る; 一括受取 | 모두 받기; 일괄 수령 | 全部领取; 全部領取; 一键领取; 一鍵領取
bản đồ | map | マップ; 地図 | 지도; 맵 | 地图; 地圖
nhật ký | journal | 日誌; 手帳 | 일지; 저널 | 日志; 日誌
bạn bè | friends | フレンド | 친구 | 好友
bang hội | guild | ギルド | 길드 | 公会; 公會; 工會
đội | - | パーティー; パーティ | - | 队伍; 隊伍; 编队; 編隊
kẻ địch | enemy; enemies | 敵; てき | 적 | 敌人; 敵人
trùm | - | - | - | 首领; 首領
chiến thắng | victory; you win; you won | 勝利 | 승리 | 胜利; 勝利
thất bại | defeat; defeated; mission failed | 敗北; 失敗 | 패배; 실패 | 失败; 失敗; 战败
kết thúc trò chơi | game over | ゲームオーバー | 게임 오버 | 游戏结束; 遊戲結束
hồi sinh | respawn; revive | 復活; 復活する; 蘇生 | 부활; 부활하기 | 复活; 復活; 重生
điểm | score | スコア; 得点 | 점수; 스코어 | 得分; 分数; 分數
điểm cao nhất | high score; best score | ハイスコア | 최고 점수; 최고점 | 最高分
xếp hạng | ranking; rankings; leaderboard; leaderboards | ランキング | 랭킹; 순위 | 排行榜; 排名
thành tích | achievements | 実績; トロフィー | 업적; 도전 과제 | 成就
nói chuyện | talk | 話す; はなす | 대화; 대화하기 | 对话; 對話; 交谈; 交談
# mua bán, chế tạo
cửa hàng | shop; store | ショップ; お店; 店 | 상점; 샵 | 商店; 商城
mua | buy; purchase | 買う; かう; 購入; 購入する | 구매; 구입; 구매하기 | 购买; 購買
bán | sell | 売る; うる; 売却 | 판매; 팔기; 판매하기 | 出售; 卖出; 賣出
giá | price | 価格; 値段 | 가격 | 价格; 價格
vàng | gold | ゴールド | 골드 | 金币; 金幣
chế tạo | craft; crafting | クラフト; 製作; 作成 | 제작; 제작하기 | 制作; 製作; 制造
cường hóa | enhance; enhancement | 強化; 強化する | 강화; 강화하기 | 强化; 強化
nâng cấp | upgrade | アップグレード | 업그레이드 | 升阶; 升階
nấu ăn | cooking | 調理 | 요리하기 | 烹饪; 烹飪
thuốc hồi máu | health potion; healing potion | 回復薬; ポーション; かいふくやく | 회복 물약; 체력 물약 | 治疗药水; 生命药水; 治療藥水; 生命藥水
rương báu | treasure chest | 宝箱; たからばこ | 보물상자; 보물 상자 | 宝箱; 寶箱
chìa khóa | - | 鍵; カギ | 열쇠 | 钥匙; 鑰匙
đã khóa | locked | ロック中; 未解放 | 잠김 | 已锁定; 未解锁; 未解鎖; 已鎖定
đã trang bị | equipped | 装備中 | 장착 중; 장착중 | 已装备; 已裝備; 装备中
đã bán hết | sold out | 売り切れ; 完売 | 매진; 품절 | 售罄; 已售完; 售完
bộ sưu tập | collection | コレクション; 図鑑; ずかん | 도감; 컬렉션 | 图鉴; 圖鑑; 收藏
sự kiện | event; events | イベント | 이벤트 | 活动; 活動
tin tức | news | ニュース | 뉴스; 소식 | 新闻; 新聞
thông báo | notices; notice; notifications; announcements | お知らせ | 공지; 공지사항; 알림 | 公告; 通知
hộp thư | mailbox; inbox | メールボックス; プレゼントボックス | 우편함; 우편 | 邮箱; 郵箱; 信箱; 邮件; 郵件
quà tặng | gift; gifts | プレゼント; ギフト | 선물 | 礼物; 禮物; 礼包; 禮包
đăng nhập | log in; login; sign in | ログイン | 로그인 | 登录; 登入
đăng xuất | log out; logout; sign out | ログアウト | 로그아웃 | 登出; 退出登录
tải xuống | download | ダウンロード | 다운로드 | 下载; 下載
cập nhật | update | アップデート; 更新 | 업데이트 | 更新
phiên bản | version | バージョン | 버전 | 版本
hồ sơ | profile | プロフィール | 프로필 | 个人资料; 個人資料
"""
