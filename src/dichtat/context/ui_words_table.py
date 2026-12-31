"""Bảng chữ giao diện game: tiếng Việt | Anh | Nhật | Hàn | Trung (giản thể, phồn thể).

Tự soạn. Danh sách ý cần có tham khảo Polyglot Gamedev (qua agens-no/PolyglotUnity, MIT) và cách
làm của Aashay-Git/yumemiru (MIT). Chỉ ghi chữ không đổi nghĩa khi đứng một mình: "Right", "Miss",
"Health", "Apply" hay ミス không có ở đây vì trong lời thoại, trang web chúng nghĩa khác.
"""
# ruff: noqa: E501

TABLE = """
# menu chính
trò chơi mới | new game | はじめから; 最初から; ニューゲーム; 新しいゲーム | 새 게임; 새로 시작; 새로하기 | 新游戏; 新遊戲; 开始新游戏; 新的游戏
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
thoát | exit; quit | 終了する | 종료하기; 나가기 | 退出; 離開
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
máu | hit points | ヘルス | 체력; 생명력 | 生命值; 血量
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
thất bại | defeat; defeated; mission failed; heist failed | 敗北; 失敗 | 패배; 실패 | 失败; 失敗; 战败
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
# ghép trận
bỏ cuộc | give up; surrender; forfeit | 降参; サレンダー; 降参する | 기권; 항복; 항복하기 | 投降; 认输; 認輸
từ bỏ | - | あきらめる; 諦める | 포기; 포기하기 | 放弃; 放棄
đấu hạng | ranked; ranked match; ranked game | ランクマッチ | 랭크전; 랭크 게임 | 排位赛; 排位賽; 积分赛
đấu thường | casual match; casual game | カジュアルマッチ | 일반전; 일반 게임 | 匹配赛; 休闲模式; 休閒模式
ghép trận nhanh | quick match | クイックマッチ | 빠른 대전 | 快速匹配
chơi nhanh | quick play | クイックプレイ | 빠른 시작; 빠른 플레이 | 快速游戏; 快速遊戲
trận tùy chỉnh | custom match; custom game | カスタムマッチ | 사용자 설정 게임; 커스텀 게임 | 自定义房间; 自訂房間
tìm trận | find match | 対戦相手を探す | 매칭 시작 | 开始匹配; 開始匹配
ghép trận | matchmaking | マッチング | 매칭 | 匹配
đang tìm trận | finding match | マッチング中 | 매칭 중 | 正在匹配; 匹配中
đang tìm đối thủ | searching for opponent | 対戦相手を探しています | 상대 찾는 중 | 寻找对手; 尋找對手; 正在寻找对手
đấu lại | rematch | 再戦 | 재대결 | 再来一局; 再來一局; 再战; 再戰
xem trận | spectate | 観戦; 観戦する | 관전; 관전하기 | 观战; 觀戰
chế độ luyện tập | practice mode; training mode | トレーニングモード; 練習モード | 연습 모드; 훈련 모드 | 练习模式; 練習模式; 训练模式; 訓練模式
tạo phòng | create room | ルーム作成; 部屋を作る | 방 만들기 | 创建房间; 創建房間; 建立房間
vào phòng | join room | ルームに入る; 部屋に入る | 방 참가 | 加入房间; 加入房間
mã phòng | room id | ルームid | 방 번호 | 房间号; 房間號
trận riêng | private match | プライベートマッチ | - | 私人比赛
đấu tự do | - | フリーマッチ | 자유 대전 | 自由对战; 自由對戰
đấu theo phòng | - | ルームマッチ | - | 房间赛
chưa sẵn sàng | not ready | - | - | 未准备; 未準備
đã sẵn sàng | - | 準備完了 | 준비 완료 | 已准备; 已準備
hủy sẵn sàng | cancel ready | 準備解除 | 준비 취소 | 取消准备; 取消準備
hòa | - | 引き分け | 무승부 | 平局; 平手
bạn thua | you lose | - | - | -
đối thủ | opponent | 対戦相手 | - | 对手; 對手
kỷ lục mới | new record | 新記録 | 신기록 | 新纪录; 新紀錄
về sảnh | return to lobby; back to lobby | ロビーに戻る; ロビーへ戻る | 로비로; 로비로 이동 | 返回大厅; 返回大廳
# nhiệm vụ ngày, phần thưởng
nhiệm vụ hằng ngày | daily missions; daily quests; daily mission; daily quest | デイリーミッション; デイリークエスト | 일일 임무; 일일 퀘스트 | 每日任务; 每日任務; 日常任务; 日常任務
nhiệm vụ hằng tuần | weekly missions; weekly quests; weekly mission; weekly quest | ウィークリーミッション; ウィークリークエスト | 주간 임무; 주간 퀘스트 | 每周任务; 每週任務; 周常任务
săn thưởng | bounties | - | 현상금 | 悬赏; 懸賞
nhận | claim | - | - | -
đã nhận | claimed | 受取済み; 受け取り済み | 수령 완료; 획득 완료 | 已领取; 已領取
nhập mã quà | redeem code | シリアルコード; ギフトコード | 쿠폰 입력 | 兑换码; 兌換碼
thưởng đăng nhập | login bonus; login rewards | ログインボーナス | 출석 보상; 출석 체크 | 签到; 簽到; 每日签到; 每日簽到
thưởng hằng ngày | daily bonus; daily reward; daily rewards | デイリーボーナス | 일일 보상 | 每日奖励; 每日獎勵
thưởng qua màn lần đầu | first clear reward; first clear rewards | 初回クリア報酬 | 최초 클리어 보상 | 首通奖励; 首通獎勵
thưởng qua màn | clear reward; clear rewards | クリア報酬 | 클리어 보상 | 通关奖励; 通關獎勵
qua màn | stage clear | ステージクリア | 스테이지 클리어 | 通关; 通關
hoàn thành nhiệm vụ | mission complete; mission completed; mission passed; heist passed; quest complete; mission accomplished | ミッションクリア; クエストクリア; ミッション完了 | 임무 완료; 퀘스트 완료; 미션 완료 | 任务完成; 任務完成
thẻ mùa giải | season pass; battle pass | シーズンパス; バトルパス | 시즌 패스; 배틀 패스; 배틀패스 | 战令; 戰令
# đội hình, nuôi nhân vật
đội hình | party setup | 編成; パーティ編成; パーティー編成; チーム編成 | 편성; 파티 편성; 팀 편성 | 阵容; 陣容; 编队设置
tự xếp đội hình | auto formation | 自動編成; おまかせ編成 | 자동 편성 | 一键上阵; 一鍵上陣; 自动编队
tự động đánh | auto battle; auto-battle | オートバトル; 自動戦闘 | 자동 전투 | 自动战斗; 自動戰鬥
càn quét | - | - | 소탕; 소탕하기 | 扫荡; 掃蕩
tăng tốc độ | - | 倍速 | - | -
bồi dưỡng | - | 育成 | 육성 | 养成; 養成; 培养; 培養
đột phá giới hạn | limit break | 限界上限解放 | 한계 돌파; 초월 | 界限突破
thức tỉnh | awakening | 覚醒 | 각성 | 觉醒; 覺醒
tăng sao | - | - | - | 升星
tiến cấp | - | - | 승급 | 进阶; 進階
ghép | - | 合成 | 합성; 합성하기 | 合成
phân giải | dismantle; disassemble; salvage | 分解 | 분해; 분해하기 | 分解
rèn | forge; reforge | 鍛造 | 제련 | 锻造; 鍛造
thợ rèn | blacksmith | 鍛冶屋 | 대장간; 대장장이 | 铁匠铺; 鐵匠鋪; 铁匠; 鐵匠
phù phép | enchant | エンチャント | 인챈트; 마법 부여 | 附魔
nung chảy | smelting | 精錬 | - | 冶炼; 冶煉
giả kim | - | 錬金 | 연금술 | 炼金; 煉金
điều chế | - | 調合 | - | 调配
khảm | - | - | - | 镶嵌; 鑲嵌
tẩy luyện | - | - | - | 洗练; 洗煉
đổi trang bị | - | 装備変更 | 장비 변경 | 更换装备; 更換裝備
tháo trang bị | - | 装備解除 | 장비 해제; 장착해제 | -
mặc vào | - | - | 착용; 착용하기 | 穿戴
mặc nhanh | - | おすすめ装備 | 자동 장착 | 一键装备; 一鍵裝備
bộ trang bị | loadout; loadouts | - | - | -
độ bền | durability | 耐久度; 耐久 | 내구도 | 耐久度; 耐久
sửa chữa | repair | 修理; 修理する | 수리; 수리하기 | 修理
sửa tất cả | repair all | すべて修理 | 모두 수리; 전체 수리 | 全部修理
bán tất cả | sell all | すべて売る; すべて売却 | 모두 판매 | 全部出售; 全部賣出
mua lại | buy back | 買い戻し | 재구매 | 回购; 回購
kho đồ | stash | 倉庫 | 창고; 보관함 | 仓库; 倉庫
ô dùng nhanh | quick slot; quick slots; hotbar | クイックスロット | 퀵슬롯; 퀵 슬롯 | 快捷栏; 快捷欄
danh hiệu | - | 称号 | 칭호 | 称号; 稱號
thành tích đấu | - | 戦績 | 전적 | 战绩; 戰績
# chỉ số
tỉ lệ chí mạng | critical rate; crit rate; crit chance; critical chance | 会心率; クリティカル率; クリ率 | 치명타 확률; 크리티컬 확률; 치확 | 暴击率; 暴擊率
sát thương chí mạng | critical damage; crit damage; crit dmg | 会心ダメージ; クリティカルダメージ | 치명타 피해; 크리티컬 피해; 치명타 피해량 | 暴击伤害; 暴擊傷害
tốc độ đánh | attack speed | 攻撃速度 | 공격 속도 | 攻击速度; 攻擊速度; 攻速
tốc độ di chuyển | movement speed; move speed | 移動速度 | 이동 속도 | 移动速度; 移動速度; 移速
xuyên giáp | armor penetration | 防御貫通 | 방어 관통; 방어구 관통력 | 护甲穿透; 護甲穿透; 穿甲
hút máu | lifesteal; life steal | - | 흡혈; 생명력 흡수 | 吸血
kháng tính | resistances | 耐性 | 저항력 | 抗性
kháng lửa | fire resistance | 火耐性; 炎耐性 | 화염 저항 | 火焰抗性; 火抗
điểm yếu | - | 弱点 | 약점 | 弱点; 弱點
tỉ lệ chính xác | - | 命中率 | 명중률 | 命中率
tỉ lệ né | - | 回避率 | 회피율 | 闪避率; 閃避率
trạng thái bất lợi | debuffs | 状態異常; デバフ | 상태 이상; 상태이상; 디버프 | 异常状态; 異常狀態; 减益
hóa đá | petrified | 石化 | 석화 | 石化
hồi chiêu | cooldown | クールタイム; クールダウン | 재사용 대기시간; 재사용 대기 시간; 쿨타임 | 冷却时间; 冷卻時間; 冷却
giảm hồi chiêu | cooldown reduction | - | 쿨타임 감소; 재사용 대기시간 감소 | 冷却缩减; 冷卻縮減
mana tiêu hao | mana cost; mp cost | 消費mp | 마나 소모; 소모 마나 | 法力消耗; 魔力消耗
chiêu cuối | ultimate skill; ultimate ability | 奥義; 必殺技; 必殺わざ | 궁극기; 필살기 | 大招; 必杀技; 必殺技; 终极技能; 絕招
đánh thường | normal attack; basic attack | 通常攻撃 | 일반 공격; 기본 공격; 평타 | 普通攻击; 普通攻擊; 普攻
kỹ năng bị động | passive skills; passive skill | パッシブスキル | 패시브 스킬; 패시브 | 被动技能; 被動技能
kỹ năng chủ động | active skills; active skill | アクティブスキル | 액티브 스킬 | 主动技能; 主動技能
điểm kỹ năng | skill points; skill point | スキルポイント | 스킬 포인트 | 技能点; 技能點
cấp tối đa | max level; level cap | 最大レベル | 최대 레벨; 만렙 | 满级; 滿級; 最高等级
thời gian còn lại | time remaining; time left | 残り時間 | 남은 시간 | 剩余时间; 剩餘時間
giới hạn thời gian | time limit | 制限時間 | 제한 시간 | 时间限制; 時間限制
# bản đồ, thế giới
dịch chuyển nhanh | fast travel | ファストトラベル | 빠른 이동 | 快速旅行; 快速移动; 快速移動
điểm dịch chuyển | - | ワープポイント | 순간이동 지점 | 传送点; 傳送點
bản đồ thế giới | world map | ワールドマップ; 世界地図 | 월드맵; 월드 맵; 세계 지도 | 世界地图; 世界地圖
điểm lưu | checkpoint | チェックポイント; セーブポイント | 체크포인트; 저장 지점 | 检查点; 檢查點; 存档点; 存檔點
điểm lưu gần nhất | last checkpoint | - | 마지막 체크포인트 | 上一个检查点
sổ quái vật | bestiary | モンスター図鑑; 魔物図鑑 | 몬스터 도감 | 怪物图鉴; 怪物圖鑑
theo dõi nhiệm vụ | track quest | - | 퀘스트 추적 | 追踪任务; 追蹤任務
bỏ theo dõi | untrack; untrack quest | - | 추적 해제 | 取消追踪; 取消追蹤
hủy nhiệm vụ | abandon quest | クエスト破棄 | 퀘스트 포기 | 放弃任务; 放棄任務
nhận nhiệm vụ | accept quest | クエスト受注; クエストを受ける | 퀘스트 수락 | 接取; 接取任务; 接受任务; 接受任務
điểm đến | - | 目的地 | 목적지 | 目的地
cứ điểm | - | 拠点 | 거점 | 据点; 據點
tiêu diệt | - | 討伐 | 토벌; 처치 | 讨伐; 討伐
thu thập | - | 採集 | 채집 | 采集; 採集
# bài
nghĩa địa | graveyard; cemetery | 墓地 | 묘지 | 墓地
bài trên tay | - | 手札 | 손패 | 手牌
chồng bài | - | 山札 | - | 牌库; 牌庫
bị trục xuất | banished | - | - | -
bộ bài chính | main deck | メインデッキ | 메인 덱 | 主卡组; 主牌組
bộ bài phụ | extra deck | エクストラデッキ; exデッキ | 엑스트라 덱 | 额外卡组; 額外牌組
danh sách bộ bài | deck list | デッキ一覧; デッキリスト | 덱 목록 | 卡组列表; 牌組列表
sửa bộ bài | edit deck; deck builder | デッキ編集; デッキ構築; デッキ編成 | 덱 편집; 덱 구성 | 编辑卡组; 編輯牌組
danh sách bài | card list | カード一覧; カードリスト | 카드 목록 | 卡牌列表; 卡片列表
gói bài | card pack; card packs; booster pack; booster packs | カードパック; ブースターパック | 카드 팩; 카드팩 | 卡包; 補充包
chế tạo bài | - | カード生成 | 카드 생성 | -
phân giải bài | - | カード分解 | 카드 분해 | -
giai đoạn rút bài | draw phase | ドローフェイズ | 드로우 페이즈 | 抽卡阶段; 抽牌階段
giai đoạn chuẩn bị | standby phase | スタンバイフェイズ | 스탠바이 페이즈 | 准备阶段; 準備階段
giai đoạn chính | main phase | メインフェイズ | 메인 페이즈 | 主要阶段; 主要階段
giai đoạn chiến đấu | battle phase | バトルフェイズ | 배틀 페이즈 | 战斗阶段; 戰鬥階段
giai đoạn kết thúc | end phase | エンドフェイズ | 엔드 페이즈 | 结束阶段; 結束階段
triệu hồi thường | normal summon | 通常召喚 | 일반 소환 | 通常召唤; 通常召喚
triệu hồi đặc biệt | special summon | 特殊召喚 | 특수 소환 | 特殊召唤; 特殊召喚
triệu hồi hiến tế | tribute summon | アドバンス召喚 | 어드밴스 소환 | 上级召唤; 上級召喚
kích hoạt | activate | 発動; 発動する | 발동; 발동하기 | 发动; 發動
tuyên bố tấn công | - | 攻撃宣言 | 공격 선언 | 攻击宣言; 攻擊宣言
lượt của bạn | your turn | 自分のターン; あなたのターン | 내 턴; 나의 턴 | 我的回合; 你的回合
lượt đối thủ | opponent's turn; opponent’s turn; enemy turn | 相手のターン; 相手ターン | 상대 턴; 상대의 턴; 상대방 턴 | 对方回合; 對方回合; 对手回合; 對手回合
kết thúc lượt | end turn | ターン終了; ターンエンド | 턴 종료; 턴 엔드 | 结束回合; 結束回合
đi trước | - | 先攻 | 선공 | 先手; 先攻
đi sau | - | 後攻 | 후공 | 后手; 後手; 后攻; 後攻
tung đồng xu | coin toss | コイントス | 동전 던지기 | 抛硬币; 擲硬幣
# gacha, cửa hàng
quay gacha | - | ガチャ; ガチャを引く | 뽑기; 가챠 | 抽卡; 扭蛋
quay 10 lần | - | 10連ガチャ; 10連 | 10회 소환; 10회 뽑기; 10연차 | 十连抽; 十連抽; 十连
quay 1 lần | - | 単発ガチャ; 単発 | 1회 소환; 1회 뽑기 | 单抽; 單抽
triệu hồi | summon | 召喚; 召喚する | 소환; 소환하기 | 召唤; 召喚
tỉ lệ ra | drop rates; drop rate | 排出率; 提供割合 | 확률 정보 | 概率公示; 掉落率
bảo hiểm quay | - | - | - | 保底
có hạn | limited time; limited-time | 期間限定 | 기간 한정 | 限时; 限時; 限定
cách nhận | - | 入手方法 | 획득처; 획득 방법 | 获取途径; 獲取途徑; 获取方式
số đang có | - | 所持数 | 보유 수량; 보유량 | 持有数量; 持有數量
tiền đang có | - | 所持金 | 소지금 | -
đang có | - | - | 보유; 보유 중 | 拥有; 擁有; 已拥有; 已擁有
nơi đổi đồ | - | 交換所 | 교환소 | 兑换商店; 兌換商店
đổi | redeem | 交換; 交換する | 교환; 교환하기 | 兑换; 兌換
nạp tiền | top up | - | - | 充值; 儲值
nạp lần đầu | - | - | 첫 충전 | 首充
hết hàng | out of stock | 在庫切れ; 品切れ | 품절됨 | 缺货; 缺貨
quà miễn phí | free gift | - | 무료 선물 | 免费礼物
xem quảng cáo | watch ad; watch ads | 広告を見る | 광고 보기 | 观看广告; 觀看廣告
khôi phục giao dịch mua | restore purchases | 購入を復元 | 구매 복원 | 恢复购买; 恢復購買
# kết nối, tài khoản
chạm để bắt đầu | tap to start; touch to start | タップしてスタート; タッチしてスタート; タップして開始 | 터치하여 시작 | 点击开始; 點擊開始; 触摸开始
chạm vào màn hình | tap the screen; touch the screen | 画面をタップ; 画面をタップしてください; 画面をタッチしてください | 화면을 터치하세요; 화면을 터치해 주세요 | 点击屏幕; 點擊螢幕
chạm để tiếp tục | tap to continue; touch to continue | タップして続行 | 터치하여 계속 | 点击任意处继续; 點擊任意處繼續; 点击继续
nhấn phím bất kỳ | press any key | - | 아무 키나 누르세요 | 按任意键; 按任意鍵; 按任意键继续; 按任意鍵繼續
nhấn nút bất kỳ | press any button | ボタンを押してください | 아무 버튼이나 누르세요 | -
đang kết nối | connecting | 接続中; 通信中 | 연결 중; 접속 중 | 连接中; 連接中; 連線中
đang kết nối lại | reconnecting | 再接続中 | 재접속 중; 재연결 중 | 重新连接中; 重新連線中
kết nối lại | reconnect | 再接続 | 재접속; 재연결 | 重新连接; 重新連線; 断线重连; 斷線重連
mất kết nối | connection lost; disconnected | 接続が切れました | 연결 끊김 | 连接中断; 連線中斷; 已断开连接
lỗi kết nối | connection error; network error | 通信エラー; 接続エラー | 통신 오류; 연결 오류; 네트워크 오류 | 网络错误; 網路錯誤; 连接错误
bảo trì máy chủ | server maintenance | メンテナンス; メンテナンス中 | 서버 점검; 점검 중 | 维护; 維護; 维护中; 維護中; 服务器维护; 伺服器維護
đang tải xuống | downloading | ダウンロード中 | 다운로드 중 | 下载中; 下載中; 正在下载
tải xong | download complete | ダウンロード完了 | 다운로드 완료 | 下载完成; 下載完成
có bản cập nhật | update available | - | 업데이트 가능 | 有可用更新
liên kết tài khoản | link account; account linking | アカウント連携; データ連携 | 계정 연동 | 绑定账号; 綁定帳號
chuyển dữ liệu | data transfer | データ引き継ぎ; 引き継ぎ; データ引継ぎ | 데이터 이전; 데이터 연동 | -
điều khoản dịch vụ | terms of service; terms of use | 利用規約 | 이용약관; 이용 약관 | 服务条款; 服務條款; 用户协议; 用戶協議
chính sách quyền riêng tư | privacy policy | プライバシーポリシー | 개인정보 처리방침; 개인정보처리방침 | 隐私政策; 隱私政策
nội dung cập nhật | patch notes | アップデート内容; パッチノート | 패치 노트; 패치노트 | 更新说明; 更新說明; 更新日志
# bạn bè, bang hội
kết bạn | add friend; add friends | フレンド追加; フレンドになる | 친구 추가 | 加好友; 添加好友; 新增好友
lời mời kết bạn | friend request; friend requests | フレンド申請; フレンドリクエスト | 친구 요청; 친구 신청 | 好友申请; 好友申請; 好友请求
mời | invite | 招待; 招待する; 誘う | 초대; 초대하기 | 邀请; 邀請
mời vào đội | invite to party | パーティーに招待; パーティに招待 | 파티 초대 | 邀请组队; 邀請組隊
rời đội | leave party | パーティーを抜ける; パーティを抜ける | 파티 탈퇴; 파티 나가기 | 退出队伍; 退出隊伍
đuổi khỏi đội | - | - | 추방; 추방하기 | 踢出; 踢出队伍; 踢出隊伍
chặn người chơi | block player | - | 플레이어 차단 | 屏蔽玩家
báo cáo người chơi | report player | - | 플레이어 신고 | 举报玩家; 檢舉玩家
chơi chéo nền tảng | crossplay; cross-play | クロスプレイ | 크로스플레이 | 跨平台联机; 跨平台遊玩
# cài đặt thêm
phím tắt | keybinds; key bindings; keybindings; hotkeys | キー設定; キーコンフィグ; キー割り当て | 단축키; 키 설정 | 按鍵設定; 键位设置; 键位; 快捷键; 快捷鍵
độ nhạy | sensitivity | 感度 | 감도 | 灵敏度; 靈敏度
độ nhạy chuột | mouse sensitivity | マウス感度 | 마우스 감도 | 鼠标灵敏度; 滑鼠靈敏度
đảo trục y | invert y-axis; invert y axis; invert y | y軸反転 | y축 반전 | 反转y轴; 反轉y軸
góc nhìn | field of view; fov | 視野角 | 시야각 | 视场角
nhòe chuyển động | motion blur | モーションブラー | 모션 블러 | 动态模糊; 動態模糊
đồng bộ dọc | v-sync; vsync; vertical sync | 垂直同期 | 수직 동기화; 수직동기화 | 垂直同步
giới hạn khung hình | frame rate limit; fps limit; max fps | フレームレート制限 | 프레임 제한 | 帧率限制; 幀率限制; 帧数限制
tầm nhìn xa | draw distance; view distance | 描画距離 | 시야 거리 | 可视距离; 視距; 视距
chất lượng bóng | shadow quality | 影の品質; シャドウ品質 | 그림자 품질 | 阴影质量; 陰影品質
chất lượng vân bề mặt | texture quality | テクスチャ品質; テクスチャ | 텍스처 품질 | 纹理质量; 紋理品質; 贴图质量
khử răng cưa | anti-aliasing; antialiasing | アンチエイリアス; アンチエイリアシング | 안티앨리어싱; 안티 앨리어싱 | 抗锯齿; 反鋸齒; 抗鋸齒
chế độ mù màu | colorblind mode; color blind mode | 色覚サポート | 색약 모드; 색맹 모드 | 色盲模式
tốc độ chữ | text speed | 文字速度; 文字表示速度; テキスト速度 | 텍스트 속도; 글자 속도 | 文字速度; 文本速度
cài đặt màn hình | display settings | 画面設定; ディスプレイ設定 | 화면 설정; 디스플레이 설정 | 显示设置; 顯示設定
chế độ cửa sổ | windowed; windowed mode | ウィンドウモード | 창 모드; 창모드 | 窗口化; 视窗化; 視窗模式; 窗口模式
tự động lưu | autosave; auto-save; auto save | オートセーブ; 自動セーブ | 자동 저장 | 自动存档; 自動存檔; 自动保存; 自動儲存
lưu nhanh | quick save; quicksave | クイックセーブ | 빠른 저장 | 快速存档; 快速存檔; 快速保存
tải nhanh | quick load; quickload | クイックロード | 빠른 불러오기 | 快速读档; 快速讀檔; 快速读取
lưu thủ công | manual save | 手動セーブ | 수동 저장 | 手动存档; 手動存檔
xóa bản lưu | delete save | データ削除; セーブデータを削除; セーブデータ削除 | 저장 데이터 삭제 | 删除存档; 刪除存檔
ghi đè bản lưu | overwrite save | 上書きセーブ | 덮어쓰기 저장 | 覆盖存档; 覆蓋存檔
lưu và thoát | save and quit; save and exit; save & quit; save & exit | セーブして終了; 保存して終了 | 저장하고 종료; 저장 후 종료 | 保存并退出; 儲存並離開
về menu | return to menu; back to menu; return to main menu; back to main menu | メニューに戻る; メニューへ戻る; メインメニューに戻る | 메뉴로 돌아가기; 메인 메뉴로 | 返回菜单; 返回主菜单; 返回主選單; 返回選單
chơi lại nhiệm vụ | restart mission | ミッションをやり直す | 임무 재시작 | 重新开始任务; 重新開始任務
gửi | submit | - | 제출 | 提交
# vòng 79: chiến đấu, túi đồ, nhiệm vụ, phòng chơi
đánh nhẹ | light attack | 弱攻撃 | 약공격; 약 공격 | 轻攻击; 輕攻擊
đánh mạnh | heavy attack; strong attack | 強攻撃 | 강공격; 강 공격 | 重攻击; 重攻擊
đòn tụ lực | charge attack; charged attack | 溜め攻撃; ため攻撃 | 차지 공격; 차징 공격 | 蓄力攻击; 蓄力攻擊
đánh tầm xa | ranged attack | 遠距離攻撃 | 원거리 공격 | 远程攻击; 遠程攻擊
đánh cận chiến | melee attack | 近接攻撃 | 근접 공격 | 近战攻击; 近戰攻擊
vũ khí cận chiến | melee weapon; melee weapons | 近接武器 | 근접 무기 | 近战武器; 近戰武器
vũ khí tầm xa | ranged weapon; ranged weapons | 遠距離武器; 遠隔武器 | 원거리 무기 | 远程武器; 遠程武器
vũ khí chính | primary weapon; main weapon | メイン武器; メインウェポン | 주무기; 주 무기 | 主武器
vũ khí phụ | secondary weapon; sub weapon | サブ武器; サブウェポン | 보조무기; 보조 무기 | 副武器
cất vũ khí | sheathe weapon; holster weapon | 武器をしまう; 納刀 | 무기 넣기 | 收起武器
đổi vũ khí | switch weapon; swap weapon; change weapon; switch weapons | 武器切替; 武器切り替え; 武器変更 | 무기 교체; 무기 변경 | 切换武器; 切換武器; 更换武器
nạp đạn | reload weapon | リロード | 재장전 | 换弹; 換彈
hết đạn | out of ammo; no ammo | 弾切れ | 탄약 부족 | 弹药耗尽; 彈藥耗盡
bắn trúng đầu | headshot | ヘッドショット | 헤드샷 | 爆头; 爆頭
chuỗi hạ gục | kill streak; killstreak | キルストリーク; 連続キル | 연속 처치; 연속 킬 | 连杀; 連殺; 连续击杀; 連續擊殺
hỗ trợ hạ gục | - | - | - | 助攻
hạ gục kép | double kill | ダブルキル | 더블 킬; 더블킬 | 双杀; 雙殺
chí mạng | critical strike | - | 크리티컬 히트 | -
tỉ lệ né | evasion rate; dodge chance; dodge rate | - | - | -
tỉ lệ chính xác | hit rate; accuracy rate | - | 적중률 | -
né tránh | evasion | - | - | -
tốc độ di chuyển | - | - | 이동속도 | -
tốc độ đánh | - | - | 공격속도 | -
sát thương chí mạng | - | - | 크리티컬 데미지 | 爆伤
tỉ lệ chí mạng | critical hit rate; critical hit chance | - | 치명타율 | -
sát thương theo thời gian | damage over time | 継続ダメージ; 持続ダメージ | 지속 피해; 지속 데미지 | 持续伤害; 持續傷害
sát thương diện rộng | area damage; splash damage | 範囲ダメージ | 범위 피해; 광역 피해 | 范围伤害; 範圍傷害
phạm vi tác dụng | area of effect; effect radius | 効果範囲 | 효과 범위 | 作用范围; 作用範圍
khống chế | crowd control | - | 군중 제어 | 控制效果; 群体控制
hiệu ứng trạng thái | status effect; status effects | 状態変化 | 상태 효과 | 状态效果; 狀態效果
trạng thái bất lợi | status ailment; status ailments; debuff | - | - | 減益
hồi chiêu | cooldown time | - | 쿨다운 | -
hồi mana | mana regen; mana regeneration | mp回復; mp自動回復 | 마나 재생; 마나 회복 | 法力回复; 法力恢復
hồi máu | health regen; health regeneration; hp regen; hp recovery | hp回復; 体力回復 | 체력 회복; 체력 재생; hp 회복 | 生命回复; 生命恢復; 回血
thuốc hồi máu | hp potion | hpポーション; 回復ポーション | hp 물약; 체력 포션 | 血瓶
bình mana | mana potion; mp potion | マナポーション; mpポーション | 마나 물약; 마나 포션; mp 물약 | 法力药水; 法力藥水; 蓝瓶
túi đồ đầy | inventory full; inventory is full | - | 인벤토리가 가득 찼습니다 | 背包已满; 背包已滿
ô túi đồ | inventory slot; inventory slots | - | 인벤토리 칸 | 背包格子
ô lưu | save slot; save slots | セーブスロット | 저장 슬롯; 세이브 슬롯 | 存档位; 存檔欄位
điểm lưu | save point | - | 세이브 포인트 | -
tải điểm lưu gần nhất | load last checkpoint; load checkpoint | チェックポイントから再開 | 마지막 체크포인트 불러오기 | 读取检查点
bỏ vật phẩm | drop item | アイテムを捨てる | 아이템 버리기 | 丢弃物品; 丟棄物品
vật phẩm hiếm | rare item; rare items; rare drop | レアアイテム; レアドロップ | 희귀 아이템; 레어 아이템 | 稀有物品; 稀有掉落
hiệu ứng bộ | set bonus; set effect | セット効果 | 세트 효과 | 套装效果; 套裝效果
thưởng kinh nghiệm | xp bonus; exp bonus; bonus xp; bonus exp | 経験値ボーナス | 경험치 보너스 | 经验加成; 經驗加成
nhân đôi kinh nghiệm | double xp; double exp | 経験値2倍; 経験値二倍 | 경험치 2배 | 双倍经验; 雙倍經驗
thưởng đăng nhập | daily login bonus; login reward | ログボ | 로그인 보상; 접속 보상; 출석 보너스 | 登录奖励; 登入獎勵; 签到奖励; 簽到獎勵
nhật ký nhiệm vụ | quest log; quest journal; mission log | クエストログ | 퀘스트 일지; 퀘스트 목록 | 任务日志; 任務日誌
người giao nhiệm vụ | quest giver | クエスト依頼人 | - | 任务发布人
nhiệm vụ đang làm | active quests; active quest; current quest; tracked quest | 進行中のクエスト; 受注中のクエスト | 진행 중인 퀘스트; 진행중인 퀘스트 | 进行中的任务; 進行中的任務
theo dõi nhiệm vụ | - | クエストを追跡 | - | -
nhận nhiệm vụ | - | - | - | 领取任务
nhiệm vụ tiêu diệt | hunt quest | 討伐クエスト; 討伐依頼 | 토벌 퀘스트; 토벌 의뢰 | 讨伐任务; 討伐任務
độ khó | difficulty level | - | - | -
cạy khóa | lockpick; pick lock; lockpicking | ピッキング | 자물쇠 따기 | 撬锁; 撬鎖
mức truy nã | wanted level | 手配度; 指名手配度 | 수배 레벨; 수배 등급 | 通缉等级; 通緝等級
xuống thú cưỡi | dismount | - | 탈것에서 내리기 | 下马; 下坐骑
gọi thú cưỡi | summon mount; call mount | マウントを呼ぶ | 탈것 소환 | 召唤坐骑; 召喚坐騎
dịch chuyển nhanh | - | - | - | 快速傳送
điểm hồi sinh | spawn point; respawn point | リスポーン地点; スポーン地点; 復活地点 | 부활 지점; 리스폰 지점; 스폰 지점 | 复活点; 復活點; 重生点; 重生點
trò chơi mới+ | new game plus; new game+ | 強くてニューゲーム | 새 게임 플러스; 새 게임+ | 新游戏+; 新遊戲+; 多周目
nhấn giữ để nói | push to talk; push-to-talk; hold to talk | プッシュトゥトーク | 눌러서 말하기 | 按键说话; 按住说话; 按鍵發話
tắt tiếng tất cả | mute all | 全員ミュート | 모두 음소거; 전체 음소거 | 全部静音; 全部靜音; 屏蔽所有人
đuổi người chơi | kick player | プレイヤーをキック | 플레이어 추방; 강퇴 | 踢出玩家
báo cáo người chơi | - | プレイヤーを通報; プレイヤーを報告 | - | -
đấu hạng | ranked mode; ranked play | ランク戦 | 경쟁전 | 天梯赛
đấu thường | unranked match | - | - | -
tìm trận | - | - | 매치 찾기; 게임 찾기 | 匹配对战; 開始配對
chủ phòng | - | ルームマスター | 방장 | 房主
rời đội | leave team | パーティー脱退 | - | 离开队伍; 離開隊伍
mời vào đội | party invite; party invitation | パーティー招待 | - | 组队邀请; 組隊邀請
đội trưởng | party leader | パーティーリーダー | 파티장 | -
điểm kỹ năng | - | - | 스킬포인트 | 技能点数
cây kỹ năng | talent tree | - | 스킬트리 | 天赋树
kỹ năng bị động | - | 常時発動スキル | - | -
chiêu cuối | - | - | - | 終極技能
sinh vật triệu hồi | summoned creature | 召喚獣 | 소환수 | 召唤兽; 召喚獸; 召唤物
phòng đã đầy | session full; lobby full; server full | - | - | -
đã gửi lời mời | invite sent; invitation sent | - | - | -
lưu thành công | save successful; saving successful | - | - | -
"""
