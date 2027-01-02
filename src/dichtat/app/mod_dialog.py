"""Hộp thoại chọn game Unity hay Ren'Py để cài hoặc gỡ mod dịch chữ."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from dichtat.app import game_mod, renpy_mod, unity_games
from dichtat.app.renpy_mod import RenpyGame
from dichtat.app.unity_games import UnityGame

LANGS = (
    ("en", "Tiếng Anh"),
    ("ja", "Tiếng Nhật"),
    ("ko", "Tiếng Hàn"),
    ("zh", "Tiếng Trung giản thể"),
    ("zh-tw", "Tiếng Trung phồn thể"),
)
Game = UnityGame | RenpyGame
_ROLE = Qt.ItemDataRole.UserRole


def _is_master_duel(game: Game) -> bool:
    return game.name == game_mod.GAME


def inspect(folder: Path) -> Game | None:
    return renpy_mod.inspect(folder) or unity_games.inspect(folder)


def find_games(steam: Path | None) -> list[Game]:
    found: list[Game] = []
    for library in unity_games.steam_libraries(steam):
        try:
            folders = list((library / "steamapps" / "common").iterdir())
        except OSError:
            continue
        found += [game for folder in folders if (game := inspect(folder)) is not None]
    return found


class ModDialog(QDialog):
    """`controller` cần install_game(game, lang), remove_game(key) và tín hiệu mod_changed."""

    _found = Signal(list)

    def __init__(self, controller, parent: QWidget | None = None) -> None:  # noqa: ANN001
        super().__init__(parent)
        self._controller = controller
        self._games: dict[str, Game] = {}
        self.setWindowTitle("Cài mod dịch vào game")
        self.setMinimumSize(520, 420)

        intro = QLabel(
            "Chữ được dịch ngay trong game, không cần đè lên màn hình. Dùng cho game Unity "
            "và Ren'Py. Nên dùng với game chơi đơn: game online có thể khoá tài khoản vì mod."
        )
        intro.setWordWrap(True)
        self.list = QListWidget()
        self.list.currentItemChanged.connect(self._on_pick)
        self.lang = QComboBox()
        for code, name in LANGS:
            self.lang.addItem(name, code)
        self.folder_button = QPushButton("Chọn thư mục game...")
        self.folder_button.clicked.connect(self._pick_folder)
        self.action_button = QPushButton("Cài mod")
        self.action_button.clicked.connect(self._act)
        self.note = QLabel("Đang tìm game trong Steam...")
        self.note.setWordWrap(True)

        row = QHBoxLayout()
        row.addWidget(QLabel("Chữ trong game là"))
        row.addWidget(self.lang, 1)
        row.addWidget(self.folder_button)
        row.addWidget(self.action_button)
        layout = QVBoxLayout(self)
        layout.addWidget(intro)
        layout.addWidget(self.list, 1)
        layout.addLayout(row)
        layout.addWidget(self.note)

        self._found.connect(self._on_found)
        controller.mod_changed.connect(self._on_changed)
        self._refresh()
        threading.Thread(target=self._search, daemon=True).start()

    def _search(self) -> None:
        games = find_games(game_mod.steam_dir())
        try:
            self._found.emit(games)
        except RuntimeError:  # hộp thoại đã đóng
            pass

    def _on_found(self, games: list[Game]) -> None:
        for game in games:
            if not _is_master_duel(game):
                self._games.setdefault(game.key, game)
        self.note.setText(
            ""
            if self._games
            else "Không thấy game nào cài được mod trong Steam. Game ngoài Steam: chọn thư mục"
        )
        self._refresh()

    def _refresh(self, pick: str = "") -> None:
        item = self.list.currentItem()
        pick = pick or (item.data(_ROLE) if item else "")
        installed = game_mod.installed_mods()
        names = {k: g.name for k, g in self._games.items()}
        names |= {k: m.name for k, m in installed.items() if k != game_mod.MASTER_DUEL}
        self.list.clear()
        for key, name in sorted(names.items(), key=lambda kv: kv[1].lower()):
            game = self._games.get(key)
            state = ""
            if key in installed:
                state = "  (đã cài mod)"
            elif game is not None and game.blocked:
                state = f"  (không cài được: {game.blocked})"
            row = QListWidgetItem(name + state)
            row.setData(_ROLE, key)
            self.list.addItem(row)
            if key == pick:
                self.list.setCurrentItem(row)
        self._on_pick()

    def _on_pick(self, *_: object) -> None:
        item = self.list.currentItem()
        key = item.data(_ROLE) if item else ""
        mod = game_mod.installed_mods().get(key)
        game = self._games.get(key)
        if mod is not None:
            self.lang.setCurrentIndex(self.lang.findData(mod.lang))
        self.lang.setEnabled(mod is None)
        self.action_button.setText("Gỡ mod" if mod is not None else "Cài mod")
        self.action_button.setEnabled(mod is not None or (game is not None and not game.blocked))

    def _pick_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Chọn thư mục có tệp .exe của game")
        if folder:
            self.add_folder(Path(folder))

    def add_folder(self, folder: Path) -> None:
        game = inspect(folder)
        if game is None:
            self.note.setText("Thư mục này không phải game Unity hay Ren'Py")
        elif _is_master_duel(game):
            self.note.setText("Master Duel có mục cài riêng ở biểu tượng dưới khay")
        else:
            self._games[game.key] = game
            self.note.setText("")
            self._refresh(game.key)

    def _act(self) -> None:
        item = self.list.currentItem()
        if item is None:
            return
        key = item.data(_ROLE)
        mod = game_mod.installed_mods().get(key)
        if mod is not None:
            if self._confirm(
                f"Gỡ mod khỏi {mod.name}?\n\n"
                f"Các mục bị xoá: {', '.join(mod.added)}. Mod khác để trong đó cũng mất."
            ):
                self._start("Đang gỡ mod...")
                self._controller.remove_game(key)
            return
        game = self._games[key]
        if isinstance(game, RenpyGame):
            ask = f"Thêm một tệp mod vào thư mục {game.name}?"
        else:
            size = sum(p.size for p in game_mod.packages_for(game)) / 1e6
            ask = f"Tải mod ({size:.0f} MB) rồi thêm vào thư mục {game.name}?"
        if self._confirm(
            f"{ask}\n\n"
            "Lần đầu dùng một ngôn ngữ thì tải thêm model dịch. Nếu đây là game online, tài khoản "
            "có thể bị khoá."
        ):
            self._start("Đang tải và cài mod...")
            self._controller.install_game(game, self.lang.currentData())

    def _start(self, note: str) -> None:
        self.note.setText(note)
        self.action_button.setEnabled(False)

    def _on_changed(self, _installed: bool, note: str) -> None:
        self.note.setText(note)
        self._refresh()

    def _confirm(self, text: str) -> bool:
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
        return QMessageBox.question(self, "Dịch Tất", text, yes | no, no) == yes
