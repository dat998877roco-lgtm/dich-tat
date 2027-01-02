"""Cài và gỡ mod dịch chữ (BepInEx + XUnity.AutoTranslator) trong thư mục Master Duel.

Chỉ thêm tệp mới, không sửa tệp nào của game: trong thư mục game đã có sẵn thứ trùng tên thì dừng.
Tên các mục đã thêm được ghi lại trước khi chép, nên cài dở hay game đã chạy (BepInEx tự sinh thêm
tệp trong thư mục của nó) vẫn gỡ sạch được.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import sys
import urllib.request
import zipfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from dichtat.app.card_names import load_names, xunity_preload
from dichtat.app.card_rules import MD_WORDS
from dichtat.config import data_dir
from dichtat.context.profiles import GameProfile
from dichtat.context.ui_words import UI_WORDS

log = logging.getLogger("dichtat.mod")

GAME = "Yu-Gi-Oh! Master Duel"
_GAME_DLL = "GameAssembly.dll"
_GAME_EXE = "masterduel.exe"

# Dùng khi người dùng chưa chọn hồ sơ riêng. Model nhỏ dịch "face-up" thành "úp mặt", ngược nghĩa.
CARD_PROFILE = GameProfile(
    name=GAME,
    content_hint="trò chơi thẻ bài Yu-Gi-Oh! Master Duel: luật và hiệu ứng lá bài",
    source_lang="en",
    # Chỉ thuật ngữ của trò bài; từ thông dụng (set, draw, control) để model dịch theo câu.
    glossary={
        "Duel Pass": "Duel Pass",
        "Ranked Duel": "Duel xếp hạng",
        "Tryout Duel": "Duel dùng thử",
        "Black Friday": "Black Friday",
        "Login Bonus": "Thưởng đăng nhập",
        "Card Pack": "Gói bài",
        "Selection Pack": "Selection Pack",
        "Structure Deck": "Structure Deck",
        "Pack Ticket": "Vé mở gói",
        "deck": "Deck",
        "card": "lá bài",
        "Monster Card": "Bài Quái Thú",
        "Effect Monster": "Quái Thú Hiệu Ứng",
        "Received Items": "Vật phẩm đã nhận",
        "Gem": "Gem",
        "Duelist": "Duelist",
        "Duel": "Duel",
        "Graveyard": "Mộ",
        "GY": "Mộ",
        "banish": "loại khỏi trận",
        "Normal Summon": "Triệu hồi thường",
        "Special Summon": "Triệu hồi đặc biệt",
        "Tribute Summon": "Triệu hồi hiến tế",
        "Flip Summon": "Triệu hồi lật",
        "Fusion Summon": "Triệu hồi Fusion",
        "Ritual Summon": "Triệu hồi Ritual",
        "Synchro Summon": "Triệu hồi Synchro",
        "Xyz Summon": "Triệu hồi Xyz",
        "Link Summon": "Triệu hồi Link",
        "Pendulum Summon": "Triệu hồi Pendulum",
        "Tribute": "hiến tế",
        "face-up": "ngửa",
        "face-down": "úp",
        "Attack Position": "thế công",
        "Defense Position": "thế thủ",
        "negate": "vô hiệu",
        "Quick Effect": "Hiệu ứng nhanh",
        "Life Points": "LP",
        "Draw Phase": "Draw Phase",
        "Standby Phase": "Standby Phase",
        "Main Phase": "Main Phase",
        "Battle Phase": "Battle Phase",
        "End Phase": "End Phase",
        "Damage Step": "Damage Step",
        "Spell Card": "Bài Phép",
        "Trap Card": "Bài Bẫy",
        "Spell/Trap": "Phép/Bẫy",
        "Field Spell": "Phép Môi Trường",
        "Continuous Spell": "Phép Duy Trì",
        "Continuous Trap": "Bẫy Duy Trì",
        "Equip Spell": "Phép Trang Bị",
        "Quick-Play Spell": "Phép Nhanh",
        "Counter Trap": "Bẫy Phản Đòn",
        "Monster Zone": "Ô Quái Thú",
        "Spell & Trap Zone": "Ô Phép & Bẫy",
        "Extra Deck": "Extra Deck",
        "Main Deck": "Main Deck",
        "Side Deck": "Side Deck",
        "Xyz Material": "Nguyên liệu Xyz",
        "Token": "Token",
        "Tuner": "Tuner",
        "once per turn": "một lần mỗi lượt",
        "monster": "quái thú",
    },
)
_CHUNK = 1 << 20


class ModError(Exception):
    """Câu báo cho người dùng."""


@dataclass(frozen=True)
class Package:
    name: str
    url: str
    size: int
    sha256: str


# XUnity phải từ 5.6.4: bản 5.6.1 không dựng được phông từ phông Windows, chữ Việt thành ô vuông.
PACKAGES = (
    Package(
        "BepInEx-Unity.IL2CPP-win-x64-6.0.0-be.788.zip",
        "https://builds.bepinex.dev/projects/bepinex_be/788/"
        "BepInEx-Unity.IL2CPP-win-x64-6.0.0-be.788%2B5b766a3.zip",
        34_336_405,
        "f4cc496bd098a0df4164b81e3737297707f13a47c2478dba2f60eefab784817a",
    ),
    Package(
        "XUnity.AutoTranslator-BepInEx-IL2CPP-5.6.4.zip",
        "https://github.com/bbepis/XUnity.AutoTranslator/releases/download/v5.6.4/"
        "XUnity.AutoTranslator-BepInEx-IL2CPP-5.6.4.zip",
        764_228,
        "0f3419c7c68bb0aa664bb594efeae15ad7c557e912f9d079f59d184282e7af6d",
    ),
)

# Danh sách tên lá bài tiếng Anh. Tên thuộc Konami nên chỉ tải về máy, không kèm trong mã nguồn.
CARD_LIST = Package(
    "cards-6565fca.cdb",
    "https://raw.githubusercontent.com/ProjectIgnis/BabelCDB/"
    "6565fca41653bded45e51f24ac900719e17d0d21/cards.cdb",
    8_073_216,
    "a3c625adb269f67411393b44fcf74151bdfa35d78ef23b8b01fc3e4d41fffe99",
)


# ----- tìm game -----
def steam_dir() -> Path | None:
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            return Path(winreg.QueryValueEx(key, "SteamPath")[0])
    except OSError:
        return None


def find_game(steam: Path | None) -> Path | None:
    """Thư mục Master Duel trong các thư viện Steam trên máy."""
    if steam is None:
        return None
    libraries = [steam]
    try:
        text = (steam / "steamapps" / "libraryfolders.vdf").read_text("utf-8", "replace")
        found = re.findall(r'"path"\s+"([^"]+)"', text)
        libraries += [Path(p.replace("\\\\", "\\")) for p in found]
    except OSError:
        pass
    for library in libraries:
        try:
            folders = list((library / "steamapps" / "common").iterdir())
        except OSError:
            continue
        for folder in folders:
            # Steam đặt tên thư mục với hai dấu cách.
            if " ".join(folder.name.split()) == GAME and (folder / _GAME_DLL).is_file():
                return folder
    return None


def _check_closed(game: Path) -> None:
    """Windows không cho mở để ghi tệp DLL mà game đang chạy. Ở đây chỉ mở, không ghi gì."""
    try:
        with (game / _GAME_DLL).open("r+b"):
            pass
    except FileNotFoundError:
        raise ModError("Không thấy tệp của Master Duel trong thư mục game") from None
    except OSError:
        raise ModError(
            "Master Duel đang mở, hoặc Windows chặn ghi. Đóng game rồi thử lại"
        ) from None


# ----- tải -----
def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "DichTat"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, _CHUNK)


def _is_good(path: Path, pack: Package) -> bool:
    if not path.is_file() or path.stat().st_size != pack.size:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == pack.sha256


def fetch_packages(
    folder: Path,
    packages: Iterable[Package] = PACKAGES,
    fetch: Callable[[str, Path], None] = _download,
) -> list[Path]:
    """Đường dẫn các gói, đúng dung lượng và mã kiểm. Gói đã tải rồi thì dùng lại."""
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for pack in packages:
        path = folder / pack.name
        if not _is_good(path, pack):
            part = path.with_name(path.name + ".tai-ve")
            try:
                fetch(pack.url, part)
                if not _is_good(part, pack):
                    raise ModError(f"Gói {pack.name} tải về không đúng mã kiểm, đã bỏ")
                part.replace(path)
            except OSError as e:
                raise ModError(f"Không tải được {pack.name}: {e}") from e
            finally:
                part.unlink(missing_ok=True)
        out.append(path)
    return out


# ----- cài, gỡ -----
def _record_file() -> Path:
    return data_dir() / "mod-master-duel.json"


def _read_record() -> tuple[Path, list[str]] | None:
    try:
        data = json.loads(_record_file().read_text("utf-8"))
        names = [n for n in data["added"] if isinstance(n, str) and _plain(n)]
        return Path(data["game"]), names
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _plain(name: str) -> bool:
    return name not in ("", ".", "..") and not re.search(r'[\\/:*?"<>|]', name)


def is_installed() -> bool:
    return _read_record() is not None


def text_dir() -> Path | None:
    """Thư mục tệp dịch của mod trong game. None khi chưa cài."""
    found = _read_record()
    return None if found is None else found[0] / "BepInEx" / "Translation" / "vi" / "Text"


def is_open() -> bool:
    """Hỏi danh sách tiến trình: gọi hai lần mỗi giây, mở tệp DLL như `_check_closed` có thể vướng
    đúng lúc game đang nạp tệp."""
    found = _read_record()
    if found is None:
        return False
    if sys.platform == "win32":
        from dichtat.platform.win32 import process_running

        return process_running(_GAME_EXE)
    try:
        _check_closed(found[0])
    except ModError:
        return True
    return False


def _top_names(packages: Iterable[Path]) -> list[str]:
    names: set[str] = set()
    for path in packages:
        with zipfile.ZipFile(path) as z:
            for entry in z.namelist():
                parts = PurePosixPath(entry).parts
                if not parts or not all(_plain(p) for p in parts):
                    raise ModError(f"Gói {path.name} có đường dẫn lạ, không cài")
                names.add(parts[0])
    return sorted(names)


def config_text(port: int) -> str:
    """XUnity tự thêm các mục còn lại với giá trị mặc định khi game chạy lần đầu.

    Phải có trước lần chạy đầu: mặc định của XUnity là gửi chữ tới Google. Tác giả xin đừng phát
    hành mod với MaxCharactersPerTranslation trên 400 (đỡ tải cho dịch vụ công cộng); ở đây chữ chỉ
    tới cổng trên chính máy này, và mô tả lá bài dài hơn 400 ký tự."""
    return (
        "[Service]\nEndpoint=CustomTranslate\nFallbackEndpoint=\n\n"
        "[General]\nLanguage=vi\nFromLanguage=en\n\n"
        "[Behaviour]\nMaxCharactersPerTranslation=2500\nFallbackFontTextMeshPro=Arial\n"
        "IgnoreWhitespaceInDialogue=False\n\n"  # giữ xuống dòng giữa các hiệu ứng
        # Cổng ở ngay trên máy: bỏ quãng nghỉ 0,9 giây giữa hai câu và phanh chống gửi dồn.
        f"[Custom]\nUrl=http://127.0.0.1:{port}/translate\n"
        "EnableShortDelay=True\nDisableSpamChecks=True\n"
    )


# BepInEx mặc định mở kèm một cửa sổ dòng lệnh đen. Nhật ký vẫn có trong BepInEx/LogOutput.log.
_LOADER_CONFIG = "[Logging.Console]\nEnabled = false\n"


def ready_lines(cards: Path | None) -> str:
    """Tệp dịch sẵn: nút hay gặp và tên bài (giữ tiếng Anh) hiện ngay, không chờ cổng dịch."""
    names = load_names(cards) if cards else frozenset()
    words = {}
    for en, vi in UI_WORDS.items():
        if en.isascii():  # bảng còn có chữ Nhật, Hàn, Trung
            vi = vi[:1].upper() + vi[1:]
            words.update({en.capitalize(): vi, en.title(): vi, en.upper(): vi.upper()})
    for en, vi in MD_WORDS.items():
        words.update({en: vi, en.title(): vi, en.upper(): vi.upper()})
    return xunity_preload([*names, *(n.upper() for n in names)], words)


def install(game: Path, packages: list[Path], port: int, cards: Path | None = None) -> None:
    if is_installed():
        raise ModError("Mod đã được cài rồi")
    _check_closed(game)
    names = _top_names(packages)
    taken = [n for n in names if (game / n).exists()]
    if taken:
        raise ModError(f"Thư mục game đã có sẵn {', '.join(taken)}, không cài đè")
    record = _record_file()
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(
        json.dumps({"game": str(game), "added": names}, ensure_ascii=False), encoding="utf-8"
    )
    try:
        for path in packages:
            with zipfile.ZipFile(path) as z:
                z.extractall(game)
        config = game / "BepInEx" / "config" / "AutoTranslatorConfig.ini"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(config_text(port), encoding="utf-8")
        (config.parent / "BepInEx.cfg").write_text(_LOADER_CONFIG, encoding="utf-8")
        ready = text_dir() / "dich-tat.txt"
        ready.parent.mkdir(parents=True, exist_ok=True)
        ready.write_text(ready_lines(cards), encoding="utf-8")
    except (OSError, zipfile.BadZipFile) as e:
        log.warning("Cài mod dở dang, đang gỡ: %s", e)
        uninstall()
        raise ModError(f"Không chép được mod vào thư mục game: {e}") from e


def uninstall() -> None:
    """Xoá đúng những mục đã thêm. Lỗi giữa chừng thì giữ bản ghi để gỡ tiếp lần sau."""
    found = _read_record()
    if found is None:
        raise ModError("Dịch Tất chưa cài mod nào")
    game, names = found
    if game.is_dir():
        if (game / _GAME_DLL).is_file():
            _check_closed(game)
        for name in names:
            path = game / name
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            except OSError as e:
                raise ModError(f"Chưa xoá được {name}: {e}. Đóng game rồi gỡ lại") from e
    _record_file().unlink(missing_ok=True)
