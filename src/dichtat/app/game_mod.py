"""Cài và gỡ mod dịch chữ (BepInEx + XUnity.AutoTranslator) trong thư mục game Unity.

Chỉ thêm tệp mới, không sửa tệp nào của game: trong thư mục game đã có sẵn thứ trùng tên thì dừng.
Tên các mục đã thêm được ghi lại trước khi chép, nên cài dở hay game đã chạy (BepInEx tự sinh thêm
tệp trong thư mục của nó) vẫn gỡ sạch được.

Mỗi game có một bản ghi `mod-<mã>.json`. Master Duel dùng mã MASTER_DUEL và có thêm tên bài,
thuật ngữ; game khác tìm bằng app/unity_games.py.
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

from dichtat.app.card_names import escape_line, load_names, xunity_preload
from dichtat.app.card_polish import POLISHED, REFUSED, card_keeps_rules, is_prose, read_line
from dichtat.app.card_rules import MD_WORDS, card_wording
from dichtat.app.md_screen import SCREEN_LINES, safe_letters, same_terms
from dichtat.app.unity_games import UnityGame, steam_libraries
from dichtat.config import data_dir
from dichtat.context.profiles import GameProfile
from dichtat.context.ui_words import UI_WORDS

log = logging.getLogger("dichtat.mod")

GAME = "Yu-Gi-Oh! Master Duel"
MASTER_DUEL = "master-duel"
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

# Game Unity loại Mono (không có GameAssembly.dll): BepInEx 5 và bản XUnity đi cùng.
_MONO_XUNITY = Package(
    "XUnity.AutoTranslator-BepInEx-5.6.4.zip",
    "https://github.com/bbepis/XUnity.AutoTranslator/releases/download/v5.6.4/"
    "XUnity.AutoTranslator-BepInEx-5.6.4.zip",
    760_364,
    "95e242dc842f09ef1fda87c2d3092fcae5e79141c030f32b7a1fb570065865d7",
)
_BEPINEX_5 = "https://github.com/BepInEx/BepInEx/releases/download/v5.4.23.5/"
MONO_X64 = (
    Package(
        "BepInEx_win_x64_5.4.23.5.zip",
        _BEPINEX_5 + "BepInEx_win_x64_5.4.23.5.zip",
        639_118,
        "82f9878551030f54657792c0740d9d51a09500eeae1fba21106b0c441e6732c4",
    ),
    _MONO_XUNITY,
)
MONO_X86 = (
    Package(
        "BepInEx_win_x86_5.4.23.5.zip",
        _BEPINEX_5 + "BepInEx_win_x86_5.4.23.5.zip",
        638_544,
        "37651c79e40d6f909572a4f461ac25350bb3ef8fe7fbd29f1aa8791a33b84c82",
    ),
    _MONO_XUNITY,
)


def packages_for(game: UnityGame) -> tuple[Package, ...]:
    if game.il2cpp:
        return PACKAGES
    return MONO_X64 if game.x64 else MONO_X86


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
    for library in steam_libraries(steam):
        try:
            folders = list((library / "steamapps" / "common").iterdir())
        except OSError:
            continue
        for folder in folders:
            # Steam đặt tên thư mục với hai dấu cách.
            if " ".join(folder.name.split()) == GAME and (folder / _GAME_DLL).is_file():
                return folder
    return None


def _check_closed(game: Path, file: str = _GAME_DLL, name: str = "Master Duel") -> None:
    """Windows không cho mở để ghi tệp mà game đang chạy. Ở đây chỉ mở, không ghi gì."""
    try:
        with (game / file).open("r+b"):
            pass
    except FileNotFoundError:
        raise ModError(f"Không thấy tệp của {name} trong thư mục game") from None
    except OSError:
        raise ModError(f"{name} đang mở, hoặc Windows chặn ghi. Đóng game rồi thử lại") from None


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
@dataclass(frozen=True)
class Installed:
    """Một game đã cài mod, đọc từ bản ghi."""

    key: str
    folder: Path
    added: tuple[str, ...]
    name: str
    exe: str  # tệp bị khoá khi game chạy
    lang: str


def _record_file(key: str = MASTER_DUEL) -> Path:
    return data_dir() / f"mod-{key}.json"


def _read_record(key: str = MASTER_DUEL) -> Installed | None:
    try:
        data = json.loads(_record_file(key).read_text("utf-8"))
        return Installed(
            key,
            Path(data["game"]),
            tuple(n for n in data["added"] if isinstance(n, str) and _plain(n)),
            str(data.get("name", "Master Duel")),
            str(data.get("exe", _GAME_DLL)),
            str(data.get("lang", "en")),
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def installed_mods() -> dict[str, Installed]:
    """Mọi game đang có mod do Dịch Tất cài."""
    out = {}
    for path in sorted(data_dir().glob("mod-*.json")):
        key = path.stem.removeprefix("mod-")
        if (found := _read_record(key)) is not None:
            out[key] = found
    return out


def _plain(name: str) -> bool:
    return name not in ("", ".", "..") and not re.search(r'[\\/:*?"<>|]', name)


def is_installed(key: str = MASTER_DUEL) -> bool:
    return _read_record(key) is not None


def _text_dir(game: Path) -> Path:
    return game / "BepInEx" / "Translation" / "vi" / "Text"


def text_dir() -> Path | None:
    """Thư mục tệp dịch của mod trong Master Duel. None khi chưa cài."""
    found = _read_record()
    return None if found is None else _text_dir(found.folder)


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
        _check_closed(found.folder)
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


def config_text(port: int, key: str = MASTER_DUEL, lang: str = "en") -> str:
    """XUnity tự thêm các mục còn lại với giá trị mặc định khi game chạy lần đầu.

    Phải có trước lần chạy đầu: mặc định của XUnity là gửi chữ tới Google. Tác giả xin đừng phát
    hành mod với MaxCharactersPerTranslation trên 400 (đỡ tải cho dịch vụ công cộng); ở đây chữ chỉ
    tới cổng trên chính máy này, và mô tả lá bài dài hơn 400 ký tự."""
    path = "translate" if key == MASTER_DUEL else f"translate/{key}"
    return (
        "[Service]\nEndpoint=CustomTranslate\nFallbackEndpoint=\n\n"
        f"[General]\nLanguage=vi\nFromLanguage={_XUNITY_LANGS[lang]}\n\n"
        f"[Behaviour]\nMaxCharactersPerTranslation=2500\nFallbackFontTextMeshPro={FONT}\n"
        "OverrideFontTextMeshPro=\nOverrideFont=\n"
        "IgnoreWhitespaceInDialogue=False\n\n"  # giữ xuống dòng giữa các hiệu ứng
        # Cổng ở ngay trên máy: bỏ quãng nghỉ 0,9 giây giữa hai câu và phanh chống gửi dồn.
        f"[Custom]\nUrl=http://127.0.0.1:{port}/{path}\n"
        "EnableShortDelay=True\nDisableSpamChecks=True\n"
    )


# Phông cho chữ cái phông của game không có. Đo trong Master Duel 02/01: Bahnschrift có độ đậm gần
# phông game nhất, Arial mảnh hơn thấy rõ, "Segoe UI Semibold" không nạp được. Hai mục Override để
# trống: thay cả phông thì mất viền chữ và chỉ ăn ở vài dòng, riêng OverrideFont còn làm XUnity báo
# lỗi liên tục trong game IL2CPP.
FONT = "Bahnschrift"
# Đổi khi cách dịch hay phông đổi: câu game đã nhớ bằng bản cũ được hỏi lại.
WORDING = 14
# Ngôn ngữ chữ trong game -> mã của XUnity: nó bỏ qua câu không có chữ của tiếng đó.
_XUNITY_LANGS = {"en": "en", "ja": "ja", "ko": "ko", "zh": "zh-CN", "zh-tw": "zh-TW"}
GAME_LANGS = tuple(_XUNITY_LANGS)
# BepInEx mặc định mở kèm một cửa sổ dòng lệnh đen. Nhật ký vẫn có trong BepInEx/LogOutput.log.
_LOADER_CONFIG = "[Logging.Console]\nEnabled = false\n"


def ready_lines(cards: Path | None) -> str:
    """Tệp dịch sẵn: nút hay gặp và tên bài (giữ tiếng Anh) hiện ngay, không chờ cổng dịch."""
    names = load_names(cards) if cards else frozenset()
    words = {}
    for en, vi in UI_WORDS.items():
        if en.isascii():  # bảng còn có chữ Nhật, Hàn, Trung
            vi = same_terms(en, vi)
            vi = vi[:1].upper() + vi[1:]
            words.update({en.capitalize(): vi, en.title(): vi, en.upper(): vi.upper()})
    for en, vi in SCREEN_LINES.items():
        words.update({en.capitalize(): vi, en.title(): vi, en.upper(): vi.upper()})
    for en, vi in MD_WORDS.items():
        words.update({en: vi, en.title(): vi, en.upper(): vi.upper()})
    words = {en: safe_letters(vi) for en, vi in words.items()}
    return xunity_preload([*names, *(n.upper() for n in names)], words)


def install(game: Path, packages: list[Path], port: int, cards: Path | None = None) -> None:
    """Master Duel."""
    _install(
        Installed(MASTER_DUEL, game, (), "Master Duel", _GAME_DLL, "en"), packages, port, cards
    )


def install_unity(game: UnityGame, packages: list[Path], port: int, lang: str) -> None:
    """Game Unity khác. `lang` là tiếng của chữ trong game."""
    if game.blocked:
        raise ModError(f"Không cài mod vào {game.name}: {game.blocked}")
    if lang not in _XUNITY_LANGS:
        raise ModError("Chưa chọn tiếng của chữ trong game")
    _install(Installed(game.key, game.folder, (), game.name, game.exe, lang), packages, port)


def _install(target: Installed, packages: list[Path], port: int, cards: Path | None = None) -> None:
    game = target.folder
    if is_installed(target.key):
        raise ModError("Mod đã được cài rồi")
    _check_closed(game, target.exe, target.name)
    names = _top_names(packages)
    taken = [n for n in names if (game / n).exists()]
    if taken:
        raise ModError(f"Thư mục game đã có sẵn {', '.join(taken)}, không cài đè")
    record = _record_file(target.key)
    record.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "game": str(game),
        "added": names,
        "name": target.name,
        "exe": target.exe,
        "lang": target.lang,
        "wording": WORDING,
    }
    record.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    try:
        for path in packages:
            with zipfile.ZipFile(path) as z:
                z.extractall(game)
        config = game / "BepInEx" / "config" / "AutoTranslatorConfig.ini"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(config_text(port, target.key, target.lang), encoding="utf-8")
        (config.parent / "BepInEx.cfg").write_text(_LOADER_CONFIG, encoding="utf-8")
        if target.key == MASTER_DUEL:
            ready = _text_dir(game) / _READY
            ready.parent.mkdir(parents=True, exist_ok=True)
            ready.write_text(ready_lines(cards), encoding="utf-8")
    except (OSError, zipfile.BadZipFile) as e:
        log.warning("Cài mod dở dang, đang gỡ: %s", e)
        uninstall(target.key)
        raise ModError(f"Không chép được mod vào thư mục game: {e}") from e


_READY = "dich-tat.txt"
_SEEN = "_AutoGeneratedTranslations.txt"
_FONTS = {"FallbackFontTextMeshPro": FONT, "OverrideFontTextMeshPro": "", "OverrideFont": ""}


def refresh(key: str) -> bool:
    """Mod cài bằng bản Dịch Tất cũ: đổi phông và cho game hỏi lại những câu đã nhớ. Chỉ khi game
    đóng. Câu cũ được giữ trong tệp đuôi .cu (XUnity chỉ đọc .txt)."""
    path = _record_file(key)
    try:
        data = json.loads(path.read_text("utf-8"))
        found = _read_record(key)
        if found is None or data.get("wording", 1) == WORDING or not found.folder.is_dir():
            return False
        _check_closed(found.folder, found.exe, found.name)
        config = found.folder / "BepInEx" / "config" / "AutoTranslatorConfig.ini"
        config.write_text(_with_font(config.read_text("utf-8-sig")), encoding="utf-8")
        seen = _text_dir(found.folder) / _SEEN
        if seen.is_file():
            seen.replace(seen.with_suffix(".cu"))
        if key == MASTER_DUEL:
            cards = data_dir() / "mods" / CARD_LIST.name
            ready = ready_lines(cards if cards.is_file() else None)
            (_text_dir(found.folder) / _READY).write_text(ready, encoding="utf-8")
            polished = _text_dir(found.folder) / POLISHED
            (polished.parent / REFUSED).unlink(missing_ok=True)
            if data.get("wording", 1) < 8 and polished.is_file():
                # Trước bản 8 tệp này lẫn cả bản nhanh cũ, không phân biệt được: làm lại từ đầu.
                polished.replace(polished.with_suffix(".cu"))
            _reword(polished)
        path.write_text(json.dumps(data | {"wording": WORDING}, ensure_ascii=False), "utf-8")
    except (OSError, ValueError, ModError) as e:
        log.info("Chưa cập nhật được mod %s: %s", key, e)
        return False
    return True


def _reword(path: Path) -> None:
    """Lá bài Ollama đã dịch lại: giữ bản dịch, chỉ thống nhất thuật ngữ."""
    if not path.is_file():
        return
    lines = []
    for line in path.read_text("utf-8").splitlines():
        if (pair := read_line(line)) is not None:
            vi = safe_letters(same_terms(pair[0], card_wording(*pair)))
            if not is_prose(pair[0]) or not card_keeps_rules(pair[0], vi):
                continue  # bản cũ lưu khi chưa soát luật: game hỏi lại model nhanh
            line = f"{escape_line(pair[0])}={escape_line(vi)}"
        lines.append(line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _with_font(config: str) -> str:
    """Sửa ba dòng phông trong mục [Behaviour], giữ nguyên các dòng khác."""
    lines = [x for x in config.splitlines() if x.split("=", 1)[0].strip() not in _FONTS]
    at = next((i for i, x in enumerate(lines) if x.strip() == "[Behaviour]"), None)
    if at is None:
        lines += ["", "[Behaviour]"]
        at = len(lines) - 1
    lines[at + 1 : at + 1] = [f"{k}={v}" for k, v in _FONTS.items()]
    return "\n".join(lines) + "\n"


def uninstall(key: str = MASTER_DUEL) -> None:
    """Xoá đúng những mục đã thêm. Lỗi giữa chừng thì giữ bản ghi để gỡ tiếp lần sau."""
    found = _read_record(key)
    if found is None:
        raise ModError("Dịch Tất chưa cài mod nào")
    game = found.folder
    if game.is_dir():
        if (game / found.exe).is_file():
            _check_closed(game, found.exe, found.name)
        for name in found.added:
            path = game / name
            try:
                if path.is_dir() and not path.is_symlink():
                    shutil.rmtree(path)
                else:
                    path.unlink(missing_ok=True)
            except OSError as e:
                raise ModError(f"Chưa xoá được {name}: {e}. Đóng game rồi gỡ lại") from e
    _record_file(key).unlink(missing_ok=True)
