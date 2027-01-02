"""Tìm game làm bằng Unity trên máy và xem có gắn được mod dịch chữ không. Chỉ đọc, không ghi."""

from __future__ import annotations

import os
import re
import struct
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Tên tệp hay thư mục của các bộ chống gian lận. Gắn mod vào là bị khoá tài khoản: từ chối.
# Phần lớn lấy từ SteamDatabase/FileDetectionRuleSets (MIT).
_ANTI_CHEAT = (
    (r"easyanticheat|^eac_server64\.dll$|^start_protected_game\.exe$", "Easy Anti-Cheat"),
    (r"^battleye$|^beservice|^beclient", "BattlEye"),
    (r"^neac(safe|client|interface|loader)|^nep2\.dll$", "NetEase Anti-Cheat"),
    (r"^anticheatexpert$|^aceantibotclient$|^ace-|^sguard|^tp3helper", "Anti-Cheat Expert"),
    (r"^xigncode|\.xem$", "XIGNCODE"),
    (r"^gameguard|^npggnt", "GameGuard"),
    (r"^mhyp(rot|base)|^hoyokprotect", "chống gian lận của HoYoverse"),
    (r"^hshield$|^ehsvc\.dll$", "HackShield"),
    (r"^(pnkbstra|pbsvc)\.exe$|^pbsv\.dll$|^punkbuster$", "PunkBuster"),
    (r"^eaanticheat|^equ8_conf|^fredaikisanticheat$|^blackcall|^blackcat64", "chống gian lận"),
    (r"^anybrainsdk|^cerebro\.dll$|^randgrid\.sys$|^vgk|^vanguard", "chống gian lận"),
)
_DEPTH = 3
_MAX_ENTRIES = 20_000
_X64, _X86 = 0x8664, 0x14C


@dataclass(frozen=True)
class UnityGame:
    folder: Path
    exe: str
    il2cpp: bool
    x64: bool
    blocked: str = ""  # lý do không gắn được, rỗng là gắn được

    @property
    def name(self) -> str:
        return " ".join(self.folder.name.split())

    @property
    def key(self) -> str:
        """Mã ngắn cho tệp ghi nhận và đường dẫn cổng dịch: cố định theo thư mục."""
        slug = re.sub(r"[^a-z0-9]+", "-", self.name.lower()).strip("-")[:40]
        return f"{slug or 'game'}-{zlib.crc32(str(self.folder).lower().encode()):08x}"


def _machine(exe: Path) -> int:
    """Loại máy ghi trong đầu tệp .exe. 0 khi không đọc được."""
    try:
        with exe.open("rb") as f:
            head = f.read(64)
            if head[:2] != b"MZ":
                return 0
            f.seek(struct.unpack_from("<I", head, 60)[0])
            sign = f.read(6)
            return struct.unpack_from("<H", sign, 4)[0] if sign[:4] == b"PE\0\0" else 0
    except (OSError, struct.error):
        return 0


def find_anti_cheat(folder: Path) -> str:
    """Tên bộ chống gian lận có trong thư mục game, rỗng khi không thấy."""
    seen = 0
    for root, folders, files in os.walk(folder):
        for name in (*folders, *files):
            for pattern, title in _ANTI_CHEAT:
                if re.search(pattern, name, re.IGNORECASE):
                    return title
        seen += len(folders) + len(files)
        if len(Path(root).relative_to(folder).parts) >= _DEPTH or seen > _MAX_ENTRIES:
            folders.clear()
    return ""


def inspect(folder: Path) -> UnityGame | None:
    """None khi không phải game Unity. Unity đặt dữ liệu trong `<tên exe>_Data` cạnh tệp .exe."""
    try:
        exes = [
            p for p in folder.glob("*.exe") if (folder / f"{p.stem}_Data").is_dir() and p.is_file()
        ]
    except OSError:
        return None
    if not exes:
        return None
    exe = exes[0]
    il2cpp = (folder / "GameAssembly.dll").is_file()
    machine = _machine(exe)
    blocked = ""
    if not il2cpp and not (folder / f"{exe.stem}_Data" / "Managed").is_dir():
        blocked = "không thấy phần mã của game"
    elif machine not in (_X64, _X86):
        blocked = "không đọc được tệp .exe"
    elif il2cpp and machine == _X86:
        blocked = "game 32-bit loại này chưa có mod"
    elif found := find_anti_cheat(folder):
        blocked = f"có {found}"
    return UnityGame(folder, exe.name, il2cpp, machine == _X64, blocked)


def steam_libraries(steam: Path | None) -> list[Path]:
    if steam is None:
        return []
    libraries = [steam]
    try:
        text = (steam / "steamapps" / "libraryfolders.vdf").read_text("utf-8", "replace")
        found = re.findall(r'"path"\s+"([^"]+)"', text)
        libraries += [Path(p.replace("\\\\", "\\")) for p in found]
    except OSError:
        pass
    return list({os.path.normcase(p): p for p in libraries}.values())


def find_games(libraries: Iterable[Path]) -> list[UnityGame]:
    games: dict[str, UnityGame] = {}
    for library in libraries:
        try:
            folders = list((library / "steamapps" / "common").iterdir())
        except OSError:
            continue
        for folder in folders:
            if (game := inspect(folder)) is not None:
                games.setdefault(os.path.normcase(folder), game)
    return sorted(games.values(), key=lambda g: g.name.lower())
