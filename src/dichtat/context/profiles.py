"""Hồ sơ theo từng game (PR-01): từ điển, tên riêng, cách xưng hô, bối cảnh.

Mỗi hồ sơ là một file JSON trong ~/.dichtat/profiles/, sửa bằng cửa sổ "Hồ sơ game" hoặc
bằng tay rồi chia sẻ cho người khác. App tự chọn hồ sơ theo tên file .exe của game đang dịch.

Khóa cache gồm tên hồ sơ và "dấu vân tay" nội dung hồ sơ: sửa từ điển hay cách xưng hô là
bản dịch cũ tự hết hiệu lực, không cần tự tăng số phiên bản.
"""

from __future__ import annotations

import json
import logging
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

from dichtat.core.models import TranslationContext

log = logging.getLogger(__name__)

# Từ điển dùng khi không có hồ sơ nào khớp. Sửa thì tăng DEFAULT_GLOSSARY_VERSION.
DEFAULT_GLOSSARY = {"tabletop role-playing": "nhập vai trên bàn", "装备": "trang bị"}
DEFAULT_GLOSSARY_VERSION = 2
DEFAULT_PROFILE_NAME = "Mặc định"

MAX_NAME_LEN = 60
MAX_TEXT_LEN = 300
MAX_ENTRIES = 2000


def normalize_exe(name: str) -> str:
    """'C:\\Games\\Genshin.EXE' -> 'genshin.exe'. Thiếu đuôi thì thêm '.exe'."""
    base = re.split(r"[\\/]", name.strip())[-1].strip().lower()
    if base and "." not in base:
        base += ".exe"
    return base


@dataclass(slots=True)
class GameProfile:
    name: str
    exe_names: list[str] = field(default_factory=list)
    content_hint: str = ""  # thể loại, bối cảnh: "nhập vai kiếm hiệp, Trung Hoa cổ"
    address: str = ""  # cách xưng hô: "ta - ngươi, huynh - đệ"
    source_lang: str = ""  # "" = theo ngôn ngữ chọn ở cửa sổ chính
    glossary: dict[str, str] = field(default_factory=dict)  # thuật ngữ: gốc -> bản dịch
    names: dict[str, str] = field(default_factory=dict)  # tên riêng: gốc -> cách viết
    builtin: bool = False  # hồ sơ mặc định, không lưu ra file

    # ----- dùng khi dịch -----
    def merged_glossary(self) -> dict[str, str]:
        return {**self.glossary, **self.names}

    def fingerprint(self) -> int:
        """Số đổi khi nội dung ảnh hưởng tới bản dịch đổi (dùng trong khóa cache)."""
        if self.builtin:
            return DEFAULT_GLOSSARY_VERSION
        payload = {
            "g": sorted(self.glossary.items()),
            "n": sorted(self.names.items()),
            "h": self.content_hint.strip(),
            "a": self.address.strip(),
        }
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return zlib.crc32(raw.encode("utf-8"))

    def context(self, source_lang: str | None) -> TranslationContext:
        return TranslationContext(
            source_lang=(self.source_lang or source_lang) or None,
            profile_name="default" if self.builtin else f"profile:{self.name}",
            content_hint=self.content_hint.strip(),
            address=self.address.strip(),
            glossary=self.merged_glossary(),
            glossary_version=self.fingerprint(),
        )

    def matches(self, exe: str) -> bool:
        exe = normalize_exe(exe)
        return bool(exe) and exe in {normalize_exe(e) for e in self.exe_names}

    # ----- JSON -----
    def to_json(self) -> dict:
        return {
            "name": self.name,
            "exe_names": list(self.exe_names),
            "content_hint": self.content_hint,
            "address": self.address,
            "source_lang": self.source_lang,
            "glossary": dict(self.glossary),
            "names": dict(self.names),
        }

    @classmethod
    def from_json(cls, data: object) -> GameProfile:
        """Đọc hồ sơ, bỏ qua mục sai kiểu. Báo ValueError nếu thiếu tên."""
        if not isinstance(data, dict):
            raise ValueError("hồ sơ phải là object JSON")
        name = _text(data.get("name"), MAX_NAME_LEN)
        if not name:
            raise ValueError("hồ sơ thiếu tên")
        exes = data.get("exe_names")
        return cls(
            name=name,
            exe_names=[normalize_exe(e) for e in exes if isinstance(e, str) and e.strip()]
            if isinstance(exes, list)
            else [],
            content_hint=_text(data.get("content_hint"), MAX_TEXT_LEN),
            address=_text(data.get("address"), MAX_TEXT_LEN),
            source_lang=_text(data.get("source_lang"), 10),
            glossary=_pairs(data.get("glossary")),
            names=_pairs(data.get("names")),
        )


def default_profile() -> GameProfile:
    return GameProfile(
        name=DEFAULT_PROFILE_NAME,
        glossary=dict(DEFAULT_GLOSSARY),
        builtin=True,
    )


def _text(value: object, limit: int) -> str:
    return value.strip()[:limit] if isinstance(value, str) else ""


def _pairs(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}
    out: dict[str, str] = {}
    for k, v in value.items():
        if isinstance(k, str) and isinstance(v, str) and k.strip() and v.strip():
            out[k.strip()[:MAX_TEXT_LEN]] = v.strip()[:MAX_TEXT_LEN]
        if len(out) >= MAX_ENTRIES:
            break
    return out


def safe_file_name(name: str) -> str:
    """Tên file an toàn trên Windows, giữ chữ có dấu: 'Genshin: Impact' -> 'Genshin_ Impact'."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    if not cleaned or cleaned.upper().split(".")[0] in _RESERVED:
        cleaned = f"_{cleaned}"
    return cleaned[:MAX_NAME_LEN]


_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10))} | {
    f"LPT{i}" for i in range(1, 10)
}


class ProfileStore:
    """Đọc/ghi hồ sơ trong một thư mục, mỗi hồ sơ một file .json."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def load_all(self) -> list[GameProfile]:
        """Các hồ sơ đọc được, sắp theo tên. File hỏng thì bỏ qua và ghi log."""
        out: list[GameProfile] = []
        seen: set[str] = set()
        try:
            files = sorted(self.folder.glob("*.json"))
        except OSError as e:
            log.warning("Không đọc được thư mục hồ sơ %s: %s", self.folder, e)
            return out
        for path in files:
            try:
                profile = GameProfile.from_json(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError) as e:
                log.warning("Bỏ qua hồ sơ hỏng %s: %s", path.name, e)
                continue
            key = profile.name.casefold()
            if key in seen or key == DEFAULT_PROFILE_NAME.casefold():
                log.warning("Bỏ qua hồ sơ trùng tên %r (%s)", profile.name, path.name)
                continue
            seen.add(key)
            out.append(profile)
        return sorted(out, key=lambda p: p.name.casefold())

    def path_for(self, name: str) -> Path:
        return self.folder / f"{safe_file_name(name)}.json"

    def save_all(self, profiles: list[GameProfile], removed: list[str] = ()) -> None:
        """Ghi các hồ sơ này và xoá file của hồ sơ có tên trong removed (đã xoá, đã đổi tên).

        Không đụng tới file khác trong thư mục (kể cả file hỏng anh đang sửa tay).
        """
        names = [p.name.casefold() for p in profiles]
        if len(set(names)) != len(names):
            raise ValueError("Có hai hồ sơ trùng tên")
        self.folder.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []
        for p in profiles:
            if p.builtin:
                continue
            path = self.path_for(p.name)
            written.append(path)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(
                json.dumps(p.to_json(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            tmp.replace(path)  # ghi file tạm rồi đổi tên: mất điện giữa chừng không hỏng file cũ
        for name in removed:
            path = self.path_for(name)
            try:
                if not path.exists() or any(path.samefile(w) for w in written):
                    continue  # đổi hoa/thường trên Windows: vẫn là file của hồ sơ đang giữ
                path.unlink()
            except OSError as e:
                log.warning("Không xoá được hồ sơ cũ %s: %s", path.name, e)

    def find(self, name: str) -> GameProfile | None:
        key = name.casefold()
        return next((p for p in self.load_all() if p.name.casefold() == key), None)

    def match_exe(self, exe: str) -> GameProfile | None:
        return next((p for p in self.load_all() if p.matches(exe)), None)


# Đuôi tên cửa sổ trình duyệt: bỏ, giữ phần tên trang (ví dụ tên video).
_BROWSER_SUFFIX = re.compile(
    r"\s+[-\u2013\u2014]\s+(Google Chrome|Mozilla Firefox|Microsoft\u200b? Edge|Opera|Brave"
    r"|Cốc Cốc|Vivaldi)\s*$",
    re.IGNORECASE,
)
# Tên file chạy chung, không nói gì về nội dung.
_GENERIC_EXE = {"javaw", "java", "python", "pythonw", "explorer", "applicationframehost"}
MAX_HINT_TITLE = 60


def strip_browser(title: str) -> str:
    """Tên cửa sổ bỏ tên trình duyệt ở cuối và ký tự không in được."""
    t = "".join(ch if ch.isprintable() else " " for ch in title or "")
    return _BROWSER_SUFFIX.sub("", " ".join(t.split())).strip()


def hint_from_window(title: str, exe: str = "") -> str:
    """Mô tả ngữ cảnh lấy từ tên cửa sổ đang dịch, cho hồ sơ chưa có mô tả.

    Tên game (hay tên video) giúp model chọn đúng xưng hô, giọng văn và thuật ngữ quen dùng.
    Rỗng khi tên cửa sổ không có chữ.
    """
    t = strip_browser(title)
    if not any(ch.isalpha() for ch in t):
        stem = normalize_exe(exe).removesuffix(".exe")
        t = "" if stem in _GENERIC_EXE else stem
    if not any(ch.isalpha() for ch in t):
        return ""
    if len(t) > MAX_HINT_TITLE:
        t = t[: MAX_HINT_TITLE - 1].rstrip() + "…"
    return f'nội dung trong cửa sổ "{t}"'


PROFILE_AUTO = "auto"  # tự chọn theo file .exe của game
PROFILE_NONE = "none"  # luôn dùng hồ sơ mặc định


def resolve_profile(store: ProfileStore, choice: str, exe: str) -> GameProfile:
    """choice: PROFILE_AUTO, PROFILE_NONE hoặc tên một hồ sơ (không còn thì dùng mặc định)."""
    if choice == PROFILE_AUTO:
        found = store.match_exe(exe) if exe else None
    elif choice and choice != PROFILE_NONE:
        found = store.find(choice)
    else:
        found = None
    return found or default_profile()
