"""Mod dịch chữ cho game Ren'Py: một tệp game/zz_dichtat.rpy gọi cổng dịch của Dịch Tất.

Chỉ thêm tệp, không sửa tệp nào của game. Bản ghi cùng kiểu mod-<mã>.json với game_mod, thư mục ghi
là game/ nên installed_mods và uninstall dùng chung được.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

from dichtat.app import game_mod

SCRIPT = "zz_dichtat.rpy"
_ADDED = (SCRIPT, SCRIPT + "c")  # Ren'Py tự biên dịch ra .rpyc
_MARK = "Dich Tat mod"
_NOT_THE_GAME = re.compile(r"python|unins|crash|setup|lint", re.I)


@dataclass(frozen=True)
class RenpyGame:
    folder: Path
    exe: str
    name: str
    key: str
    blocked: str = ""  # lý do không cài; rỗng là cài được


def inspect(folder: Path) -> RenpyGame | None:
    """Game Ren'Py ở thư mục này: có renpy/, game/ và tệp .exe. None khi không phải."""
    try:
        if not ((folder / "renpy").is_dir() and (folder / "game").is_dir()):
            return None
        exes = sorted(
            (p for p in folder.glob("*.exe") if not _NOT_THE_GAME.search(p.stem)),
            key=lambda p: (p.stem.endswith("-32"), len(p.stem), p.stem.lower()),
        )
        if not exes:
            return None
        blocked = ""
        ours = folder / "game" / SCRIPT
        if ours.exists() and _MARK not in ours.read_text("utf-8", "replace")[:200]:
            blocked = f"game đã có tệp {SCRIPT} không phải của Dịch Tất"
    except OSError:
        return None
    digest = hashlib.sha1(str(folder).lower().encode("utf-8")).hexdigest()[:10]
    return RenpyGame(folder, exes[0].name, exes[0].stem, f"renpy-{digest}", blocked)


def script_text(port: int, key: str, font: str = "") -> str:
    """`font`: tệp phông có chữ Việt. Rỗng thì dùng Arial của Windows."""
    return (
        _SCRIPT.replace("@MARK@", _MARK)
        .replace("@PORT@", str(int(port)))
        .replace("@KEY@", key)
        .replace("@FONT@", font)
    )


def install(game: RenpyGame, port: int, lang: str) -> None:
    if game.blocked:
        raise game_mod.ModError(f"Không cài mod vào {game.name}: {game.blocked}")
    if lang not in game_mod.GAME_LANGS:
        raise game_mod.ModError("Chưa chọn tiếng của chữ trong game")
    if game_mod.is_installed(game.key):
        raise game_mod.ModError("Mod đã được cài rồi")
    folder = game.folder / "game"
    record = game_mod._record_file(game.key)
    data = {
        "game": str(folder),
        "added": list(_ADDED),
        "name": game.name,
        "exe": f"../{game.exe}",  # tệp bị khoá khi game chạy, tính từ game/
        "lang": lang,
        "kind": "renpy",
        "wording": game_mod.WORDING,
    }
    try:
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        (folder / SCRIPT).write_text(script_text(port, game.key), encoding="utf-8")
    except OSError as e:
        record.unlink(missing_ok=True)
        raise game_mod.ModError(f"Không chép được mod vào thư mục game: {e}") from e


def uninstall(key: str) -> None:
    """Xoá đúng zz_dichtat.rpy và .rpyc của nó."""
    game_mod.uninstall(key)


# Chạy trong Python của game (2 hoặc 3), nên không dùng cú pháp riêng của bản nào.
_SCRIPT = r"""# @MARK@
# Dich chu game qua Dich Tat dang chay tren may nay. Xoa tep nay (va tep .rpyc) la go mod.
# Viet de chay duoc ca Ren'Py 7 (Python 2) lan Ren'Py 8 (Python 3).

init 999 python in _zz_dichtat:

    import io
    import os
    import re
    import threading
    import time

    import renpy
    from store import config

    try:
        from urllib.request import ProxyHandler, Request, build_opener
        from urllib.parse import quote
    except ImportError:
        from urllib2 import ProxyHandler, Request, build_opener
        from urllib import quote

    URL = "http://127.0.0.1:@PORT@/translate/@KEY@?text="
    FONT = "@FONT@"

    # Mot dict, khong gan lai bien: Ren'Py khong ghi vao tep luu va khong tua lai.
    state = {"gen": 0, "fresh": False, "drawn": 0.0, "down": 0.0}
    known = {}
    queued = set()
    todo = []
    wake = threading.Event()

    LETTERS = re.compile(u"[^\\W\\d_]{2}|[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7a3]", re.UNICODE)
    VIETNAMESE = re.compile(u"[\u0103\u0111\u01a1\u01b0\u1ea0-\u1ef9]", re.IGNORECASE)

    if not os.path.isfile(FONT):
        FONT = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts", "arial.ttf")
    FONT = FONT if os.path.isfile(FONT) else None
    FACE = "zz_dichtat_viet.ttf"  # ten gia: Ren'Py khong mo duong dan tuyet doi

    # Dich Tat tat: khong xep hang nua trong 10 giay, game hien chu goc.
    opener = build_opener(ProxyHandler({}))

    def fetch(text):
        reply = opener.open(Request(URL + quote(text.encode("utf-8"), safe="")), timeout=60)
        try:
            return reply.read().decode("utf-8")
        finally:
            reply.close()

    def work():
        while True:
            wake.wait()
            wake.clear()
            while todo:
                text = todo.pop()  # cau vua hien duoc dich truoc
                try:
                    found = fetch(text)
                except Exception:
                    state["down"] = time.time()
                    for other in todo[:] + [text]:
                        queued.discard(other)
                    del todo[:]
                    break
                queued.discard(text)
                if found:
                    known[text] = found
                    state["fresh"] = True

    INLINE = frozenset("b i u s color size font a k alpha outlinecolor".split())
    TAGS = re.compile(u"\\{([^{}]*)\\}")

    def lookup(text):
        body = text.strip()
        if len(body) > 2000 or not LETTERS.search(body) or VIETNAMESE.search(body):
            return None
        found = known.get(body)
        if found is not None:
            return text.replace(body, found)
        if body not in queued and time.time() - state["down"] > 10:
            queued.add(body)
            todo.append(body)
            del todo[:-60]
            wake.set()
        return None

    def redraw():
        # Chay o luong chinh: co ban dich moi thi dung lai man hinh, khong qua 4 lan moi giay.
        if state["fresh"] and time.time() - state["drawn"] > 0.25:
            state["fresh"] = False
            state["drawn"] = time.time()
            state["gen"] += 1
            renpy.exports.restart_interaction()

    def install():
        from renpy.text.text import Text
        from renpy.text.textsupport import TAG, TEXT

        old_tags = Text.apply_custom_tags
        old_update = Text.update
        old_interact = Text.per_interact

        static = isinstance(Text.__dict__.get("apply_custom_tags"), staticmethod)

        def name(tag):
            return tag.lstrip("/").split("=", 1)[0]

        def in_sentence(kind, value):
            if kind == TEXT:
                return "{" not in value and "}" not in value
            return kind == TAG and name(value) in INLINE

        def shown(tokens):
            if FONT is None:
                return tokens
            return [(TAG, u"font=" + FACE)] + tokens + [(TAG, u"/font")]

        def whole(run):
            # Ca cau con the {b}, {color} gui mot lan de dich dung trat tu tu.
            if not any(kind == TEXT and LETTERS.search(value) for kind, value in run):
                return run
            source = u"".join(v if k == TEXT else u"{" + v + u"}" for k, v in run)
            found = lookup(source)
            if found is None:
                return run
            parts = TAGS.split(found)
            if sorted(parts[1::2]) != sorted(v for k, v in run if k == TAG):
                return run  # the bi mat hay lac: giu chu goc
            out = [(TAG if i % 2 else TEXT, p) for i, p in enumerate(parts) if p]
            return shown(out)

        def translated(tokens):
            out = []
            run = []
            for kind, value in tokens + [(None, None)]:
                if kind is not None and in_sentence(kind, value):
                    run.append((kind, value))
                    continue
                if run:
                    out += whole(run)
                    run = []
                if kind is not None:
                    out.append((kind, value))
            return out

        def apply_custom_tags(*args):
            tokens = list(old_tags(*args))
            try:
                return translated(tokens)
            except Exception as e:  # loi cua mod khong duoc lam game dung
                renpy.exports.write_log("Dich Tat: %r" % e)
                return tokens

        def update(self):
            # update() noi them dau cho bam vao self.text: giu ban goc de dung lai khong bi lap.
            # Ren'Py 7 khong co thuoc tinh tokenized.
            saved = None if getattr(self, "tokenized", False) else list(self.text)
            self._zz_gen = state["gen"]
            old_update(self)
            if saved is not None:
                self.text = saved

        def per_interact(self):
            old_interact(self)
            old = getattr(self, "_zz_gen", state["gen"]) != state["gen"]
            if old and not getattr(self, "tokenized", False):
                self.dirty = True
                self.kill_layout()
                renpy.display.render.redraw(self, 0)

        Text.apply_custom_tags = staticmethod(apply_custom_tags) if static else apply_custom_tags
        Text.update = update
        Text.per_interact = per_interact
        old_open = config.file_open_callback

        def open_font(name):
            if FONT is not None and name.endswith(FACE):
                return open(FONT, "rb")
            return old_open(name) if old_open else None

        config.file_open_callback = open_font
        if config.replace_text is None:
            config.replace_text = lambda text: text  # de Ren'Py goi apply_custom_tags
        config.periodic_callbacks.append(redraw)

        thread = threading.Thread(target=work)
        thread.daemon = True
        thread.start()

    try:
        install()
    except Exception as e:  # Ren'Py khac ban: game van chay nhu chua cai
        renpy.exports.write_log("Dich Tat: khong gan duoc mod: %r" % e)
"""
