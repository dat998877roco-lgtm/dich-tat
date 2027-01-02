"""Cổng dịch nội bộ cho XUnity.AutoTranslator (mod dịch chữ trong game Unity).

XUnity gọi `GET /translate?from=en&to=vi&text=...` và nhận về đúng một chuỗi bản dịch (chế độ
CustomTranslate, xem README của XUnity). Cổng chỉ nghe trên 127.0.0.1, mặc định tắt. Dùng chung bộ
dịch, hồ sơ và bộ nhớ dịch của app.

Trang web mở trong trình duyệt cũng gửi được yêu cầu tới 127.0.0.1, nên yêu cầu mang dấu của trình
duyệt (Origin, Referer, Sec-Fetch-Site) hoặc tên máy lạ (tấn công đổi DNS) bị từ chối: không để
trang lạ tiêu lượt dịch hay đọc bộ nhớ dịch.
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

from dichtat.app.card_names import translate_keeping_names
from dichtat.app.card_phrases import translate_phrases
from dichtat.app.card_polish import translate_effect
from dichtat.app.card_rules import rule_sentence, translate_card
from dichtat.app.md_screen import (
    safe_letters,
    same_terms,
    screen_dates,
    screen_line,
    translate_prompt,
)
from dichtat.app.mod_text import is_effect, translate_pieces
from dichtat.core.models import ContentKind, Segment, TranslationContext
from dichtat.core.service import TranslationService

log = logging.getLogger("dichtat.xunity")

PORT = 17860
MAX_CHARS = 2500  # trần MaxCharactersPerTranslation của XUnity
_PROMPT_CHARS = 250  # câu nhắc trong trận ngắn; dài hơn là mô tả lá bài
_PICKED = re.compile(r"(?<=\S)\s*[(（]\d+\s*/\s*\d+[)）]\s*$")
_BROWSER_HEADERS = ("Origin", "Referer", "Sec-Fetch-Site")
_LOCAL_HOSTS = ("127.0.0.1", "localhost")


# "Destroy it.", "Shuffle it into the Deck.": hiệu ứng ngắn, is_effect không nhận ra.
_SHORT_EFFECT = re.compile(
    r"(?:[Tt]hen,? )?(?:[Yy]ou can |[Yy]our opponent |[Ii]t |[Tt]hey |[Tt]his card )?"
    r"(?:draw|discard|destroy|banish|negate|add|return|send|shuffle|equip|gain|lose|inflict|"
    r"excavate|tribute|detach|set|special summon|normal summon|activate|take control of|change|"
    r"increase|reduce|decrease|reveal|target|attach)(?:e?s)? "
    r"(?=[^.;]*\b(?:it|its|them|their|\d+|this card|that (?:card|monster|target)|attack|effects?|"
    r"monsters?)\b)[^.;\n]{2,70}[.;]",
    re.IGNORECASE,
)


class XUnityServer:
    """`make_service` và `context` chạy trong luồng của cổng. Yêu cầu được xử lý lần lượt: model
    trên máy và hạn mức Gemini đều không chịu được cả màn chữ gửi cùng lúc."""

    def __init__(
        self,
        make_service: Callable[[], TranslationService],
        context: Callable[[], TranslationContext],
        port: int = PORT,
        make_fast: Callable[[], TranslationService | None] = lambda: None,
        light_only: Callable[[], bool] = lambda: False,
        other_game: Callable[[str, str], str | None] = lambda key, text: None,
    ) -> None:
        """`other_game(mã game, chữ)`: dịch cho game khác Master Duel, gọi ở `/translate/<mã>`.

        `light_only`: chỉ dùng model nhanh. Game và Ollama cùng chiếm card đồ hoạ thì mỗi lá bài
        mất hơn 10 giây, và máy thử đã treo một lần (02/01/2027)."""
        self._make_service = make_service
        self._make_fast = make_fast
        self._light_only = light_only
        self.other_game = other_game
        self._fast: TranslationService | None = None
        self._fast_tried = False
        self._context = context
        self._port = port
        self._service: TranslationService | None = None
        self._server: HTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def port(self) -> int:
        return self._server.server_address[1] if self._server else self._port

    def start(self) -> None:
        """OSError nếu cổng đang có chương trình khác dùng."""
        if self._server is not None:
            return
        self._service = self._fast = None
        self._fast_tried = False
        self._server = _LocalServer(("127.0.0.1", self._port), _handler(self))
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        server, self._server = self._server, None
        if server is None:
            return
        # Đang dịch dở một câu thì shutdown phải đợi: làm ở luồng khác để app không đứng.
        threading.Thread(
            target=lambda: (server.shutdown(), server.server_close()), daemon=True
        ).start()

    def translate(self, text: str) -> str:
        """Chữ của Master Duel: nhãn có sẵn, câu nhắc có thẻ màu, rồi mới tới model."""
        if m := _PICKED.search(text):  # bộ đếm sau câu nhắc hay nhiệm vụ
            found = self.translate(text[: m.start()])
            return found + m[0] if found else ""
        # Lựa chọn trong trận: trong ngoặc là câu, không phải tên lá bài.
        if m := re.fullmatch(r'"(●.+|[^"]+\.)" was selected\.?', text, re.S):
            found = self.translate(m[1])
            return f'"{found}" đã được chọn.' if found else ""
        if text.startswith("Secret/"):  # nhiệm vụ ẩn: "Secret/Equip a card"
            found = self.translate(text[7:])
            return f"Bí mật: {found}" if found else ""
        if (ready := screen_line(text)) is not None:
            return ready
        text = screen_dates(text)
        ctx = self._context()
        if len(text) <= _PROMPT_CHARS and (
            prompt := translate_prompt(text, lambda line: self._translate_fast(line, ctx))
        ):
            return prompt
        return same_terms(text, self._translate_text(text, ctx))

    def _translate_text(self, text: str, ctx: TranslationContext) -> str:
        card = (
            is_effect(text)
            or rule_sentence(text) is not None
            or _SHORT_EFFECT.match(text) is not None
            or text.lstrip().startswith("●")  # một mục của hiệu ứng
        )
        if not card and (
            fast := translate_keeping_names(
                text, lambda line: self._translate_fast(line, ctx), screen=True
            )
        ):
            return fast

        if self._light_only():

            def light(chunk: str) -> str:
                return translate_phrases(chunk, lambda line: self._translate_fast(line, ctx))

            return translate_card(text, light)

        def main(line: str) -> str:
            if self._service is None:  # câu khuôn không cần model
                self._service = self._make_service()
            service = self._service
            found = service.translate([Segment(0, 1, line, ContentKind.DIALOGUE)], ctx)
            return found[0].text if found else ""

        # Tên trong ngoặc kép đã được che bằng mã, không thêm vào từ điển: từ điển nằm ở đầu
        # prompt, đổi theo từng câu thì model trên máy phải đọc lại cả prompt mỗi lượt.
        return translate_effect(text, main)

    def _translate_fast(self, text: str, ctx: TranslationContext) -> str:
        """Rỗng khi không có model nhanh hoặc nó không dịch được: dùng bộ dịch chính."""
        if not self._fast_tried:
            self._fast_tried = True
            self._fast = self._make_fast()
        fast = self._fast
        if fast is None:
            return ""
        try:
            return translate_pieces(
                text, lambda segs: {t.region_id: t.text for t in fast.translate(segs, ctx)}
            )
        except Exception as e:  # noqa: BLE001 - chưa tải được model: còn bộ dịch chính
            log.warning("Model nhanh không dịch được cho XUnity: %s", e)
            return ""


class _LocalServer(HTTPServer):
    # Windows cho hai chương trình cùng giành một cổng khi bật SO_REUSEADDR.
    allow_reuse_address = False


def _handler(owner: XUnityServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def do_GET(self) -> None:  # noqa: N802 - tên do http.server đặt
            url = urlsplit(self.path)
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].lower()
            if host not in _LOCAL_HOSTS or any(h in self.headers for h in _BROWSER_HEADERS):
                self._reply(403, "")
                return
            route, _, game = url.path[1:].partition("/")
            if route != "translate" or (game == "") != (url.path == "/translate"):
                self._reply(404, "")
                return
            query = parse_qs(url.query)
            text = query.get("text", [""])[0].replace("\xa0", " ").strip()
            if not text or len(text) > MAX_CHARS:
                self._reply(400, "")
                return
            try:
                if "©" in text:  # dòng bản quyền: tên công ty để nguyên
                    found = text
                elif game:
                    found = owner.other_game(game, text)
                else:
                    found = owner.translate(text)
            except Exception as e:  # noqa: BLE001 - lỗi bộ dịch: báo lỗi cho XUnity, app vẫn chạy
                log.warning("Dịch cho XUnity lỗi: %s", e)
                self._reply(500, "")
                return
            if found is None:
                self._reply(404, "")
                return
            if not found:  # XUnity ngừng dịch sau năm lần liền như vậy
                log.warning("Không dịch được một câu %d ký tự cho XUnity", len(text))
            self._reply(200 if found else 500, safe_letters(found))

        def _reply(self, status: int, body: str) -> None:
            data = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            pass  # dòng yêu cầu chứa nguyên văn chữ trong game, không ghi vào nhật ký

    return Handler
