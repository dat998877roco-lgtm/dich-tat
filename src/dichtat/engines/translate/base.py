"""Interface dịch. Mọi model dịch (Claude, model cục bộ, mock) cài đặt Translator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol, runtime_checkable

from dichtat.core.models import Segment, TranslationContext


class TranslationError(Exception):
    """Lỗi dịch có thể báo cho người dùng (mất mạng, sai key, hết hạn mức...)."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        retry_after_s: float | None = None,
        daily_quota: bool = False,
        server_busy: bool = False,
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after_s = retry_after_s  # máy chủ báo nên đợi bao lâu (nếu có)
        self.daily_quota = daily_quota  # hết hạn mức trong ngày: gọi lại vô ích tới hôm sau
        self.server_busy = server_busy  # máy chủ quá tải/lỗi tạm (5xx): thử lại sớm được


@runtime_checkable
class Translator(Protocol):
    @property
    def model_id(self) -> str:
        """Tên model, đưa vào khóa cache để đổi model không dùng nhầm bản dịch cũ."""
        ...

    def translate(
        self, segments: Sequence[Segment], ctx: TranslationContext
    ) -> dict[int, str]:
        """Dịch một lô đoạn. Trả về {region_id: bản dịch}.

        Được phép thiếu id (model bỏ sót); bên gọi sẽ xử lý. Không được trả id lạ.
        """
        ...
