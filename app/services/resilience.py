"""Uç nokta düzeyinde 429 dayanıklılığı.

LLM katmanı (`src/llm.py`) her çağrıyı zaten 3 kez dener. Buna rağmen yapay zekâ servisi istek sınırında
kalırsa (`UpstreamRateLimited`), `/chat/query` ve `/agent/query` tüm isteği üstel beklemeyle 1–2 kez daha
dener. Yine çözülmezse genel işleyici kullanıcıya Türkçe, anlaşılır bir 429 yanıtı ve `Retry-After` döner;
ham hata veya iz kaydı sızmaz.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from src.rate_guard import RATE_GUARD

logger = logging.getLogger(__name__)
T = TypeVar("T")

RATE_LIMIT_MESSAGE = (
    "Yapay zekâ servisi şu anda yoğun (istek sınırına ulaşıldı). Sorunuz kaybolmadı; "
    "birkaç saniye sonra tekrar deneyin."
)


class UpstreamRateLimited(Exception):
    """Yapay zekâ sağlayıcısı (Gemini) tekrar denemelerden sonra da 429 döndürdü."""

    def __init__(self, message: str = RATE_LIMIT_MESSAGE, *, retry_after: float | None = None,
                 retryable: bool = True):
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after
        # Günlük kota dolduysa saniyeler içinde düzelmez: uç nokta beklemeden kullanıcıya bildirir
        self.retryable = retryable


def retry_after_seconds(exc: UpstreamRateLimited, default: float) -> int:
    hint = exc.retry_after or RATE_GUARD.cooldown_remaining() or default
    return max(1, round(hint))


async def with_rate_limit_retry(
    factory: Callable[[], Awaitable[T]],
    *,
    attempts: int,
    base_delay: float,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    what: str = "istek",
) -> T:
    """`factory()`'yi çalıştırır; `UpstreamRateLimited` olursa en çok `attempts` kez üstel beklemeyle
    (base, 2×base … + %0–25 sapma) yeniden dener. Diğer hatalar beklemeden yükselir."""
    for retry in range(attempts + 1):
        try:
            return await factory()
        except UpstreamRateLimited as exc:
            if retry == attempts or not exc.retryable:
                raise
            delay = max(base_delay * 2**retry * (1 + random.random() * 0.25), RATE_GUARD.cooldown_remaining())
            logger.warning("%s: yapay zekâ istek sınırı (429); %.1f sn sonra yeniden deneniyor (%d/%d).",
                           what, delay, retry + 1, attempts)
            exc.retry_after = exc.retry_after or delay
            await sleep(delay)
    raise AssertionError("unreachable")  # pragma: no cover
