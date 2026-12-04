"""WhatsApp webhook'u (iskelet). WHATSAPP_ENABLED=false iken uç noktalar 404 döner."""
from __future__ import annotations

import json
import logging
from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Query, Request, Response, status

from app.api.deps import Container
from app.core.security import constant_time_equals
from app.integrations.whatsapp import WhatsAppClient, format_reply, parse_incoming, verify_signature
from app.services.container import ServiceContainer
from app.services.resilience import UpstreamRateLimited, with_rate_limit_retry

router = APIRouter()
logger = logging.getLogger(__name__)

_DEDUPE_SECONDS = 24 * 3600
_BUSY_REPLY = "Şu anda yoğunluk nedeniyle yanıt veremiyoruz. Lütfen birkaç dakika sonra tekrar yazın."


def _secret(value) -> str:  # noqa: ANN001
    return value.get_secret_value() if value else ""


def _require_enabled(container: ServiceContainer) -> None:
    if not container.settings.whatsapp_enabled:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "WhatsApp entegrasyonu kapalı.")


@router.get("/webhook", summary="Meta webhook doğrulaması")
async def verify_webhook(
    container: Container,
    mode: Annotated[str | None, Query(alias="hub.mode")] = None,
    token: Annotated[str | None, Query(alias="hub.verify_token")] = None,
    challenge: Annotated[str | None, Query(alias="hub.challenge")] = None,
) -> Response:
    _require_enabled(container)
    expected = _secret(container.settings.whatsapp_verify_token)
    if mode == "subscribe" and expected and constant_time_equals(token, expected) and challenge:
        return Response(content=challenge, media_type="text/plain")
    raise HTTPException(status.HTTP_403_FORBIDDEN, "Doğrulama başarısız.")


@router.post("/webhook", summary="Gelen WhatsApp mesajları")
async def receive(
    request: Request,
    container: Container,
    background: BackgroundTasks,
    signature: Annotated[str | None, Header(alias="X-Hub-Signature-256")] = None,
) -> dict:
    _require_enabled(container)
    body = await request.body()
    if not verify_signature(body, signature, _secret(container.settings.whatsapp_app_secret)):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Geçersiz imza.")
    try:
        messages = parse_incoming(json.loads(body))
    except (ValueError, AttributeError, TypeError) as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Geçersiz gövde.") from exc
    # Aynı Meta uygulamasına bağlı başka numaralara gelen mesajlar bu şirketin bilgi tabanından yanıtlanmaz
    messages = [m for m in messages if m.phone_number_id == container.settings.whatsapp_phone_number_id]
    for msg in messages:
        # Meta 20 sn içinde 200 bekler; RAG + gönderim arka planda yapılır
        background.add_task(answer_message, container, msg.sender, msg.text, msg.message_id)
    return {"received": len(messages)}


async def _already_handled(container: ServiceContainer, message_id: str) -> bool:
    """Meta aynı mesajı yeniden teslim edebilir. Redis yoksa/erişilemezse mesaj yine yanıtlanır."""
    if container.redis is None:
        return False
    key = f"wa:msg:{message_id}"
    try:
        count = await container.redis.incr(key)
        if count == 1:
            await container.redis.expire(key, _DEDUPE_SECONDS)
    except Exception as exc:  # noqa: BLE001 — Redis hatası yanıtı engellememeli
        logger.warning("WhatsApp tekrar kontrolü yapılamadı (Redis hatası: %s)", exc)
        return False
    return count > 1


async def answer_message(container: ServiceContainer, sender: str, text: str, message_id: str,
                         client: WhatsAppClient | None = None) -> None:
    """Arka plan görevi: hata dışarı sızarsa aynı istekteki sonraki mesajlar yanıtsız kalır."""
    try:
        await _answer(container, sender, text, message_id, client)
    except Exception:  # noqa: BLE001
        logger.exception("WhatsApp mesajı yanıtlanamadı")


async def _answer(container: ServiceContainer, sender: str, text: str, message_id: str,
                  client: WhatsAppClient | None) -> None:
    s = container.settings
    if await _already_handled(container, message_id):
        return
    tenant = await container.tenants.authenticate(_secret(s.whatsapp_tenant_api_key))
    if tenant is None:
        logger.error("WhatsApp: WHATSAPP_TENANT_API_KEY geçersiz; mesaj yanıtlanmadı")
        return
    # Önce gönderen: tek bir numara şirketin API kotasını tüketemesin
    for key in (f"wa:{sender}", str(tenant.id)):
        if not (await container.rate_limiter.hit(key)).allowed:
            logger.warning("[%s] WhatsApp istek sınırı aşıldı; mesaj yanıtlanmadı", tenant.slug)
            return
    departments = tenant.resolve_departments(s.whatsapp_departments)
    # Bağlam daraltılır: departman RLS'i de yalnızca WhatsApp'a açılan departmanları gösterir
    scoped = tenant.scoped(departments)
    try:
        result = await with_rate_limit_retry(
            lambda: container.rag.ask(scoped, text[: s.max_question_chars], departments),
            attempts=s.upstream_retry_attempts,
            base_delay=s.upstream_retry_base_seconds,
            what=f"[{tenant.slug}] WhatsApp",
        )
        reply = format_reply(result.answer, list(dict.fromkeys(c.source for c in result.citations))[:3])
    except UpstreamRateLimited:  # model kotası dolu: kullanıcı sessizce yanıtsız kalmasın
        reply = _BUSY_REPLY
    wa = client or WhatsAppClient(_secret(s.whatsapp_access_token), s.whatsapp_phone_number_id or "",
                                  api_version=s.whatsapp_api_version)
    try:
        await wa.send_text(sender, reply, reply_to=message_id)
    finally:
        if client is None:
            await wa.aclose()
