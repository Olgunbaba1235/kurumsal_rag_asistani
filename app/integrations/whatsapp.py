"""WhatsApp Cloud API: imza doğrulama, gelen mesaj ayrıştırma ve metin yanıt gönderme.

Akış: Meta → POST /api/v1/whatsapp/webhook (X-Hub-Signature-256) → metin mesajları
ayrıştırılır → yapılandırılmış şirketin bilgi tabanında RAG → yanıt WhatsApp'a gönderilir.

Gerçek kullanım için gerekenler (Meta Business hesabı): uygulama gizli anahtarı,
kalıcı erişim belirteci, telefon numarası kimliği ve webhook doğrulama belirteci.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any

import httpx

GRAPH_BASE_URL = "https://graph.facebook.com"
MAX_REPLY_CHARS = 4000  # WhatsApp metin sınırı 4096


class WhatsAppError(Exception):
    pass


def verify_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    if not header or not header.startswith("sha256=") or not app_secret:
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    # Bayt karşılaştırması: compare_digest ASCII dışı str ile TypeError verir
    return hmac.compare_digest(header.removeprefix("sha256=").encode(), expected.encode())


@dataclass(frozen=True)
class IncomingMessage:
    message_id: str
    sender: str  # uluslararası formatta numara, ör. 905321112233
    text: str
    phone_number_id: str | None


def parse_incoming(payload: dict[str, Any]) -> list[IncomingMessage]:
    """Webhook gövdesinden yalnızca metin mesajlarını çıkarır (durum bildirimleri, medya vb. atlanır)."""
    out: list[IncomingMessage] = []
    for entry in payload.get("entry") or []:
        for change in entry.get("changes") or []:
            value = change.get("value") or {}
            phone_number_id = (value.get("metadata") or {}).get("phone_number_id")
            for msg in value.get("messages") or []:
                if msg.get("type") != "text":
                    continue
                body = ((msg.get("text") or {}).get("body") or "").strip()
                if body and msg.get("from") and msg.get("id"):
                    out.append(IncomingMessage(msg["id"], msg["from"], body, phone_number_id))
    return out


def format_reply(answer: str, sources: list[str]) -> str:
    """Uzun yanıtta kaynak satırı değil yanıt metni kısaltılır."""
    footer = "\n\nKaynak: " + ", ".join(dict.fromkeys(sources)) if sources else ""
    footer = footer[: MAX_REPLY_CHARS // 2]
    return answer.strip()[: MAX_REPLY_CHARS - len(footer)] + footer


class WhatsAppClient:
    def __init__(self, access_token: str, phone_number_id: str, *, api_version: str = "v21.0",
                 client: httpx.AsyncClient | None = None, base_url: str = GRAPH_BASE_URL) -> None:
        self.url = f"{base_url}/{api_version}/{phone_number_id}/messages"
        self.headers = {"authorization": f"Bearer {access_token}"}
        self._own = client is None
        self.client = client or httpx.AsyncClient(timeout=15.0)

    async def send_text(self, to: str, text: str, *, reply_to: str | None = None) -> str:
        payload: dict[str, Any] = {
            "messaging_product": "whatsapp",
            "recipient_type": "individual",
            "to": to,
            "type": "text",
            "text": {"preview_url": False, "body": text[:MAX_REPLY_CHARS]},
        }
        if reply_to:
            payload["context"] = {"message_id": reply_to}
        resp = await self.client.post(self.url, json=payload, headers=self.headers)
        if resp.status_code >= 300:
            raise WhatsAppError(f"WhatsApp gönderimi başarısız: HTTP {resp.status_code} {resp.text[:300]}")
        return ((resp.json().get("messages") or [{}])[0]).get("id", "")

    async def aclose(self) -> None:
        if self._own:
            await self.client.aclose()
