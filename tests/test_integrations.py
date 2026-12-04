"""WhatsApp ve Paraşüt iskeletleri — gerçek hesap olmadan, sahte HTTP ile."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from decimal import Decimal

import httpx
import pytest

from app.core.config import ApiSettings
from app.integrations.parasut import ParasutClient, ParasutError, map_sales_invoice
from app.integrations.whatsapp import (
    MAX_REPLY_CHARS,
    WhatsAppClient,
    WhatsAppError,
    format_reply,
    parse_incoming,
    verify_signature,
)

WA_PAYLOAD = {
    "object": "whatsapp_business_account",
    "entry": [{"changes": [{"value": {
        "metadata": {"phone_number_id": "PNID"},
        "messages": [
            {"id": "wamid.1", "from": "905321112233", "type": "text", "text": {"body": " İade süresi kaç gün? "}},
            {"id": "wamid.2", "from": "905321112233", "type": "image", "image": {"id": "x"}},
        ],
        "statuses": [{"id": "wamid.0", "status": "read"}],
    }}]}],
}


def test_signature_verification() -> None:
    body = json.dumps(WA_PAYLOAD).encode()
    good = "sha256=" + hmac.new(b"gizli", body, hashlib.sha256).hexdigest()
    assert verify_signature(body, good, "gizli")
    assert not verify_signature(body, good, "baska")
    assert not verify_signature(body, None, "gizli")
    assert not verify_signature(body, good, "")


def test_parse_incoming_keeps_only_text_messages() -> None:
    msgs = parse_incoming(WA_PAYLOAD)
    assert len(msgs) == 1
    assert msgs[0].sender == "905321112233" and msgs[0].text == "İade süresi kaç gün?"
    assert parse_incoming({}) == []


def test_format_reply_dedupes_sources_and_truncates() -> None:
    assert format_reply("Cevap", ["a.pdf", "a.pdf", "b.md"]).endswith("Kaynak: a.pdf, b.md")
    assert len(format_reply("x" * 10_000, [])) == MAX_REPLY_CHARS
    long = format_reply("x" * 10_000, ["a.pdf"])
    assert len(long) == MAX_REPLY_CHARS and long.endswith("Kaynak: a.pdf")  # kaynak kesilmez


def _wa_settings(**override) -> ApiSettings:
    values = {"WHATSAPP_ENABLED": True, "WHATSAPP_VERIFY_TOKEN": "v", "WHATSAPP_APP_SECRET": "s",
              "WHATSAPP_ACCESS_TOKEN": "a", "WHATSAPP_PHONE_NUMBER_ID": "p", "WHATSAPP_TENANT_API_KEY": "k",
              "WHATSAPP_DEPARTMENTS": ["Genel"], **override}
    return ApiSettings(ENVIRONMENT="test", _env_file=None, **values)


def test_whatsapp_cannot_be_enabled_half_configured() -> None:
    assert _wa_settings().whatsapp_enabled
    for name, empty in [("WHATSAPP_APP_SECRET", ""), ("WHATSAPP_TENANT_API_KEY", None), ("WHATSAPP_DEPARTMENTS", [])]:
        with pytest.raises(ValueError, match=name):
            _wa_settings(**{name: empty})
    assert not _wa_settings(WHATSAPP_ENABLED=False, WHATSAPP_APP_SECRET=None).whatsapp_enabled


def test_whatsapp_send_text() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"messages": [{"id": "wamid.out"}]})

    async def run() -> str:
        wa = WhatsAppClient("TOKEN", "PNID", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        return await wa.send_text("905321112233", "Merhaba", reply_to="wamid.1")

    assert asyncio.run(run()) == "wamid.out"
    assert seen["url"].endswith("/v21.0/PNID/messages") and seen["auth"] == "Bearer TOKEN"
    assert seen["body"]["text"]["body"] == "Merhaba" and seen["body"]["context"] == {"message_id": "wamid.1"}


def test_whatsapp_send_error() -> None:
    async def run() -> None:
        wa = WhatsAppClient("T", "P", client=httpx.AsyncClient(transport=httpx.MockTransport(
            lambda r: httpx.Response(400, json={"error": "bad"}))))
        await wa.send_text("1", "x")

    with pytest.raises(WhatsAppError):
        asyncio.run(run())


def _invoice(i: int) -> dict:
    return {"id": str(i), "type": "sales_invoices",
            "attributes": {"invoice_no": f"F{i}", "issue_date": "2026-11-0{}".format(i), "net_total": "1000.50",
                           "gross_total": "1200.60", "currency": "TRL", "remaining": "0.0"},
            "relationships": {"contact": {"data": {"id": "c1", "type": "contacts"}}}}


def test_map_sales_invoice() -> None:
    inv = map_sales_invoice(_invoice(1))
    assert inv.gross_total == Decimal("1200.60") and inv.contact_id == "c1" and inv.invoice_no == "F1"


def test_parasut_auth_pagination_and_retry_on_401() -> None:
    calls: list[str] = []
    state = {"rejected_once": False}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(f"{request.method} {request.url.path}")
        if request.url.path == "/oauth/token":
            form = dict(x.split("=") for x in request.content.decode().split("&"))
            assert form["grant_type"] in {"password", "refresh_token"}
            return httpx.Response(200, json={"access_token": "AT", "refresh_token": "RT", "expires_in": 7200})
        if not state["rejected_once"]:
            state["rejected_once"] = True
            return httpx.Response(401)
        page = int(request.url.params["page[number]"])
        return httpx.Response(200, json={"data": [_invoice(page)], "meta": {"total_pages": 2}})

    async def run() -> list:
        client = ParasutClient(company_id="123", client_id="ci", client_secret="cs", username="u@x.com",
                               password="p", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        return [inv async for inv in client.iter_sales_invoices()]

    invoices = asyncio.run(run())
    assert [i.invoice_no for i in invoices] == ["F1", "F2"]
    assert calls.count("POST /oauth/token") == 2  # ilk giriş + 401 sonrası yeniden giriş
    assert all(c.startswith("GET /v4/123/sales_invoices") for c in calls if c.startswith("GET"))


def test_parasut_expired_refresh_token_falls_back_to_password() -> None:
    grants: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/oauth/token":
            grant = httpx.QueryParams(request.content.decode())["grant_type"]
            grants.append(grant)
            if grant == "refresh_token":
                return httpx.Response(401)
            return httpx.Response(200, json={"access_token": "AT", "refresh_token": "RT", "expires_in": 0})
        return httpx.Response(200, json={"data": [_invoice(1)], "meta": {"total_pages": 2}})

    async def run() -> int:
        client = ParasutClient(company_id="1", client_id="a", client_secret="b", username="c", password="d",
                               client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
        return len([i async for i in client.iter_sales_invoices()])

    assert asyncio.run(run()) == 2
    assert grants == ["password", "refresh_token", "password"]


def test_parasut_auth_failure() -> None:
    async def run() -> None:
        client = ParasutClient(company_id="1", client_id="a", client_secret="b", username="c", password="d",
                               client=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(401))))
        async for _ in client.iter_sales_invoices():
            pass

    with pytest.raises(ParasutError):
        asyncio.run(run())
