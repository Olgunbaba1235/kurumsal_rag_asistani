"""WhatsApp webhook'u uçtan uca: imza → RAG → (sahte) gönderim. Meta'ya gerçek çağrı yapılmaz."""

from __future__ import annotations

import hashlib
import hmac
import json

import pytest
from pydantic import SecretStr

from app.api.v1.endpoints import whatsapp as endpoint
from app.services.resilience import UpstreamRateLimited
from tests.api.conftest import create_tenant, upload

URL = "/api/v1/whatsapp/webhook"
SECRET = "uygulama-gizli"
FINANCE_CODE = "FIN-WA-4242"


class FakeRedis:
    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    async def incr(self, name: str) -> int:
        self.counts[name] = self.counts.get(name, 0) + 1
        return self.counts[name]

    async def expire(self, name: str, time: int) -> bool:
        return True


@pytest.fixture(scope="module")
def wa_tenant(client) -> dict:
    t = create_tenant(client, "whatsapp-co", "WhatsApp Co", departments=["Genel", "Finans"])
    for name, body, dept in [
        ("Iade.md", "# İade\n\nÜrün iade süresi teslimattan itibaren 14 gündür.", "Genel"),
        ("Butce.md", f"# Bütçe\n\nYıllık pazarlama bütçesi onay kodu {FINANCE_CODE} ile verilir.", "Finans"),
    ]:
        assert upload(client, t["api_key"], name, body.encode(), dept).status_code == 201
    return t


@pytest.fixture
def sent(container, wa_tenant, monkeypatch) -> list[tuple[str, str, str | None]]:
    """WhatsApp'ı açar; gönderilen yanıtları (alıcı, metin, yanıtlanan mesaj) olarak toplar."""
    out: list[tuple[str, str, str | None]] = []

    class FakeClient:
        def __init__(self, *args, **kwargs) -> None: ...

        async def send_text(self, to: str, text: str, *, reply_to: str | None = None) -> str:
            if to == "hatali":
                raise RuntimeError("gönderim hatası")
            out.append((to, text, reply_to))
            return "wamid.out"

        async def aclose(self) -> None: ...

    monkeypatch.setattr(endpoint, "WhatsAppClient", FakeClient)
    monkeypatch.setattr(container, "settings", container.settings.model_copy(update={
        "whatsapp_enabled": True,
        "whatsapp_verify_token": SecretStr("dogrulama"),
        "whatsapp_app_secret": SecretStr(SECRET),
        "whatsapp_access_token": SecretStr("erisim"),
        "whatsapp_phone_number_id": "PNID",
        "whatsapp_tenant_api_key": SecretStr(wa_tenant["api_key"]),
        "whatsapp_departments": ["Genel"],
        "upstream_retry_base_seconds": 0.0,
    }))
    return out


def msg(mid: str, text: str, sender: str = "905321112233") -> dict:
    return {"id": mid, "from": sender, "type": "text", "text": {"body": text}}


def post(client, *messages: dict, phone: str = "PNID", secret: str = SECRET):
    payload = {"entry": [{"changes": [{"value": {"metadata": {"phone_number_id": phone}, "messages": list(messages)}}]}]}
    return post_raw(client, json.dumps(payload).encode(), secret)


def post_raw(client, body: bytes, secret: str = SECRET):
    sig = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
    return client.post(URL, content=body, headers={"X-Hub-Signature-256": sig})


def test_whatsapp_endpoints_are_hidden_when_disabled(client):
    assert client.get(URL, params={"hub.mode": "subscribe"}).status_code == 404
    assert client.post(URL, json={}).status_code == 404


def test_webhook_verification(client, sent):
    params = {"hub.mode": "subscribe", "hub.verify_token": "dogrulama", "hub.challenge": "12345"}
    r = client.get(URL, params=params)
    assert r.status_code == 200 and r.text == "12345"
    assert client.get(URL, params={**params, "hub.verify_token": "yanlış"}).status_code == 403
    assert client.get(URL, params={"hub.mode": "subscribe", "hub.challenge": "1"}).status_code == 403


def test_bad_signature_and_malformed_body(client, sent):
    assert post(client, msg("m", "İade süresi kaç gün?"), secret="baska").status_code == 401
    assert client.post(URL, content=b"{}").status_code == 401
    assert client.post(URL, content=b"{}", headers={"X-Hub-Signature-256": b"sha256=\xe9"}).status_code == 401
    for body in (b"json degil", b"[]", b'{"entry": 5}', b"\xff\xfe\xff"):
        assert post_raw(client, body).status_code == 400, body
    assert sent == []


def test_question_is_answered_from_configured_department(client, sent):
    r = post(client, msg("wamid.1", "Ürün iade süresi kaç gün?"))
    assert r.status_code == 200 and r.json() == {"received": 1}
    [(to, text, reply_to)] = sent
    assert to == "905321112233" and reply_to == "wamid.1"
    assert text.endswith("Kaynak: Iade.md")


def test_other_departments_are_not_reachable(client, sent, llm):
    before = len(llm.calls)
    assert post(client, msg("wamid.2", "Yıllık pazarlama bütçesi onay kodu nedir?")).status_code == 200
    assert len(sent) == 1 and "Butce.md" not in sent[0][1]
    assert FINANCE_CODE not in str(llm.calls[before:])  # LLM bağlamına da girmez


def test_messages_to_another_number_are_ignored(client, sent):
    assert post(client, msg("wamid.3", "Ürün iade süresi kaç gün?"), phone="BASKA").json() == {"received": 0}
    assert sent == []


def test_one_failure_does_not_block_following_messages(client, sent):
    q = "Ürün iade süresi kaç gün?"
    assert post(client, msg("wamid.4", q, sender="hatali"), msg("wamid.5", q)).status_code == 200
    assert [s[2] for s in sent] == ["wamid.5"]


def test_redelivered_message_is_answered_once(client, container, sent, monkeypatch):
    monkeypatch.setattr(container, "redis", FakeRedis())
    for _ in range(2):
        assert post(client, msg("wamid.6", "Ürün iade süresi kaç gün?")).status_code == 200
    assert len(sent) == 1


def test_model_quota_is_retried_then_user_is_told(client, container, sent, monkeypatch):
    calls = []

    async def limited(*args, **kwargs):
        calls.append(1)
        raise UpstreamRateLimited()

    monkeypatch.setattr(container.rag, "ask", limited)
    assert post(client, msg("wamid.7", "Ürün iade süresi kaç gün?")).status_code == 200
    assert len(calls) == container.settings.upstream_retry_attempts + 1
    assert [s[1] for s in sent] == [endpoint._BUSY_REPLY]


def test_sender_rate_limit(client, container, sent, monkeypatch):
    monkeypatch.setattr(container.rate_limiter, "redis", FakeRedis())
    monkeypatch.setattr(container.rate_limiter, "limit", 2)
    # Dakika sınırına denk gelse de tek pencerede sayılsın
    monkeypatch.setattr("app.core.redis.time.time", lambda: 1_000_000.0)
    for i in range(4):
        post(client, msg(f"wamid.r{i}", "Ürün iade süresi kaç gün?"))
    assert len(sent) == 2
