"""Paraşüt (ön muhasebe) API v4 istemcisi — iskelet.

Amaç: satış faturalarını ve cari hesapları okuyup (1) satış analitiği tablolarına
(Text-to-SQL) ve (2) ileride AjanFlow'daki finans ajanına veri sağlamak.
Bu modül yalnızca OKUMA yapar; fatura oluşturma/silme bilinçli olarak yoktur.

Kimlik doğrulama: OAuth2 "password" grant (Paraşüt'ün verdiği client_id/secret +
kullanıcı e-postası/parolası). Belirteç süresi dolunca refresh_token ile yenilenir.
Yanıtlar JSON:API biçimindedir (`data[].attributes`, `meta.total_pages`).
"""
from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import httpx

REDIRECT_URI = "urn:ietf:wg:oauth:2.0:oob"
PAGE_SIZE = 25


class ParasutError(Exception):
    pass


@dataclass
class _Token:
    access_token: str
    refresh_token: str | None
    expires_at: float


@dataclass(frozen=True)
class SalesInvoice:
    id: str
    invoice_no: str | None
    issue_date: str | None
    due_date: str | None
    net_total: Decimal
    gross_total: Decimal
    currency: str
    remaining: Decimal
    contact_id: str | None
    description: str | None


def map_sales_invoice(item: dict[str, Any]) -> SalesInvoice:
    a = item.get("attributes") or {}
    contact = (((item.get("relationships") or {}).get("contact") or {}).get("data") or {})

    def dec(key: str) -> Decimal:
        return Decimal(str(a.get(key) or "0"))

    return SalesInvoice(
        id=str(item.get("id")),
        invoice_no=a.get("invoice_no"),
        issue_date=a.get("issue_date"),
        due_date=a.get("due_date"),
        net_total=dec("net_total"),
        gross_total=dec("gross_total"),
        currency=a.get("currency") or "TRL",
        remaining=dec("remaining"),
        contact_id=contact.get("id"),
        description=a.get("description"),
    )


class ParasutClient:
    def __init__(self, *, company_id: str, client_id: str, client_secret: str, username: str, password: str,
                 base_url: str = "https://api.parasut.com", client: httpx.AsyncClient | None = None) -> None:
        self.company_id = company_id
        self.base_url = base_url.rstrip("/")
        self._creds = {"client_id": client_id, "client_secret": client_secret,
                       "username": username, "password": password}
        self._token: _Token | None = None
        self._own = client is None
        self.client = client or httpx.AsyncClient(timeout=20.0)

    async def aclose(self) -> None:
        if self._own:
            await self.client.aclose()

    async def _authenticate(self) -> str:
        now = time.time()
        if self._token and self._token.expires_at - 60 > now:
            return self._token.access_token
        password_grant = {"grant_type": "password", "redirect_uri": REDIRECT_URI, **self._creds}
        refreshing = bool(self._token and self._token.refresh_token)
        data = password_grant
        if refreshing:
            data = {"grant_type": "refresh_token", "refresh_token": self._token.refresh_token,
                    "client_id": self._creds["client_id"], "client_secret": self._creds["client_secret"]}
        resp = await self.client.post(f"{self.base_url}/oauth/token", data=data)
        if refreshing and resp.status_code in (400, 401):  # yenileme belirteci de geçersiz: baştan giriş
            resp = await self.client.post(f"{self.base_url}/oauth/token", data=password_grant)
        if resp.status_code >= 300:
            self._token = None
            raise ParasutError(f"Paraşüt kimlik doğrulaması başarısız: HTTP {resp.status_code}")
        body = resp.json()
        self._token = _Token(body["access_token"], body.get("refresh_token"),
                             now + float(body.get("expires_in", 7200)))
        return self._token.access_token

    async def _get(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        token = await self._authenticate()
        url = f"{self.base_url}/v4/{self.company_id}/{path.lstrip('/')}"
        resp = await self.client.get(url, params=params, headers={"authorization": f"Bearer {token}"})
        if resp.status_code == 401:  # belirteç iptal edilmiş olabilir: bir kez yenile
            self._token = None
            token = await self._authenticate()
            resp = await self.client.get(url, params=params, headers={"authorization": f"Bearer {token}"})
        if resp.status_code >= 300:
            raise ParasutError(f"Paraşüt isteği başarısız ({path}): HTTP {resp.status_code} {resp.text[:200]}")
        return resp.json()

    async def iter_sales_invoices(self, *, max_pages: int = 100) -> AsyncIterator[SalesInvoice]:
        """Satış faturalarını sayfa sayfa döndürür (en yeni önce).

        Tarih filtresi gibi ek parametreler eklenmeden önce Paraşüt API dokümanından
        doğrulanmalıdır; bu iskelet yalnızca sayfalama + sıralama kullanır.
        """
        params: dict[str, Any] = {"page[size]": PAGE_SIZE, "sort": "-issue_date"}
        for page in range(1, max_pages + 1):
            body = await self._get("sales_invoices", {**params, "page[number]": page})
            for item in body.get("data") or []:
                yield map_sales_invoice(item)
            if page >= int(((body.get("meta") or {}).get("total_pages")) or 1):
                break
