"""/agent/query 429 dayanıklılığı: yapay zekâ servisi istek sınırındayken üstel beklemeyle yeniden deneme,
çözülmezse Türkçe ve anlaşılır 429 yanıtı (ham hata sızmaz)."""

from __future__ import annotations

import asyncio

import pytest

from app.schemas.agent import Intent
from app.services.orchestrator_service import MultiAgentOrchestrator
from app.services.resilience import RATE_LIMIT_MESSAGE, UpstreamRateLimited, with_rate_limit_retry
from tests.agent.conftest import make_settings
from tests.agent.fakes import FakeLLM, FakeRAG, FakeSQL, MockOrchestrator

FAST = {"UPSTREAM_RETRY_ATTEMPTS": 2, "UPSTREAM_RETRY_BASE_SECONDS": 0.0}


class FlakyOrchestrator(MockOrchestrator):
    """İlk `failures` çağrıda 429 (UpstreamRateLimited), sonra normal sonuç."""

    def __init__(self, failures: int):
        super().__init__()
        self.failures = failures

    async def run(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
        if len(self.calls) < self.failures:
            self.calls.append({})
            raise UpstreamRateLimited()
        return await super().run(*a, **k)


def test_agent_retries_after_rate_limit_and_succeeds(build_agent_app):
    orch = FlakyOrchestrator(failures=2)
    app = build_agent_app(orchestrator=orch, settings=make_settings(**FAST))
    r = app.post({"question": "Yıllık izin kaç gün?"})
    assert r.status_code == 200, r.text
    assert len(orch.calls) == 3  # 1 + 2 yeniden deneme


def test_agent_returns_friendly_429_when_still_limited(build_agent_app):
    orch = FlakyOrchestrator(failures=10)
    app = build_agent_app(orchestrator=orch, settings=make_settings(**FAST))
    r = app.post({"question": "Yıllık izin kaç gün?"})
    assert r.status_code == 429
    body = r.json()
    assert body["detail"] == RATE_LIMIT_MESSAGE and body["code"] == "upstream_rate_limited"
    assert int(r.headers["Retry-After"]) >= 1 and body["retry_after"] >= 1
    assert "Traceback" not in r.text and "UpstreamRateLimited" not in r.text
    assert len(orch.calls) == 3


def test_retries_can_be_disabled(build_agent_app):
    orch = FlakyOrchestrator(failures=1)
    app = build_agent_app(orchestrator=orch, settings=make_settings(UPSTREAM_RETRY_ATTEMPTS=0))
    assert app.post({"question": "Yıllık izin kaç gün?"}).status_code == 429
    assert len(orch.calls) == 1


def test_orchestrator_propagates_rate_limit_from_document_agent():
    orch = MultiAgentOrchestrator(FakeRAG(error=UpstreamRateLimited()), FakeSQL(), FakeLLM())
    from tests.agent.fakes import TENANT_A

    with pytest.raises(UpstreamRateLimited):
        asyncio.run(orch.run(TENANT_A, "Yıllık izin kaç gün?", list(TENANT_A.departments), intent=Intent.DOCUMENT_ONLY))


def test_other_agent_errors_are_still_caveats_not_429():
    orch = MultiAgentOrchestrator(FakeRAG(error=RuntimeError("x")), FakeSQL(), FakeLLM())
    from tests.agent.fakes import TENANT_A

    r = asyncio.run(orch.run(TENANT_A, "Yıllık izin kaç gün?", list(TENANT_A.departments), intent=Intent.DOCUMENT_ONLY))
    assert any("başarısız" in w for w in r.warnings)


def test_backoff_is_exponential():
    sleeps: list[float] = []
    calls = {"n": 0}

    async def fake_sleep(d: float) -> None:
        sleeps.append(d)

    async def factory():  # noqa: ANN202
        calls["n"] += 1
        raise UpstreamRateLimited()

    with pytest.raises(UpstreamRateLimited):
        asyncio.run(with_rate_limit_retry(factory, attempts=2, base_delay=2.0, sleep=fake_sleep))
    assert calls["n"] == 3 and len(sleeps) == 2
    assert 2.0 <= sleeps[0] <= 2.5 and 4.0 <= sleeps[1] <= 5.0


def test_non_rate_limit_errors_are_not_retried():
    calls = {"n": 0}

    async def factory():  # noqa: ANN202
        calls["n"] += 1
        raise ValueError("kalıcı")

    with pytest.raises(ValueError):
        asyncio.run(with_rate_limit_retry(factory, attempts=2, base_delay=0.0))
    assert calls["n"] == 1


class DailyQuotaOrchestrator(MockOrchestrator):
    async def run(self, *a, **k):  # noqa: ANN002, ANN003, ANN201
        self.calls.append({})
        raise UpstreamRateLimited("Günlük kota doldu.", retry_after=75188.0, retryable=False)


def test_daily_quota_is_not_retried_and_returns_turkish_429(build_agent_app):
    orch = DailyQuotaOrchestrator()
    app = build_agent_app(orchestrator=orch, settings=make_settings(**FAST))
    r = app.post({"question": "Yıllık izin kaç gün?"})
    assert r.status_code == 429 and r.json()["detail"] == "Günlük kota doldu."
    assert len(orch.calls) == 1  # saniyeler içinde düzelmeyecek hata için bekleme/yeniden deneme yok
    assert int(r.headers["Retry-After"]) == 75188
