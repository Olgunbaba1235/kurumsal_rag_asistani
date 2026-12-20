"""Kiracı bazlı kullanım, tahmini maliyet, kota ve maskelenmiş denetim kaydı servisi."""

from __future__ import annotations

import datetime as dt
import logging
import uuid
from decimal import Decimal

from sqlalchemy import func, select

from app.core.db import Database
from app.models import AuditLog, Tenant, UsageLog
from src.security_guard import mask_sensitive_text

logger = logging.getLogger(__name__)

# Referans birim fiyatlar (USD / 1M token — tahminidir; fatura yerine gecmez).
_MODEL_PRICING_PER_1M: dict[str, tuple[Decimal, Decimal]] = {
    "gemini-3.5-flash": (Decimal("0.30"), Decimal("2.50")),
    "gemini-3.5-flash-lite": (Decimal("0.10"), Decimal("0.40")),
    "none": (Decimal("0"), Decimal("0")),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> Decimal:
    in_price, out_price = _MODEL_PRICING_PER_1M.get(model, (Decimal("0.30"), Decimal("2.50")))
    if model in ("none", "offline", ""):
        return Decimal("0.000000")
    million = Decimal("1000000")
    cost = (Decimal(prompt_tokens) * in_price + Decimal(completion_tokens) * out_price) / million
    return cost.quantize(Decimal("0.000001"))


def estimate_tokens(text: str) -> int:
    """Sağlayıcı kesin token döndürmediyse muhafazakâr karakter/4 tahmini."""
    cleaned = (text or "").strip()
    return max(1, (len(cleaned) + 3) // 4) if cleaned else 0


class TelemetryService:
    def __init__(self, db: Database):
        self.db = db

    async def record_audit(
        self,
        tenant_id: uuid.UUID,
        *,
        actor_type: str,
        actor_label: str,
        action: str,
        resource: str,
        status: str = "ok",
        details: str = "",
    ) -> None:
        """Hassas verileri maskeleyerek append-only audit kaydı yazar."""
        try:
            async with self.db.tenant_session(tenant_id) as session:
                session.add(
                    AuditLog(
                        tenant_id=tenant_id,
                        actor_type=actor_type[:16],
                        actor_label=mask_sensitive_text(actor_label)[:120],
                        action=action[:64],
                        resource=mask_sensitive_text(resource)[:200],
                        status=status[:16],
                        details=mask_sensitive_text(details)[:1000],
                    )
                )
                await session.commit()
        except Exception:  # noqa: BLE001 — telemetri ana akisi bozmaz
            logger.warning("Audit kaydı yazılamadı (action=%s)", action, exc_info=True)

    async def record_usage(
        self,
        tenant_id: uuid.UUID,
        *,
        endpoint: str,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        status: str = "ok",
    ) -> None:
        total = max(0, prompt_tokens) + max(0, completion_tokens)
        cost = estimate_cost_usd(model if provider != "none" else "none", prompt_tokens, completion_tokens)
        try:
            async with self.db.tenant_session(tenant_id) as session:
                session.add(
                    UsageLog(
                        tenant_id=tenant_id,
                        endpoint=endpoint[:64],
                        provider=provider[:32],
                        model=(model or "none")[:64],
                        prompt_tokens=max(0, prompt_tokens),
                        completion_tokens=max(0, completion_tokens),
                        total_tokens=total,
                        estimated_cost_usd=cost,
                        latency_ms=max(0, int(round(latency_ms))),
                        status=status[:16],
                    )
                )
                await session.commit()
        except Exception:  # noqa: BLE001
            logger.warning("Kullanım kaydı yazılamadı (endpoint=%s)", endpoint, exc_info=True)

    async def usage_summary(self, tenant_id: uuid.UUID, *, days: int = 30) -> dict:
        since = dt.datetime.now(dt.UTC) - dt.timedelta(days=days)
        async with self.db.tenant_session(tenant_id) as session:
            tenant = await session.get(Tenant, tenant_id)
            row = (
                await session.execute(
                    select(
                        func.count(UsageLog.id),
                        func.coalesce(func.sum(UsageLog.total_tokens), 0),
                        func.coalesce(func.sum(UsageLog.prompt_tokens), 0),
                        func.coalesce(func.sum(UsageLog.completion_tokens), 0),
                        func.coalesce(func.sum(UsageLog.estimated_cost_usd), Decimal("0")),
                        func.coalesce(func.avg(UsageLog.latency_ms), 0),
                    ).where(UsageLog.tenant_id == tenant_id, UsageLog.created_at >= since)
                )
            ).one()
            errors = int(
                await session.scalar(
                    select(func.count(UsageLog.id)).where(
                        UsageLog.tenant_id == tenant_id,
                        UsageLog.created_at >= since,
                        UsageLog.status != "ok",
                    )
                )
                or 0
            )
            recent = (
                await session.scalars(
                    select(UsageLog)
                    .where(UsageLog.tenant_id == tenant_id)
                    .order_by(UsageLog.created_at.desc())
                    .limit(20)
                )
            ).all()

        queries = int(row[0] or 0)
        total_tokens = int(row[1] or 0)
        query_limit = tenant.monthly_query_limit if tenant else 5000
        token_limit = tenant.monthly_token_limit if tenant else 2_000_000
        return {
            "days": days,
            "queries": queries,
            "errors": errors,
            "prompt_tokens": int(row[2] or 0),
            "completion_tokens": int(row[3] or 0),
            "total_tokens": total_tokens,
            "estimated_cost_usd": f"{Decimal(row[4] or 0):.6f}",
            "avg_latency_ms": round(float(row[5] or 0), 1),
            "monthly_query_limit": query_limit,
            "monthly_token_limit": token_limit,
            "query_quota_pct": round(min(100.0, (queries / query_limit) * 100.0), 1) if query_limit else 0.0,
            "token_quota_pct": round(min(100.0, (total_tokens / token_limit) * 100.0), 1) if token_limit else 0.0,
            "recent": [
                {
                    "id": str(u.id),
                    "endpoint": u.endpoint,
                    "provider": u.provider,
                    "model": u.model,
                    "total_tokens": u.total_tokens,
                    "estimated_cost_usd": f"{u.estimated_cost_usd:.6f}",
                    "latency_ms": u.latency_ms,
                    "status": u.status,
                    "created_at": u.created_at.isoformat(),
                }
                for u in recent
            ],
        }

    async def list_audit(self, tenant_id: uuid.UUID, *, limit: int = 50) -> list[dict]:
        async with self.db.tenant_session(tenant_id) as session:
            rows = (
                await session.scalars(
                    select(AuditLog)
                    .where(AuditLog.tenant_id == tenant_id)
                    .order_by(AuditLog.created_at.desc())
                    .limit(min(limit, 200))
                )
            ).all()
        return [
            {
                "id": str(a.id),
                "actor_type": a.actor_type,
                "actor_label": a.actor_label,
                "action": a.action,
                "resource": a.resource,
                "status": a.status,
                "details": a.details,
                "created_at": a.created_at.isoformat(),
            }
            for a in rows
        ]
