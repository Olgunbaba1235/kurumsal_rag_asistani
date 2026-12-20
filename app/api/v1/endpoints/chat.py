from __future__ import annotations

import asyncio
import contextlib

from fastapi import APIRouter, HTTPException, status

from app.services.resilience import with_rate_limit_retry
from app.api.deps import Container, CurrentTenant
from app.schemas.chat import ChatQuery, ChatResponse
from app.schemas.common import ErrorResponse
from app.services.telemetry_service import estimate_tokens
from app.services.tenant_service import DepartmentNotAllowedError

router = APIRouter()


@router.post(
    "/query",
    response_model=ChatResponse,
    summary="Belgelere soru sor (hibrit arama + kaynak referanslı yanıt)",
    responses={
        401: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        429: {"model": ErrorResponse},
    },
)
async def query(body: ChatQuery, tenant: CurrentTenant, container: Container) -> ChatResponse:
    """Soruyu yalnızca **kendi şirketinizin** ve seçilen departmanların belgelerinde arar.

    * Sohbet geçmişi verilirse takip soruları bağımsız sorguya çevrilir.
    * Yanıt yalnızca bulunan bağlama dayanır; bilgi yoksa
      `"Yüklenen kurumsal dokümanlarda bu bilgi yer almamaktadır."` döner.
    * Her iddia `[Dosya Adı - Sayfa X]` ile atıflanır; kanıt metinleri, güven skoru (%)
      ve adım adım süreler (ms) yanıtla birlikte döner.
    """
    if len(body.question) > container.settings.max_question_chars:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Soru çok uzun.")
    try:
        departments = tenant.resolve_departments(body.departments)
    except DepartmentNotAllowedError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

    # "Bunu mu sormak istediniz?" ana RAG akışıyla EŞZAMANLI; yanıt hazır olduğunda en fazla
    # SUGGESTION_WAIT_SECONDS beklenir, gelmezse öneri atlanır (yanıt gecikmez)
    suggestion_task = (
        asyncio.create_task(container.rag.suggest(tenant, body.question, departments)) if body.suggest else None
    )
    try:
        result = await with_rate_limit_retry(
            lambda: container.rag.ask(
                tenant,
                body.question,
                departments,
                [(t.role, t.content) for t in body.history],
                top_k=body.top_k,
            ),
            attempts=container.settings.upstream_retry_attempts,
            base_delay=container.settings.upstream_retry_base_seconds,
            what=f"[{tenant.slug}] /chat/query",
        )
    except BaseException:
        if suggestion_task is not None:
            suggestion_task.cancel()
            with contextlib.suppress(BaseException):
                await suggestion_task
        raise
    suggestion = None
    if suggestion_task is not None:
        try:
            suggestion = await asyncio.wait_for(suggestion_task, container.settings.suggestion_wait_seconds)
        except asyncio.TimeoutError:  # 3.10'da TimeoutError'dan ayrı sınıf
            suggestion = None
    prompt_toks = estimate_tokens(body.question) + sum(estimate_tokens(e.text) for e in result.evidence)
    completion_toks = estimate_tokens(result.answer) if container.settings.llm_provider != "none" else 0
    model_used = (
        getattr(container.providers.llm, "last_model", None) or container.settings.llm_model
        if container.settings.llm_provider != "none"
        else "none"
    )
    await container.telemetry.record_usage(
        tenant.id,
        endpoint="/chat/query",
        provider=container.settings.llm_provider,
        model=model_used,
        prompt_tokens=prompt_toks if container.settings.llm_provider != "none" else 0,
        completion_tokens=completion_toks,
        latency_ms=result.total_ms,
        status="error" if result.error else "ok",
    )
    if any("gömülü talimat" in w for w in result.warnings):
        await container.telemetry.record_audit(
            tenant.id,
            actor_type="tenant",
            actor_label=tenant.slug,
            action="security.prompt_injection_flagged",
            resource="/chat/query",
            status="blocked",
            details="Belge içeriğinde gömülü talimat girişimi etkisizleştirildi.",
        )
    return ChatResponse.from_result(result, departments, suggestion)
