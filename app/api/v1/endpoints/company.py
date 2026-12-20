"""Şirket yönetimi: üyeler, davetler, sahiplik, API anahtarı.

Yetki kararları servis katmanında ``app.core.permissions`` ile verilir. Başka şirketin
üyesi veya daveti RLS nedeniyle görünmez → 404.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, HTTPException, Query, Response, status
from pydantic import BaseModel, Field

from app.api.deps import Container, CurrentPrincipal
from app.core.permissions import Role
from app.models import Tenant
from app.schemas.auth import (
    ApiKeyRotated,
    InvitationCreate,
    InvitationCreated,
    InvitationOut,
    MemberOut,
    MemberUpdate,
    OwnershipTransfer,
    RevokedSessions,
)
from app.schemas.common import ErrorResponse
from app.core.security import key_preview

router = APIRouter()
_ERR = {403: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}}


def _inv(i) -> dict:  # noqa: ANN001
    return {
        "id": i.id, "email": i.email, "role": i.role, "departments": list(i.departments),
        "grants_owner": i.grants_owner, "expires_at": i.expires_at, "accepted_at": i.accepted_at,
        "revoked_at": i.revoked_at, "created_at": i.created_at,
    }


@router.get("/members", response_model=list[MemberOut], summary="Şirket üyeleri", responses=_ERR)
async def list_members(principal: CurrentPrincipal, container: Container) -> list[MemberOut]:
    rows = await container.auth.list_members(principal)
    return [
        MemberOut(
            membership_id=m.id, user_id=u.id, email=u.email, full_name=u.full_name, role=m.role,
            is_owner=m.is_owner, departments=list(m.departments), status=m.status, created_at=m.created_at,
        )
        for m, u in rows
    ]


@router.patch(
    "/members/{membership_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Üyenin rolünü, departmanlarını veya durumunu (askıya alma) değiştir",
    responses=_ERR,
)
async def update_member(
    membership_id: uuid.UUID, body: MemberUpdate, principal: CurrentPrincipal, container: Container
) -> Response:
    await container.auth.update_member(
        principal, membership_id, role=body.role, departments=body.departments, status=body.status
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/members/{membership_id}/revoke-sessions",
    response_model=RevokedSessions,
    summary="Üyenin tüm oturumlarını sonlandır",
    responses=_ERR,
)
async def revoke_member_sessions(
    membership_id: uuid.UUID, principal: CurrentPrincipal, container: Container
) -> RevokedSessions:
    return RevokedSessions(revoked=await container.auth.revoke_member_sessions(principal, membership_id))


@router.post(
    "/invitations",
    response_model=InvitationCreated,
    status_code=status.HTTP_201_CREATED,
    summary="Davet oluştur (72 saat geçerli, tek kullanımlık)",
    responses={**_ERR, 409: {"model": ErrorResponse}},
)
async def create_invitation(
    body: InvitationCreate, principal: CurrentPrincipal, container: Container
) -> InvitationCreated:
    issued = await container.auth.invite(
        principal, email=body.email, role=body.role, departments=body.departments, grants_owner=body.grants_owner
    )
    return InvitationCreated(**_inv(issued.invitation), token=issued.token)


@router.get("/invitations", response_model=list[InvitationOut], summary="Davetler", responses=_ERR)
async def list_invitations(principal: CurrentPrincipal, container: Container) -> list[InvitationOut]:
    return [InvitationOut(**_inv(i)) for i in await container.auth.list_invitations(principal)]


@router.delete(
    "/invitations/{invitation_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Daveti iptal et", responses=_ERR
)
async def revoke_invitation(invitation_id: uuid.UUID, principal: CurrentPrincipal, container: Container) -> Response:
    await container.auth.revoke_invitation(principal, invitation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/transfer-ownership",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Sahipliği aktif bir admin'e devret",
    responses=_ERR,
)
async def transfer_ownership(body: OwnershipTransfer, principal: CurrentPrincipal, container: Container) -> Response:
    await container.auth.transfer_ownership(principal, body.membership_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/api-key/rotate",
    response_model=ApiKeyRotated,
    summary="Şirket API anahtarını yenile (yalnızca sahip)",
    responses=_ERR,
)
async def rotate_api_key(principal: CurrentPrincipal, container: Container) -> ApiKeyRotated:
    key = await container.auth.rotate_api_key(principal)
    await container.telemetry.record_audit(
        principal.tenant.id,
        actor_type=principal.actor.via.value,
        actor_label=str(principal.user_id or principal.tenant.slug),
        action="company.api_key_rotated",
        resource=principal.tenant.slug,
        status="ok",
    )
    return ApiKeyRotated(api_key=key, api_key_preview=key_preview(key))


class DepartmentsUpdate(BaseModel):
    departments: list[str] = Field(min_length=1, max_length=30)


@router.get("/departments", summary="Şirket departman listesi", responses=_ERR)
async def get_departments(principal: CurrentPrincipal) -> dict:
    return {
        "company": principal.tenant.name,
        "slug": principal.tenant.slug,
        "defined": list(principal.tenant.defined_departments),
        "allowed": list(principal.tenant.departments),
    }


@router.patch("/departments", summary="Şirket departmanlarını güncelle (yalnızca admin/sahip)", responses=_ERR)
async def update_departments(
    body: DepartmentsUpdate, principal: CurrentPrincipal, container: Container
) -> dict:
    if not principal.actor.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Departman yönetimi yalnızca yöneticilere açıktır.")
    cleaned = list(dict.fromkeys(d.strip() for d in body.departments if d.strip()))
    if not cleaned:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "En az bir geçerli departman adı gereklidir.")
    async with container.db.tenant_session(principal.tenant.id) as session, session.begin():
        tenant = await session.get(Tenant, principal.tenant.id)
        if tenant is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Şirket bulunamadı.")
        tenant.departments = cleaned
    await container.telemetry.record_audit(
        principal.tenant.id,
        actor_type=principal.actor.via.value,
        actor_label=str(principal.user_id or principal.tenant.slug),
        action="company.departments_updated",
        resource=principal.tenant.slug,
        details=f"count={len(cleaned)}",
    )
    return {"departments": cleaned}


@router.get("/usage", summary="Kiracı kullanım, token, maliyet ve kota özeti", responses=_ERR)
async def get_usage(
    principal: CurrentPrincipal,
    container: Container,
    days: int = Query(default=30, ge=1, le=90),
) -> dict:
    if principal.actor.role == Role.USER:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Kullanım ve maliyet raporu yalnızca müdür ve yöneticilere açıktır.")
    summary = await container.telemetry.usage_summary(principal.tenant.id, days=days)
    summary["llm_provider"] = container.settings.llm_provider
    summary["embedding_provider"] = container.settings.embedding_provider
    summary["llm_model"] = container.settings.llm_model
    summary["fast_llm_model"] = container.settings.fast_llm_model
    return summary


@router.get("/audit", summary="Şirket güvenlik ve işlem denetim kayıtları (maskelenmiş)", responses=_ERR)
async def get_audit(
    principal: CurrentPrincipal,
    container: Container,
    limit: int = Query(default=50, ge=1, le=200),
) -> dict:
    if not principal.actor.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Denetim kayıtları yalnızca yöneticilere açıktır.")
    items = await container.telemetry.list_audit(principal.tenant.id, limit=limit)
    return {"items": items, "total": len(items)}
