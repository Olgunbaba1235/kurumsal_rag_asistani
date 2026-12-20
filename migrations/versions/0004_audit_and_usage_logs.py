"""Denetim kayıtları (audit_logs) ve token/maliyet takibi (usage_logs) + FORCE RLS

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-20

Yalnızca ekler: mevcut tablolar korunur.
- ``audit_logs``: tenant kapsamlı, FORCE RLS, rag_app için yalnız SELECT + INSERT (append-only).
- ``usage_logs``: tenant kapsamlı, FORCE RLS, rag_app için yalnız SELECT + INSERT (append-only).
- ``tenants``: isteğe bağlı aylık sorgu/token kota sütunları (varsayılan ticari pilot limitleri).
"""

from __future__ import annotations

import os
import re
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

APP_ROLE = os.getenv("DB_APP_ROLE", "rag_app")
if not re.fullmatch(r"[a-z_][a-z0-9_]{0,62}", APP_ROLE):
    raise ValueError(f"Geçersiz DB_APP_ROLE: {APP_ROLE!r}")

TENANT_PREDICATE = "tenant_id = NULLIF(current_setting('app.tenant_id', true), '')::uuid"
NEW_TABLES = ("audit_logs", "usage_logs")


def upgrade() -> None:
    op.add_column(
        "tenants",
        sa.Column("monthly_query_limit", sa.Integer(), nullable=False, server_default="5000"),
    )
    op.add_column(
        "tenants",
        sa.Column("monthly_token_limit", sa.Integer(), nullable=False, server_default="2000000"),
    )

    op.create_table(
        "audit_logs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("actor_type", sa.String(16), nullable=False),
        sa.Column("actor_label", sa.String(120), nullable=False),
        sa.Column("action", sa.String(64), nullable=False),
        sa.Column("resource", sa.String(200), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="ok"),
        sa.Column("details", sa.Text(), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE", name="fk_audit_logs_tenant"),
    )
    op.create_index("ix_audit_logs_tenant_created", "audit_logs", ["tenant_id", "created_at"])

    op.create_table(
        "usage_logs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("tenant_id", sa.Uuid(), nullable=False),
        sa.Column("endpoint", sa.String(64), nullable=False),
        sa.Column("provider", sa.String(32), nullable=False),
        sa.Column("model", sa.String(64), nullable=False, server_default="none"),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("completion_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("total_tokens", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("estimated_cost_usd", sa.Numeric(12, 6), nullable=False, server_default="0"),
        sa.Column("latency_ms", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.String(16), nullable=False, server_default="ok"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE", name="fk_usage_logs_tenant"),
        sa.CheckConstraint("prompt_tokens >= 0 AND completion_tokens >= 0 AND total_tokens >= 0", name="ck_usage_tokens"),
    )
    op.create_index("ix_usage_logs_tenant_created", "usage_logs", ["tenant_id", "created_at"])

    for table in NEW_TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        op.execute(f"ALTER TABLE {table} FORCE ROW LEVEL SECURITY")
        op.execute(
            f"CREATE POLICY tenant_isolation ON {table} USING ({TENANT_PREDICATE}) WITH CHECK ({TENANT_PREDICATE})"
        )
        # Append-only: rag_app yalnizca okuyabilir ve ekleyebilir; gecmis kayitlari degistiremez/silemez.
        op.execute(f"GRANT SELECT, INSERT ON {table} TO {APP_ROLE}")


def downgrade() -> None:
    for table in NEW_TABLES:
        op.execute(f"REVOKE ALL ON {table} FROM {APP_ROLE}")
        op.drop_table(table)
    op.drop_column("tenants", "monthly_token_limit")
    op.drop_column("tenants", "monthly_query_limit")
