"""Belgelere OCR ile okunan ve okunamayan sayfa sayısı sütunları

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-25

Yalnızca ekler; mevcut belgelerde iki değer de 0 olur.
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    for column in ("ocr_page_count", "skipped_page_count"):
        op.add_column("documents", sa.Column(column, sa.Integer(), nullable=False, server_default="0"))


def downgrade() -> None:
    for column in ("skipped_page_count", "ocr_page_count"):
        op.drop_column("documents", column)
