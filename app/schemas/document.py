from __future__ import annotations

import datetime as dt
import uuid
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from app.schemas.common import ORMModel


class DocumentOut(ORMModel):
    id: uuid.UUID
    department: str
    filename: str
    file_type: str
    size_bytes: int
    status: Literal["processing", "ready", "failed"]
    error: str | None = None
    page_count: int
    chunk_count: int
    ocr_page_count: int = Field(default=0, description="Taranmış görüntüden okunan sayfa sayısı")
    skipped_page_count: int = Field(default=0, description="Okunamadığı için aramaya girmeyen sayfa sayısı")
    created_at: dt.datetime
    updated_at: dt.datetime


class UploadResponse(BaseModel):
    document: DocumentOut
    outcome: Literal["accepted", "indexed", "duplicate", "failed"]
    message: str


class DocumentList(BaseModel):
    items: list[DocumentOut]
    total: int
    limit: int
    offset: int


class DocumentPagePreview(BaseModel):
    page: int | None = None
    chunk_index: int
    text: str


class DocumentPreviewOut(BaseModel):
    document: DocumentOut
    pages: list[DocumentPagePreview]


# --------------------------------------------------------------------------- metin aktarımı
# Ekosistem sözleşmesi (ECOSYSTEM.md): diğer servisler (ör. b2b-sales-intelligence) dosya
# değil yapılandırılmış metin gönderir. Kimlik başına tek belge tutulur (upsert).
ExternalId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9._:-]{1,200}$")]
MetadataValue = str | int | float | bool | None

INGEST_MAX_DOCUMENTS = 50
INGEST_MAX_TEXT_CHARS = 200_000


class IngestDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: ExternalId = Field(description="Kaynak sistemdeki kalıcı kimlik; aynı kimlik tekrar gelirse belge güncellenir")
    title: str | None = Field(default=None, max_length=200)
    text: str = Field(min_length=1, max_length=INGEST_MAX_TEXT_CHARS)
    metadata: dict[str, MetadataValue] = Field(default_factory=dict, max_length=50)


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    department: str = Field(min_length=1, max_length=100, examples=["Satış"])
    source: str = Field(default="external", pattern=r"^[a-z0-9-]{1,64}$", examples=["b2b-sales-intelligence"])
    documents: list[IngestDocument] = Field(min_length=1, max_length=INGEST_MAX_DOCUMENTS)

    @model_validator(mode="after")
    def _unique_ids(self) -> "IngestRequest":
        ids = [d.id for d in self.documents]
        if len(ids) != len(set(ids)):
            raise ValueError("Aynı istekte tekrar eden belge kimliği var.")
        return self


class IngestItemResult(BaseModel):
    id: str
    document_id: uuid.UUID | None = None
    outcome: Literal["accepted", "indexed", "duplicate", "failed"]
    message: str


class IngestResponse(BaseModel):
    accepted: int
    duplicates: int
    failed: int
    items: list[IngestItemResult]
