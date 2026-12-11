"""The knowledge-base domain model: what a document *is*, independent of storage.

The **catalog** is the authoritative record of every document's metadata, like the metadata
store of an enterprise document-management system. Classification (``access_level``) comes from
the catalog and never from the file itself: anyone can edit a PDF's properties, but the catalog
is governed. Retrieval security (namespaces per access level, ADR 005) depends on this.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


class Department(StrEnum):
    PAYMENTS = "payments"
    CARDS = "cards"
    CORE_BANKING = "core_banking"
    DIGITAL_CHANNELS = "digital_channels"
    SECURITY = "security"
    RISK_COMPLIANCE = "risk_compliance"
    HR = "hr"
    TECHNOLOGY = "technology"


class DocumentType(StrEnum):
    POLICY = "policy"
    ARCHITECTURE = "architecture"
    RUNBOOK = "runbook"
    INCIDENT = "incident"
    PRODUCT_SPEC = "product_spec"
    MEETING_NOTES = "meeting_notes"


class AccessLevel(StrEnum):
    """Data classification, lowest to highest. Each level is also a Pinecone namespace."""

    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"

    @property
    def rank(self) -> int:
        return list(AccessLevel).index(self)

    def allows(self, other: AccessLevel) -> bool:
        """Can a caller cleared to ``self`` read a document classified ``other``?"""
        return other.rank <= self.rank

    def readable_levels(self) -> list[AccessLevel]:
        return [level for level in AccessLevel if self.allows(level)]


DocId = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}-[A-Z0-9]+(-[A-Z0-9]+)*$")]
Tag = Annotated[str, StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")]
AttributeValue = str | int


class DocumentMetadata(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: DocId
    title: str = Field(min_length=3, max_length=200)
    department: Department
    document_type: DocumentType
    access_level: AccessLevel
    created_date: dt.date
    owner: str
    tags: tuple[Tag, ...] = ()
    # Type-specific structured fields, e.g. incidents: service, severity, root_cause_category.
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @property
    def created_ts(self) -> int:
        """Epoch seconds (UTC midnight). Pinecone range filters ($gte/$lt) only work on numbers."""
        return int(dt.datetime.combine(self.created_date, dt.time(), tzinfo=dt.UTC).timestamp())


class CatalogEntry(DocumentMetadata):
    file: str = Field(description="PDF path relative to the catalog file")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$", description="integrity check of the PDF bytes")


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: int = 1
    documents: list[CatalogEntry]

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        counts = Counter(d.doc_id for d in self.documents)
        duplicates = [doc_id for doc_id, n in counts.items() if n > 1]
        if duplicates:
            raise ValueError(f"duplicate doc_id(s) in catalog: {sorted(duplicates)}")
        return self
