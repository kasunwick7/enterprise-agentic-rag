from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest
from pydantic import ValidationError

from bank_assistant.knowledge.models import AccessLevel, Catalog, DocumentMetadata

CORPUS = Path(__file__).resolve().parents[3] / "data" / "corpus"


def test_clearance_ordering() -> None:
    assert AccessLevel.CONFIDENTIAL.allows(AccessLevel.INTERNAL)
    assert not AccessLevel.INTERNAL.allows(AccessLevel.CONFIDENTIAL)
    assert AccessLevel.INTERNAL.readable_levels() == [AccessLevel.PUBLIC, AccessLevel.INTERNAL]


def test_created_ts_is_utc_epoch_seconds() -> None:
    meta = DocumentMetadata(
        doc_id="POL-SEC-001",
        title="Policy",
        department="security",
        document_type="policy",
        access_level="internal",
        created_date=dt.date(2025, 1, 1),
        owner="x",
    )
    assert meta.created_ts == 1735689600


@pytest.mark.parametrize("doc_id", ["pol-sec-001", "POLICY", "INC 2025 0012", "INC-2025-0012#003"])
def test_doc_id_format_is_enforced(doc_id: str) -> None:
    with pytest.raises(ValidationError):
        DocumentMetadata(
            doc_id=doc_id,
            title="Policy",
            department="security",
            document_type="policy",
            access_level="internal",
            created_date=dt.date(2025, 1, 1),
            owner="x",
        )


def test_catalog_rejects_duplicate_ids() -> None:
    raw = Catalog.model_validate_json((CORPUS / "catalog.json").read_text()).model_dump()
    raw["documents"].append(raw["documents"][0])
    with pytest.raises(ValidationError, match="duplicate"):
        Catalog.model_validate(raw)


def test_committed_catalog_matches_committed_pdfs() -> None:
    """Guards against editing YAML sources without regenerating (tools/generate_corpus.py)."""
    import hashlib

    catalog = Catalog.model_validate_json((CORPUS / "catalog.json").read_text())
    assert len(catalog.documents) == 46
    for entry in catalog.documents:
        assert hashlib.sha256((CORPUS / entry.file).read_bytes()).hexdigest() == entry.sha256
