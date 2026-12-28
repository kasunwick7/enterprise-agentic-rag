"""A small in-memory corpus and a scripted research "model" for the research-agent tests."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import BaseMessage

from bank_assistant.knowledge.document_store import StoredDocument, StoredSection
from bank_assistant.knowledge.models import (
    AccessLevel,
    CatalogEntry,
    Department,
    DocumentType,
)


def doc(
    doc_id: str,
    *,
    date: str = "2026-01-29",
    level: AccessLevel = AccessLevel.INTERNAL,
    kind: DocumentType = DocumentType.INCIDENT,
    department: Department = Department.PAYMENTS,
    sections: dict[str, str] | None = None,
    **attributes: str | int,
) -> StoredDocument:
    body = sections or {
        "Summary": f"{doc_id} summary: the service failed for 40 minutes.",
        "Root Cause": f"{doc_id} root cause: {attributes.get('root_cause_category', 'unknown')}.",
        "Action Items": f"{doc_id} action items: AI-1 fix it - status: open.",
    }
    meta = CatalogEntry(
        doc_id=doc_id,
        title=f"Title of {doc_id}",
        department=department,
        document_type=kind,
        access_level=level,
        created_date=dt.date.fromisoformat(date),
        owner="Owner Team",
        attributes=dict(attributes),
        file=f"{doc_id}.pdf",
        sha256=hashlib.sha256(doc_id.encode()).hexdigest(),
    )
    return StoredDocument(
        metadata=meta,
        title=meta.title,
        page_count=1,
        sections=[
            StoredSection(heading_path=(h,), text=t, page_start=1, page_end=1)
            for h, t in body.items()
        ],
        chunk_ids=[],
        fingerprint="f",
        ingested_at=dt.datetime(2026, 12, 1, tzinfo=dt.UTC),
    )


_IN, _CONF = "internal", "confidential"
_POOL, _TLS, _TP = "connection_pool_exhaustion", "tls_certificate_expiry", "third_party_timeout"
INCIDENTS = [  # doc_id, date, service, root cause, severity, access level
    ("INC-2025-0012", "2025-03-04", "payment-gateway", _POOL, "SEV2", _IN),
    ("INC-2026-0004", "2026-01-29", "payment-gateway", _POOL, "SEV1", _IN),
    ("INC-2026-0015", "2026-03-12", "instant-payments-hub", _TLS, "SEV2", _IN),
    ("INC-2026-0044", "2026-09-01", "card-auth-service", _TP, "SEV1", _CONF),
]


def corpus() -> list[StoredDocument]:
    incidents = [
        doc(
            doc_id,
            date=date,
            level=AccessLevel(level),
            service=service,
            root_cause_category=cause,
            severity=severity,
        )
        for doc_id, date, service, cause, severity, level in INCIDENTS
    ]
    policy = doc(
        "POL-PAY-001",
        date="2025-06-01",
        kind=DocumentType.POLICY,
        sections={"Purpose": "Payments policy.", "Scope": "All payments."},
    )
    return [*incidents, policy]


class MemoryDocumentStore:
    def __init__(self, documents: Sequence[StoredDocument]) -> None:
        self.documents = {d.metadata.doc_id: d for d in documents}
        self.loads = 0

    async def get(self, doc_id: str) -> StoredDocument | None:
        return self.documents.get(doc_id)

    async def put(self, document: StoredDocument) -> None:
        self.documents[document.metadata.doc_id] = document

    async def delete(self, doc_id: str) -> None:
        self.documents.pop(doc_id, None)

    async def list_all(self) -> list[StoredDocument]:
        self.loads += 1
        return list(self.documents.values())


INCIDENTS_PROGRAM = """\
docs = list_documents(type="incident")
note(f"{len(docs)} incidents")
for cause, n in count_by(docs, "root_cause_category").items():
    note(f"{cause}: {n}")
for d in docs:
    collect(d["doc_id"], "Summary", "Root Cause")
"""


class ResearchBrain:
    """Plays the worker model: answers planner, analyst and reducer prompts.

    The analyst cites every section it is shown, one finding per document; the reducer
    merges everything into one finding. Each kind of call is counted."""

    def __init__(
        self, program: str | list[str] = INCIDENTS_PROGRAM, *, invent: bool = False
    ) -> None:
        self.programs = [program] if isinstance(program, str) else list(program)
        self.invent = invent  # cite a section id that does not exist
        self.counts = {"plan": 0, "analyze": 0, "reduce": 0}
        self.batches: list[list[str]] = []

    def __call__(self, messages: list[BaseMessage]) -> str | Exception:
        text = "\n".join(str(m.content) for m in messages)
        if "research planner" in text:
            self.counts["plan"] += 1
            code = self.programs.pop(0) if len(self.programs) > 1 else self.programs[0]
            return json.dumps({"rationale": "list incidents and read them", "code": code})
        if "research analyst" in text:
            self.counts["analyze"] += 1
            sections = re.findall(r'<section id="(S\d+)" doc="([^"]+)"', text)
            self.batches.append([s for s, _ in sections])
            by_doc: dict[str, list[str]] = {}
            for sid, doc_id in sections:
                by_doc.setdefault(doc_id, []).append(sid)
            findings = [
                {
                    "claim": f"{doc_id} had an outage",
                    "evidence": ids + (["S999"] if self.invent else []),
                }
                for doc_id, ids in by_doc.items()
            ]
            return json.dumps({"findings": findings})
        if "lead researcher" in text:
            self.counts["reduce"] += 1
            ids = sorted(set(re.findall(r"\bS\d+\b", text.split("Findings (claim", 1)[-1])))
            return json.dumps(
                {
                    "summary": "Pool exhaustion recurred.",
                    "findings": [{"claim": "Merged finding", "evidence": ids}],
                }
            )
        raise AssertionError(f"unexpected prompt: {text[:200]}")


def research_reply(code: str) -> dict[str, Any]:
    return {"rationale": "r", "code": code}
