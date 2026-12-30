"""Document store: full parsed documents, for reading whole sections (RLM) and for ingestion
bookkeeping.

The vector indexes hold *chunks* for search. The research agent also needs to list documents and
read a complete section ("read the Root Cause of INC-2025-0012"), which chunk search does poorly.
The store also remembers each document's **fingerprint**, so ingestion can skip documents that
have not changed and avoid paying for embeddings twice.

The JSON-file adapter is for local development. A Postgres adapter replaces it once the
database joins the stack, behind the same port.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from bank_assistant.knowledge.models import CatalogEntry


class StoredSection(BaseModel):
    heading_path: tuple[str, ...]
    text: str
    page_start: int
    page_end: int


class StoredDocument(BaseModel):
    metadata: CatalogEntry
    title: str
    page_count: int
    sections: list[StoredSection]
    chunk_ids: list[str]
    fingerprint: str
    ingested_at: dt.datetime


class DocumentStore(Protocol):
    async def get(self, doc_id: str) -> StoredDocument | None: ...

    async def put(self, document: StoredDocument) -> None: ...

    async def delete(self, doc_id: str) -> None: ...

    async def list_all(self) -> list[StoredDocument]: ...


class JsonDocumentStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory

    def _path(self, doc_id: str) -> Path:
        return self.directory / f"{doc_id}.json"

    async def get(self, doc_id: str) -> StoredDocument | None:
        path = self._path(doc_id)
        if not path.exists():
            return None
        # File IO is blocking; run it in a worker thread so the event loop stays responsive.
        raw = await asyncio.to_thread(path.read_text, encoding="utf-8")
        return StoredDocument.model_validate_json(raw)

    async def put(self, document: StoredDocument) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        payload = document.model_dump_json(indent=2)
        await asyncio.to_thread(
            self._path(document.metadata.doc_id).write_text, payload, encoding="utf-8"
        )

    async def delete(self, doc_id: str) -> None:
        await asyncio.to_thread(self._path(doc_id).unlink, missing_ok=True)

    async def list_all(self) -> list[StoredDocument]:
        if not self.directory.exists():
            return []
        paths = sorted(self.directory.glob("*.json"))
        raws = await asyncio.gather(
            *(asyncio.to_thread(p.read_text, encoding="utf-8") for p in paths)
        )
        return [StoredDocument.model_validate_json(raw) for raw in raws]
