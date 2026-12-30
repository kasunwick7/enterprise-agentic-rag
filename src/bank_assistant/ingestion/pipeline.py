"""Ingestion: catalog + PDFs → parsed sections → chunks → dense + sparse vectors in Pinecone.

Properties we want, and how we get them:

- **Idempotent.** Chunk ids are deterministic, so re-running overwrites instead of duplicating.
- **Incremental.** Each document has a *fingerprint* (PDF hash, metadata, chunker settings,
  embedding model). Unchanged documents are not re-embedded, which saves time and API quota.
- **Self-cleaning.** If a document shrinks from 5 chunks to 3, chunks 3 and 4 are deleted. If
  its classification changes, its vectors move namespace. If it leaves the catalog, its vectors
  are removed.
- **Crash-safe.** A document is recorded in the document store only *after* its vectors are
  written. If the run dies half-way, the next run simply redoes the unfinished documents.
- **Fault-isolated.** A corrupt or tampered PDF fails that one document, not the whole run.
- **Integrity-checked.** The PDF's sha256 must match the catalog. A file changed outside the
  document management system is rejected.

BM25 statistics are corpus-wide, so every run refits them over *all* chunks and re-encodes all
sparse vectors. That is cheap (no API calls) and keeps length normalisation consistent.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bank_assistant.guardrails.injection import is_injection, scan_content
from bank_assistant.knowledge.chunker import CHUNKER_VERSION, Chunk, Chunker
from bank_assistant.knowledge.document_store import DocumentStore, StoredDocument, StoredSection
from bank_assistant.knowledge.models import Catalog, CatalogEntry
from bank_assistant.knowledge.pdf_parser import ParsedDocument, parse_pdf
from bank_assistant.logging_setup import get_logger
from bank_assistant.retrieval.bm25 import BM25Encoder
from bank_assistant.retrieval.embeddings import Embedder
from bank_assistant.retrieval.vector_index import VectorIndex, VectorRecord

log = get_logger(__name__)


@dataclass
class PreparedDocument:
    entry: CatalogEntry
    parsed: ParsedDocument
    chunks: list[Chunk]
    fingerprint: str

    @property
    def namespace(self) -> str:
        return self.entry.access_level.value


@dataclass
class IngestionReport:
    documents: int = 0
    embedded: int = 0
    skipped_unchanged: int = 0
    removed: int = 0
    failed: dict[str, str] = field(default_factory=dict)
    chunks: int = 0
    stale_vectors_deleted: int = 0
    quarantined_chunks: list[str] = field(default_factory=list)  # chunk ids flagged (ADR 009)
    duration_s: float = 0.0


def chunk_metadata(entry: CatalogEntry, chunk: Chunk) -> dict[str, Any]:
    """Everything a search hit needs for filtering and attribution, without a second lookup."""
    reserved = {
        "doc_id": entry.doc_id,
        "title": entry.title,
        "department": entry.department.value,
        "document_type": entry.document_type.value,
        "access_level": entry.access_level.value,
        "created_date": entry.created_date.isoformat(),
        "created_ts": entry.created_ts,
        "owner": entry.owner,
        "tags": list(entry.tags),
        "section": chunk.section,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "chunk_index": chunk.index,
        "text": chunk.text,
        "source_file": entry.file,
    }
    # A chunk that addresses the model (indirect prompt injection) is indexed but marked, so
    # retrieval withholds it from every model call and the activity panel reports it (ADR 009).
    # Only flagged chunks carry the key: unflagged metadata is unchanged.
    if is_injection(scan_content(chunk.text)):
        reserved["quarantined"] = True
    # Type-specific attributes (service, severity, root_cause_category, ...) become filterable.
    extra = {k: v for k, v in entry.attributes.items() if k not in reserved}
    return {**reserved, **extra}


class IngestionPipeline:
    def __init__(
        self,
        *,
        catalog_path: Path,
        chunker: Chunker,
        embedder: Embedder,
        dense: VectorIndex,
        sparse: VectorIndex,
        store: DocumentStore,
        bm25_stats_path: Path,
    ) -> None:
        self.catalog_path = catalog_path
        self.chunker = chunker
        self.embedder = embedder
        self.dense = dense
        self.sparse = sparse
        self.store = store
        self.bm25_stats_path = bm25_stats_path

    # --- public --------------------------------------------------------------------------------

    async def run(self, *, force: bool = False) -> IngestionReport:
        started = time.perf_counter()
        report = IngestionReport()
        catalog = Catalog.model_validate_json(self.catalog_path.read_text(encoding="utf-8"))
        report.documents = len(catalog.documents)

        prepared = await self._prepare_all(catalog, report)
        report.chunks = sum(len(p.chunks) for p in prepared)
        report.quarantined_chunks = [
            c.chunk_id for p in prepared for c in p.chunks if is_injection(scan_content(c.text))
        ]
        if report.quarantined_chunks:
            log.warning("ingestion_quarantined", chunks=report.quarantined_chunks)

        encoder = BM25Encoder().fit(c.text for p in prepared for c in p.chunks)

        previous = {p.entry.doc_id: await self.store.get(p.entry.doc_id) for p in prepared}
        changed = [
            p
            for p in prepared
            if force
            or previous[p.entry.doc_id] is None
            or previous[p.entry.doc_id].fingerprint != p.fingerprint  # type: ignore[union-attr]
        ]
        report.skipped_unchanged = len(prepared) - len(changed)
        log.info(
            "ingestion_plan", documents=len(prepared), changed=len(changed), chunks=report.chunks
        )

        await self._upsert_dense(changed)
        await self._upsert_sparse(prepared, encoder)
        for p in changed:
            report.stale_vectors_deleted += await self._delete_stale(p, previous[p.entry.doc_id])
            await self.store.put(self._to_stored(p))  # only after vectors are written
        report.embedded = len(changed)

        report.removed = await self._remove_missing({e.doc_id for e in catalog.documents})
        encoder.save(self.bm25_stats_path)
        report.duration_s = round(time.perf_counter() - started, 2)
        log.info("ingestion_done", **report.__dict__)
        return report

    async def up_to_date(self) -> bool:
        """True if a run would change nothing. Local files only: no API is called, so a
        restart of the stack neither spends quota nor depends on Pinecone being up."""
        if not self.bm25_stats_path.exists():
            return False
        catalog = Catalog.model_validate_json(self.catalog_path.read_text(encoding="utf-8"))
        stored = {d.metadata.doc_id: d.fingerprint for d in await self.store.list_all()}
        return stored == {e.doc_id: self._fingerprint(e) for e in catalog.documents}

    async def prepare_only(self) -> list[PreparedDocument]:
        """Parse and chunk without touching any external service (``--dry-run``)."""
        catalog = Catalog.model_validate_json(self.catalog_path.read_text(encoding="utf-8"))
        return await self._prepare_all(catalog, IngestionReport())

    # --- steps ---------------------------------------------------------------------------------

    async def _prepare_all(
        self, catalog: Catalog, report: IngestionReport
    ) -> list[PreparedDocument]:
        async def prepare(entry: CatalogEntry) -> PreparedDocument | None:
            try:
                # PDF parsing is CPU-bound; a thread keeps the event loop free.
                return await asyncio.to_thread(self._prepare, entry)
            except Exception as exc:
                log.error("document_failed", doc_id=entry.doc_id, error=repr(exc))
                report.failed[entry.doc_id] = repr(exc)
                return None

        results = await asyncio.gather(*(prepare(e) for e in catalog.documents))
        return [r for r in results if r is not None]

    def _prepare(self, entry: CatalogEntry) -> PreparedDocument:
        data = (self.catalog_path.parent / entry.file).read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if actual != entry.sha256:
            raise ValueError(
                f"sha256 mismatch for {entry.file}: catalog {entry.sha256[:12]}, file {actual[:12]}"
            )
        parsed = parse_pdf(data)
        chunks = self.chunker.chunk(entry, parsed)
        if not chunks:
            raise ValueError(f"{entry.file} produced no text")
        return PreparedDocument(entry, parsed, chunks, self._fingerprint(entry))

    def _fingerprint(self, entry: CatalogEntry) -> str:
        parts = {
            "metadata": entry.model_dump(mode="json"),
            "chunker": [CHUNKER_VERSION, self.chunker.max_tokens],
            "embedding": [self.embedder.model_id, self.embedder.dimensions],
        }
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    async def _upsert_dense(self, documents: list[PreparedDocument]) -> None:
        pairs = [(p, c) for p in documents for c in p.chunks]
        if not pairs:
            return
        # One embedding call for all changed chunks: the embedder batches them efficiently.
        vectors = await self.embedder.embed_documents([c.text for _, c in pairs])
        by_namespace: dict[str, list[VectorRecord]] = defaultdict(list)
        for (doc, chunk), vector in zip(pairs, vectors, strict=True):
            by_namespace[doc.namespace].append(
                VectorRecord(chunk.chunk_id, chunk_metadata(doc.entry, chunk), values=vector)
            )
        await asyncio.gather(*(self.dense.upsert(recs, ns) for ns, recs in by_namespace.items()))

    async def _upsert_sparse(self, documents: list[PreparedDocument], encoder: BM25Encoder) -> None:
        by_namespace: dict[str, list[VectorRecord]] = defaultdict(list)
        for doc in documents:
            for chunk in doc.chunks:
                sparse = encoder.encode_document(chunk.text)
                if sparse:
                    by_namespace[doc.namespace].append(
                        VectorRecord(
                            chunk.chunk_id, chunk_metadata(doc.entry, chunk), sparse=sparse
                        )
                    )
        await asyncio.gather(*(self.sparse.upsert(recs, ns) for ns, recs in by_namespace.items()))

    async def _delete_stale(self, doc: PreparedDocument, previous: StoredDocument | None) -> int:
        """Delete vectors the previous version had and this version doesn't."""
        if previous is None:
            return 0
        old_namespace = previous.metadata.access_level.value
        current_ids = {c.chunk_id for c in doc.chunks}
        if old_namespace != doc.namespace:
            stale = list(previous.chunk_ids)  # whole document moved classification
        else:
            stale = [i for i in previous.chunk_ids if i not in current_ids]
        await asyncio.gather(
            self.dense.delete(stale, old_namespace), self.sparse.delete(stale, old_namespace)
        )
        return len(stale)

    async def _remove_missing(self, catalog_ids: set[str]) -> int:
        removed = 0
        for stored in await self.store.list_all():
            doc_id = stored.metadata.doc_id
            if doc_id in catalog_ids:
                continue
            namespace = stored.metadata.access_level.value
            await asyncio.gather(
                self.dense.delete(stored.chunk_ids, namespace),
                self.sparse.delete(stored.chunk_ids, namespace),
            )
            await self.store.delete(doc_id)
            log.info("document_removed", doc_id=doc_id)
            removed += 1
        return removed

    @staticmethod
    def _to_stored(doc: PreparedDocument) -> StoredDocument:
        return StoredDocument(
            metadata=doc.entry,
            title=doc.parsed.title or doc.entry.title,
            page_count=doc.parsed.page_count,
            sections=[
                StoredSection(
                    heading_path=s.heading_path,
                    text=s.text,
                    page_start=s.page_start,
                    page_end=s.page_end,
                )
                for s in doc.parsed.sections
            ],
            chunk_ids=[c.chunk_id for c in doc.chunks],
            fingerprint=doc.fingerprint,
            ingested_at=dt.datetime.now(dt.UTC),
        )
