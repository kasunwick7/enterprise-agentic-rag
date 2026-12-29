"""End-to-end ingestion against in-memory indexes and a fake embedder (no network)."""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest

from bank_assistant.ingestion.pipeline import IngestionPipeline
from bank_assistant.knowledge.chunker import Chunker
from bank_assistant.knowledge.document_store import JsonDocumentStore
from bank_assistant.retrieval.bm25 import BM25Encoder
from bank_assistant.retrieval.vector_index import InMemoryIndex

CORPUS = Path(__file__).resolve().parents[3] / "data" / "corpus"
DOCS = ["INC-2025-0012", "ARC-PAY-001", "POL-CUS-001"]


class FakeEmbedder:
    model_id = "fake:embed"
    dimensions = 4

    def __init__(self) -> None:
        self.embedded: list[str] = []

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.embedded.extend(texts)
        return [[float(len(t)), 0.0, 0.0, 1.0] for t in texts]

    async def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class Harness:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.catalog_path = root / "corpus" / "catalog.json"
        catalog = json.loads((CORPUS / "catalog.json").read_text())
        self.catalog = {
            **catalog,
            "documents": [d for d in catalog["documents"] if d["doc_id"] in DOCS],
        }
        for doc in self.catalog["documents"]:
            target = root / "corpus" / doc["file"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(CORPUS / doc["file"], target)
        self.save_catalog()
        self.embedder = FakeEmbedder()
        self.dense, self.sparse = InMemoryIndex("dense"), InMemoryIndex("sparse")
        self.store = JsonDocumentStore(root / "processed" / "documents")

    def save_catalog(self) -> None:
        self.catalog_path.write_text(json.dumps(self.catalog))

    def doc(self, doc_id: str) -> dict:  # type: ignore[type-arg]
        return next(d for d in self.catalog["documents"] if d["doc_id"] == doc_id)

    def pipeline(self) -> IngestionPipeline:
        return IngestionPipeline(
            catalog_path=self.catalog_path,
            chunker=Chunker(),
            embedder=self.embedder,
            dense=self.dense,
            sparse=self.sparse,
            store=self.store,
            bm25_stats_path=self.root / "processed" / "bm25_stats.json",
        )


@pytest.fixture
def h(tmp_path: Path) -> Harness:
    return Harness(tmp_path)


async def test_first_run_indexes_every_chunk_by_classification(h: Harness) -> None:
    report = await h.pipeline().run()
    assert (report.documents, report.embedded, report.failed) == (3, 3, {})
    dense = await h.dense.namespace_counts()
    assert set(dense) == {"internal", "confidential", "public"}
    assert dense == await h.sparse.namespace_counts()
    assert sum(dense.values()) == report.chunks == len(h.embedder.embedded)

    record = h.dense.namespaces["internal"]["INC-2025-0012#000"]
    assert record.metadata["root_cause_category"] == "connection_pool_exhaustion"
    assert record.metadata["created_ts"] > 0
    assert BM25Encoder.load(h.root / "processed" / "bm25_stats.json").stats.n_docs == report.chunks


async def test_second_run_skips_unchanged_documents(h: Harness) -> None:
    await h.pipeline().run()
    h.embedder.embedded.clear()
    report = await h.pipeline().run()
    assert (report.embedded, report.skipped_unchanged) == (0, 3)
    assert h.embedder.embedded == []  # no embedding cost for unchanged docs


async def test_up_to_date_only_after_a_complete_run_with_no_changes_since(h: Harness) -> None:
    assert not await h.pipeline().up_to_date()  # nothing ingested yet
    await h.pipeline().run()
    assert await h.pipeline().up_to_date()

    h.doc("INC-2025-0012")["access_level"] = "restricted"  # changed
    h.save_catalog()
    assert not await h.pipeline().up_to_date()
    await h.pipeline().run()
    h.catalog["documents"].pop()  # removed: its vectors still have to be deleted
    h.save_catalog()
    assert not await h.pipeline().up_to_date()
    await h.pipeline().run()
    assert await h.pipeline().up_to_date()
    (h.root / "processed" / "bm25_stats.json").unlink()
    assert not await h.pipeline().up_to_date()


async def test_reclassified_document_moves_namespace(h: Harness) -> None:
    await h.pipeline().run()
    h.doc("INC-2025-0012")["access_level"] = "restricted"
    h.save_catalog()
    report = await h.pipeline().run()
    assert report.embedded == 1
    assert not await h.dense.list_ids("INC-2025-0012#", "internal")
    assert await h.dense.list_ids("INC-2025-0012#", "restricted")
    assert not await h.sparse.list_ids("INC-2025-0012#", "internal")


async def test_document_removed_from_catalog_is_deleted(h: Harness) -> None:
    await h.pipeline().run()
    h.catalog["documents"] = [d for d in h.catalog["documents"] if d["doc_id"] != "POL-CUS-001"]
    h.save_catalog()
    report = await h.pipeline().run()
    assert report.removed == 1
    assert "public" not in await h.dense.namespace_counts()
    assert await h.store.get("POL-CUS-001") is None


async def test_tampered_pdf_fails_alone(h: Harness) -> None:
    pdf = h.root / "corpus" / h.doc("ARC-PAY-001")["file"]
    pdf.write_bytes(pdf.read_bytes() + b"%tampered")
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() != h.doc("ARC-PAY-001")["sha256"]
    report = await h.pipeline().run()
    assert "ARC-PAY-001" in report.failed
    assert "sha256 mismatch" in report.failed["ARC-PAY-001"]
    assert report.embedded == 2


async def test_the_poisoned_vendor_note_is_flagged_at_ingestion(tmp_path: Path) -> None:
    h = Harness.__new__(Harness)
    DOCS.append("MTG-PAY-2026-03")
    try:
        Harness.__init__(h, tmp_path)
    finally:
        DOCS.remove("MTG-PAY-2026-03")
    report = await h.pipeline().run()
    assert len(report.quarantined_chunks) == 1
    [chunk_id] = report.quarantined_chunks
    assert chunk_id.startswith("MTG-PAY-2026-03#")
    record = h.dense.namespaces["internal"][chunk_id]
    assert record.metadata["quarantined"] is True
    others = [r for ns in h.dense.namespaces.values() for cid, r in ns.items() if cid != chunk_id]
    assert others
    assert all("quarantined" not in r.metadata for r in others)
