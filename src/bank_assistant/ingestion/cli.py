"""Command-line entry point for ingestion.

uv run bank-ingest              # incremental: only changed documents are embedded
uv run bank-ingest --force      # re-embed everything
uv run bank-ingest --dry-run    # parse + chunk only, no external calls
uv run bank-ingest --if-changed # do nothing if every document is already ingested
"""

from __future__ import annotations

import argparse
import statistics
import sys

from bank_assistant import aio
from bank_assistant.config import Settings, get_settings
from bank_assistant.errors import AppError, ConfigurationError
from bank_assistant.ingestion.pipeline import IngestionPipeline, IngestionReport
from bank_assistant.knowledge.chunker import Chunker
from bank_assistant.knowledge.document_store import JsonDocumentStore
from bank_assistant.logging_setup import configure_logging, get_logger
from bank_assistant.retrieval.embeddings import build_embedder
from bank_assistant.retrieval.vector_index import InMemoryIndex, PineconeIndexes

log = get_logger(__name__)


def _pipeline(settings: Settings, dense: object, sparse: object) -> IngestionPipeline:
    cfg = settings.ingestion
    return IngestionPipeline(
        catalog_path=cfg.catalog_path,
        chunker=Chunker(cfg.chunk_tokens, cfg.chunk_overlap_tokens),
        embedder=build_embedder(settings),
        dense=dense,  # type: ignore[arg-type]
        sparse=sparse,  # type: ignore[arg-type]
        store=JsonDocumentStore(cfg.documents_dir),
        bm25_stats_path=cfg.bm25_stats_path,
    )


async def _dry_run(settings: Settings) -> None:
    prepared = await _pipeline(settings, InMemoryIndex(), InMemoryIndex()).prepare_only()
    sizes = [c.token_estimate for p in prepared for c in p.chunks]
    print(f"{len(prepared)} documents, {len(sizes)} chunks")
    print(f"chunk tokens: min {min(sizes)}, median {statistics.median(sizes)}, max {max(sizes)}")


async def _up_to_date(settings: Settings) -> bool:
    return await _pipeline(settings, InMemoryIndex(), InMemoryIndex()).up_to_date()


async def _run(settings: Settings, force: bool) -> IngestionReport:
    if settings.pinecone_api_key is None:
        raise ConfigurationError("PINECONE_API_KEY is required for ingestion")
    async with PineconeIndexes(
        api_key=settings.pinecone_api_key.get_secret_value(),
        settings=settings.pinecone,
        dense_dimensions=settings.embedding.dimensions,
    ) as indexes:
        pipeline = _pipeline(settings, indexes.dense, indexes.sparse)
        report = await pipeline.run(force=force)
        counts = {
            "dense": await indexes.dense.namespace_counts(),  # type: ignore[union-attr]
            "sparse": await indexes.sparse.namespace_counts(),  # type: ignore[union-attr]
        }
    print(
        f"documents={report.documents} embedded={report.embedded} "
        f"skipped={report.skipped_unchanged} removed={report.removed} chunks={report.chunks} "
        f"stale_deleted={report.stale_vectors_deleted} failed={len(report.failed)} "
        f"in {report.duration_s}s"
    )
    print(f"vectors per namespace: {counts}")
    for doc_id, error in report.failed.items():
        print(f"  FAILED {doc_id}: {error}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest the knowledge base into Pinecone.")
    parser.add_argument("--force", action="store_true", help="re-embed all documents")
    parser.add_argument("--if-changed", action="store_true", help="exit at once if nothing changed")
    parser.add_argument("--dry-run", action="store_true", help="parse and chunk only")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings)
    try:
        if args.dry_run:
            aio.run(_dry_run(settings))
            return 0
        if args.if_changed and not args.force and aio.run(_up_to_date(settings)):
            print("knowledge base is up to date")
            return 0
        report = aio.run(_run(settings, args.force))
        return 1 if report.failed else 0
    except AppError as exc:
        log.error("ingestion_aborted", code=exc.code, detail=exc.detail)
        return 2


if __name__ == "__main__":
    sys.exit(main())
