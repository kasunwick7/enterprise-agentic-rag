"""Search the knowledge base from the terminal, or run the retrieval evaluation.

uv run bank-search "why do transfers fail on salary day" --clearance internal
uv run bank-search "pool exhaustion" --type incident --from 2025-12-11 --mode sparse
uv run bank-search --eval
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from bank_assistant import aio
from bank_assistant.config import get_settings
from bank_assistant.errors import AppError
from bank_assistant.evaluation.retrieval_eval import (
    CachingEmbedder,
    evaluate,
    format_reports,
    load_cases,
)
from bank_assistant.knowledge.models import AccessLevel, Department, DocumentType
from bank_assistant.logging_setup import configure_logging, get_logger
from bank_assistant.retrieval.embeddings import build_embedder
from bank_assistant.retrieval.factory import build_retriever, open_indexes
from bank_assistant.retrieval.filters import SearchFilters
from bank_assistant.retrieval.hybrid import RetrievalResult

log = get_logger(__name__)
DEFAULT_EVAL = Path("evals/retrieval_cases.yaml")


def _print_result(result: RetrievalResult) -> None:
    d = result.diagnostics
    print(f"\nnamespaces={d.namespaces} mode={d.mode} fusion={d.fusion} reranked={d.reranked}")
    print(
        f"candidates dense={d.dense_candidates} sparse={d.sparse_candidates} timings={d.timings_ms}"
    )
    if d.degraded:
        print(f"DEGRADED: {d.degraded}")
    print(f"\n{'#':>2} {'dense':>6} {'sparse':>7} {'fused':>6} {'rerank':>7}  citation")
    for i, h in enumerate(result.hits, start=1):
        s = h.scores
        print(
            f"{i:2d} {_fmt(s.dense):>6} {_fmt(s.sparse):>7} {s.fused:6.3f} {_fmt(s.rerank):>7}  "
            f"{h.citation}  [{h.access_level.value}]"
        )


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


async def _search(args: argparse.Namespace) -> None:
    settings = get_settings()
    filters = SearchFilters(
        departments=[Department(d) for d in args.dept],
        document_types=[DocumentType(t) for t in args.type],
        date_from=args.date_from,
        date_to=args.date_to,
    )
    async with open_indexes(settings) as indexes:
        retriever = build_retriever(settings, indexes)
        result = await retriever.search(
            args.query,
            clearance=AccessLevel(args.clearance),
            filters=filters,
            top_k=args.top_k,
            mode=args.mode,
            rerank=not args.no_rerank,
        )
    _print_result(result)


async def _eval(path: Path) -> None:
    settings = get_settings()
    cases = load_cases(path)
    async with open_indexes(settings) as indexes:
        retriever = build_retriever(
            settings, indexes, embedder=CachingEmbedder(build_embedder(settings))
        )
        reports = await evaluate(retriever, cases)
    print(f"\n{len(cases)} cases, top-k=6, document-level metrics\n")
    print(format_reports(reports, cases))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Hybrid search over the knowledge base.")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--clearance", default="internal", choices=[a.value for a in AccessLevel])
    parser.add_argument("--mode", default="hybrid", choices=["hybrid", "dense", "sparse"])
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument(
        "--type", action="append", default=[], choices=[t.value for t in DocumentType]
    )
    parser.add_argument(
        "--dept", action="append", default=[], choices=[d.value for d in Department]
    )
    parser.add_argument("--from", dest="date_from", type=dt.date.fromisoformat)
    parser.add_argument("--to", dest="date_to", type=dt.date.fromisoformat)
    parser.add_argument("--eval", nargs="?", const=DEFAULT_EVAL, type=Path, help="run the eval set")
    args = parser.parse_args(argv)

    settings = get_settings()
    configure_logging(settings.model_copy(update={"log_level": "WARNING"}))
    try:
        if args.eval:
            aio.run(_eval(args.eval))
        elif args.query:
            aio.run(_search(args))
        else:
            parser.error("give a query or --eval")
    except AppError as exc:
        print(f"error: {exc.code}: {exc.detail}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
