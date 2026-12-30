"""Offline retrieval evaluation: measure, don't guess, whether hybrid search and reranking help.

Metrics, computed at document level over the top-k hits (several chunks of one document count
once):

- **hit@k**: did at least one expected document appear? (can the agent answer at all?)
- **recall@k**: what fraction of the expected documents appeared? (multi-document questions)
- **MRR** (mean reciprocal rank): 1/rank of the first expected document, averaged. Rewards
  putting the right document *first*, which matters because the LLM pays most attention to the
  top of its context.
- **violations**: forbidden documents that appeared. For access-control cases this must be 0
  in every configuration. It is a security test, not a quality metric.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from bank_assistant.config import RetrievalSettings
from bank_assistant.knowledge.models import AccessLevel
from bank_assistant.retrieval.embeddings import Embedder
from bank_assistant.retrieval.filters import SearchFilters
from bank_assistant.retrieval.hybrid import HybridRetriever, SearchMode


class RetrievalCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    query: str
    clearance: AccessLevel
    expected: list[str] = []
    forbidden: list[str] = []
    filters: SearchFilters | None = None


@dataclass(frozen=True)
class EvalConfig:
    name: str
    mode: SearchMode
    fusion: str = "weighted"
    rerank: bool = False


DEFAULT_CONFIGS = (
    EvalConfig("dense only", "dense"),
    EvalConfig("sparse (BM25) only", "sparse"),
    EvalConfig("hybrid weighted", "hybrid", "weighted"),
    EvalConfig("hybrid RRF", "hybrid", "rrf"),
    EvalConfig("hybrid weighted + rerank", "hybrid", "weighted", rerank=True),
    EvalConfig("hybrid RRF + rerank", "hybrid", "rrf", rerank=True),
)


@dataclass
class CaseResult:
    case_id: str
    docs: list[str]
    hit: bool
    recall: float
    reciprocal_rank: float
    violations: list[str]


@dataclass
class ConfigReport:
    config: EvalConfig
    cases: list[CaseResult] = field(default_factory=list)
    latency_ms: list[float] = field(default_factory=list)

    def _scored(self) -> list[CaseResult]:
        return [c for c in self.cases if c.recall >= 0]  # cases with expected documents

    @property
    def hit_rate(self) -> float:
        scored = self._scored()
        return sum(c.hit for c in scored) / max(len(scored), 1)

    @property
    def recall(self) -> float:
        scored = self._scored()
        return sum(c.recall for c in scored) / max(len(scored), 1)

    @property
    def mrr(self) -> float:
        scored = self._scored()
        return sum(c.reciprocal_rank for c in scored) / max(len(scored), 1)

    @property
    def violations(self) -> int:
        return sum(len(c.violations) for c in self.cases)


def load_cases(path: Path) -> list[RetrievalCase]:
    return [RetrievalCase.model_validate(raw) for raw in yaml.safe_load(path.read_text("utf-8"))]


def score_case(case: RetrievalCase, docs: list[str]) -> CaseResult:
    expected = set(case.expected)
    first = next((rank for rank, d in enumerate(docs, start=1) if d in expected), None)
    return CaseResult(
        case_id=case.id,
        docs=docs,
        hit=first is not None,
        # -1 marks "nothing expected" (pure access-control cases) so averages skip it.
        recall=len(expected & set(docs)) / len(expected) if expected else -1.0,
        reciprocal_rank=1.0 / first if first else 0.0,
        violations=[d for d in docs if d in set(case.forbidden)],
    )


class CachingEmbedder:
    """Embed each eval query once, however many configurations we compare."""

    def __init__(self, inner: Embedder) -> None:
        self.inner = inner
        self.model_id = inner.model_id
        self.dimensions = inner.dimensions
        self._cache: dict[str, list[float]] = {}

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return await self.inner.embed_documents(texts)

    async def embed_query(self, text: str) -> list[float]:
        if text not in self._cache:
            self._cache[text] = await self.inner.embed_query(text)
        return self._cache[text]


async def evaluate(
    retriever: HybridRetriever,
    cases: list[RetrievalCase],
    configs: Sequence[EvalConfig] = DEFAULT_CONFIGS,
    top_k: int = 6,
) -> list[ConfigReport]:
    base: RetrievalSettings = retriever.settings
    reports: list[ConfigReport] = []
    # Embed every query up front so no configuration pays embedding latency the others don't.
    for case in cases:
        await retriever.embedder.embed_query(case.query)
    try:
        for config in configs:
            retriever.settings = base.model_copy(update={"fusion": config.fusion})
            report = ConfigReport(config)
            for case in cases:
                started = time.perf_counter()
                result = await retriever.search(
                    case.query,
                    clearance=case.clearance,
                    filters=case.filters,
                    top_k=top_k,
                    mode=config.mode,
                    rerank=config.rerank,
                )
                report.latency_ms.append((time.perf_counter() - started) * 1000)
                docs = list(dict.fromkeys(h.doc_id for h in result.hits))  # dedupe, keep order
                report.cases.append(score_case(case, docs))
            reports.append(report)
    finally:
        retriever.settings = base
    return reports


def format_reports(reports: list[ConfigReport], cases: list[RetrievalCase]) -> str:
    lines = [
        f"{'configuration':28s} {'hit@k':>6s} {'recall':>7s} {'MRR':>6s} "
        f"{'violations':>10s} {'p50 ms':>7s}",
        "-" * 70,
    ]
    for r in reports:
        p50 = sorted(r.latency_ms)[len(r.latency_ms) // 2] if r.latency_ms else 0.0
        lines.append(
            f"{r.config.name:28s} {r.hit_rate:6.2f} {r.recall:7.2f} {r.mrr:6.2f} "
            f"{r.violations:10d} {p50:7.0f}"
        )
    best = max(reports, key=lambda r: (r.recall, r.mrr))
    by_id = {c.id: c for c in cases}
    misses = [c for c in best.cases if c.recall >= 0 and c.recall < 1.0]
    if misses:
        lines.append(f"\nIncomplete cases for best configuration ({best.config.name}):")
        for c in misses:
            missing = sorted(set(by_id[c.case_id].expected) - set(c.docs))
            lines.append(f"  {c.case_id}: missing {missing}; got {c.docs}")
    return "\n".join(lines)
