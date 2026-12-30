"""Combining dense and sparse results (hybrid ranking).

The two retrievers score on incompatible scales: cosine similarity sits in roughly [0.5, 0.9]
for this corpus, BM25 is unbounded (we saw 4 to 13). Adding them raw would let BM25 dominate.
Two standard fixes:

**Weighted (convex) combination**: normalise each side to [0, 1] with min-max over its own
candidates, then ``fused = alpha·dense + (1-alpha)·sparse``. A candidate missing from one
side gets 0 there. Uses the score *magnitudes* (a clear BM25 winner stays a clear winner), and
``alpha`` tunes the balance. Weakness: min-max stretches tiny differences
(0.844 vs 0.841 become 1.0 vs ~0.9) when all candidates are similarly scored.

**Reciprocal Rank Fusion (RRF)**: ``fused = Σ 1 / (k + rank)``. Ignores scores entirely and
uses only positions, so it needs no normalisation and is robust to outliers. ``k`` (60 by
convention) damps the advantage of rank 1 over rank 2. Weakness: throws away how *much*
better the top hit was.

The spec asks to combine dense and sparse *scores*, so weighted is our default; RRF is one
setting away, and the retrieval eval compares them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from bank_assistant.retrieval.vector_index import VectorMatch

FusionMethod = Literal["weighted", "rrf"]


@dataclass
class Candidate:
    id: str
    metadata: Mapping[str, Any]
    namespace: str
    dense: float | None = None
    sparse: float | None = None
    dense_rank: int | None = None  # 1-based
    sparse_rank: int | None = None
    fused: float = 0.0
    rerank: float | None = None


def merge(dense: Iterable[VectorMatch], sparse: Iterable[VectorMatch]) -> dict[str, Candidate]:
    """Union of both result lists, keyed by chunk id, remembering each side's score and rank.

    Each input must already be sorted best-first (results from several namespaces are merged
    and re-sorted by the caller; scores from one index are comparable across its namespaces).
    """
    candidates: dict[str, Candidate] = {}
    for rank, m in enumerate(dense, start=1):
        c = candidates.setdefault(m.id, Candidate(m.id, m.metadata, m.namespace))
        c.dense, c.dense_rank = m.score, rank
    for rank, m in enumerate(sparse, start=1):
        c = candidates.setdefault(m.id, Candidate(m.id, m.metadata, m.namespace))
        c.sparse, c.sparse_rank = m.score, rank
    return candidates


def min_max(scores: Mapping[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if high == low:  # one candidate, or all tied: all equally good
        return dict.fromkeys(scores, 1.0)
    return {k: (v - low) / (high - low) for k, v in scores.items()}


def weighted_fusion(candidates: dict[str, Candidate], alpha: float) -> list[Candidate]:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    dense = min_max({k: c.dense for k, c in candidates.items() if c.dense is not None})
    sparse = min_max({k: c.sparse for k, c in candidates.items() if c.sparse is not None})
    for key, c in candidates.items():
        c.fused = alpha * dense.get(key, 0.0) + (1 - alpha) * sparse.get(key, 0.0)
    return _sorted(candidates)


def rrf_fusion(candidates: dict[str, Candidate], k: int = 60) -> list[Candidate]:
    for c in candidates.values():
        c.fused = sum(1.0 / (k + rank) for rank in (c.dense_rank, c.sparse_rank) if rank)
    return _sorted(candidates)


def fuse(
    candidates: dict[str, Candidate], method: FusionMethod, alpha: float, rrf_k: int
) -> list[Candidate]:
    return (
        weighted_fusion(candidates, alpha)
        if method == "weighted"
        else rrf_fusion(candidates, rrf_k)
    )


def _sorted(candidates: dict[str, Candidate]) -> list[Candidate]:
    # Tie-break on id so results are deterministic.
    return sorted(candidates.values(), key=lambda c: (-c.fused, c.id))
