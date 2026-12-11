"""BM25 as sparse vectors, so a vector database can do keyword search.

BM25 scores a document ``d`` for a query ``q`` as::

    score(q, d) = Σ_{t ∈ q}  IDF(t) · tf(t,d)·(k1+1) / (tf(t,d) + k1·(1 - b + b·|d|/avgdl))

    IDF(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

The trick: split the formula into a **document part** and a **query part** whose dot product is
exactly the BM25 score.

- Document vector:  ``w_d(t) = tf·(k1+1) / (tf + k1·(1 - b + b·|d|/avgdl))``  (term-frequency
  saturation and length normalisation; depends on the document and corpus ``avgdl``)
- Query vector:     ``w_q(t) = IDF(t)``  (rarity; depends on corpus ``df`` and ``N``)

``dot(w_q, w_d) = Σ IDF(t) · w_d(t) = BM25(q, d)``, which is what the sparse index computes.

Two consequences:
- IDF lives on the query side, so adding documents only requires refitting statistics; stored
  document vectors stay valid (except a small drift from ``avgdl``, fixed by re-encoding, which
  is cheap because it needs no API calls).
- Sparse vectors need integer dimensions. We hash each token to a 32-bit index with a stable
  hash. Python's built-in ``hash()`` is randomised per process, so it would give different
  indices at ingestion and query time.

Parameters: ``k1`` (≈1.2-2.0) controls how fast repeated terms stop adding score; ``b`` (0-1)
controls how strongly long documents are penalised.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

# Keeps identifiers intact: "INC-2025-0012", "iso-20022", "max_connections", "payments-db".
_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "for", "from", "has",
        "have", "if", "in", "into", "is", "it", "its", "of", "on", "or", "our", "so", "such",
        "that", "the", "their", "then", "there", "these", "they", "this", "to", "was", "were",
        "will", "with", "we", "you", "your", "not", "no", "can", "may", "must", "should", "what",
        "which", "who", "whom", "how", "when", "where", "why", "all", "any", "each", "other",
        "than",
    }
)  # fmt: skip
MAX_SPARSE_TERMS = 1000  # keep vectors well under Pinecone's per-vector sparse limit


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]

    def to_pinecone(self) -> dict[str, list[int] | list[float]]:
        return {"indices": self.indices, "values": self.values}

    def __bool__(self) -> bool:
        return bool(self.indices)


def tokenize(text: str) -> list[str]:
    tokens = _TOKEN.findall(text.lower())
    out: list[str] = []
    for token in tokens:
        if token in _STOPWORDS or len(token) < 2:
            continue
        out.append(token)
        # Also index the parts of compound tokens so "pool" matches "connection-pool".
        if any(sep in token for sep in "-_."):
            out.extend(p for p in re.split(r"[-_.]", token) if len(p) > 1 and p not in _STOPWORDS)
    return out


def token_index(token: str) -> int:
    """Stable 32-bit dimension for a token (same value in every process, on every machine)."""
    return int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")


@dataclass
class BM25Stats:
    """Corpus statistics. Persisted at ingestion, loaded at query time."""

    n_docs: int = 0
    avgdl: float = 0.0
    df: dict[int, int] = field(default_factory=dict)  # token index -> document frequency

    def to_json(self) -> str:
        return json.dumps({"n_docs": self.n_docs, "avgdl": self.avgdl, "df": self.df})

    @classmethod
    def from_json(cls, raw: str) -> BM25Stats:
        data = json.loads(raw)
        return cls(
            n_docs=data["n_docs"],
            avgdl=data["avgdl"],
            df={int(k): v for k, v in data["df"].items()},
        )


class BM25Encoder:
    def __init__(self, stats: BM25Stats | None = None, *, k1: float = 1.2, b: float = 0.75) -> None:
        self.stats = stats or BM25Stats()
        self.k1 = k1
        self.b = b

    # --- fitting ----------------------------------------------------------------------------

    def fit(self, documents: Iterable[str]) -> BM25Encoder:
        df: Counter[int] = Counter()
        n_docs = total_len = 0
        for text in documents:
            tokens = tokenize(text)
            n_docs += 1
            total_len += len(tokens)
            df.update({token_index(t) for t in tokens})
        self.stats = BM25Stats(n_docs=n_docs, avgdl=total_len / max(n_docs, 1), df=dict(df))
        return self

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.stats.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> BM25Encoder:
        return cls(BM25Stats.from_json(path.read_text(encoding="utf-8")))

    # --- encoding ---------------------------------------------------------------------------

    def encode_document(self, text: str) -> SparseVector:
        tokens = tokenize(text)
        if not tokens or self.stats.avgdl == 0:
            return SparseVector([], [])
        tf = Counter(token_index(t) for t in tokens)
        length_norm = 1 - self.b + self.b * len(tokens) / self.stats.avgdl
        weights = {i: f * (self.k1 + 1) / (f + self.k1 * length_norm) for i, f in tf.items()}
        return _top(weights)

    def encode_query(self, text: str) -> SparseVector:
        indices = {token_index(t) for t in tokenize(text)}
        weights = {i: self.idf(i) for i in indices}
        return _top({i: w for i, w in weights.items() if w > 0})

    def idf(self, index: int) -> float:
        n, df = self.stats.n_docs, self.stats.df.get(index, 0)
        if n == 0:
            return 0.0
        # Unseen terms get the maximum IDF: rare is informative, and an unseen query term
        # cannot match anything anyway.
        return math.log(1 + (n - df + 0.5) / (df + 0.5))


def _top(weights: dict[int, float]) -> SparseVector:
    ranked = sorted(weights.items(), key=lambda kv: kv[1], reverse=True)[:MAX_SPARSE_TERMS]
    ranked.sort()  # stable index order makes vectors deterministic and easy to diff
    return SparseVector([i for i, _ in ranked], [round(w, 6) for _, w in ranked])
