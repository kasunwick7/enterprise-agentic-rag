from __future__ import annotations

import math
from collections import Counter

import pytest

from bank_assistant.retrieval.bm25 import BM25Encoder, BM25Stats, token_index, tokenize

CORPUS = [
    "payment gateway connection pool exhausted at month end",
    "certificate expired on the northgate connection",
    "card authorisation timeouts at cardnet",
    "payment gateway pool size raised; pool alerts added",
]


def dot(q: dict[int, float], d: dict[int, float]) -> float:
    return sum(w * d.get(i, 0.0) for i, w in q.items())


def as_dict(vec) -> dict[int, float]:  # type: ignore[no-untyped-def]
    return dict(zip(vec.indices, vec.values, strict=True))


def reference_bm25(
    query: str, doc: str, corpus: list[str], k1: float = 1.2, b: float = 0.75
) -> float:
    """Textbook BM25, written independently of the encoder."""
    docs = [tokenize(d) for d in corpus]
    avgdl = sum(len(d) for d in docs) / len(docs)
    tokens, tf = tokenize(doc), Counter(tokenize(doc))
    score = 0.0
    for term in set(tokenize(query)):
        df = sum(term in d for d in docs)
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        f = tf[term]
        score += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(tokens) / avgdl))
    return score


def test_tokenizer_keeps_identifiers_and_adds_their_parts() -> None:
    tokens = tokenize("INC-2025-0012: the payments-db pool")
    assert "inc-2025-0012" in tokens
    assert "payments-db" in tokens
    assert {"payments", "db", "pool"} <= set(tokens)
    assert "the" not in tokens  # stopword


def test_token_index_is_stable_across_processes() -> None:
    # Fixed expected value: Python's salted hash() would break this between runs.
    assert token_index("payment") == token_index("payment")
    assert token_index("payment") == 3916541857


@pytest.mark.parametrize("query", ["payment gateway pool", "northgate certificate", "cardnet"])
@pytest.mark.parametrize("doc_index", range(len(CORPUS)))
def test_sparse_dot_product_equals_textbook_bm25(query: str, doc_index: int) -> None:
    encoder = BM25Encoder().fit(CORPUS)
    doc = CORPUS[doc_index]
    score = dot(as_dict(encoder.encode_query(query)), as_dict(encoder.encode_document(doc)))
    assert score == pytest.approx(reference_bm25(query, doc, CORPUS), rel=1e-4)


def test_rare_terms_weigh_more_than_common_ones() -> None:
    encoder = BM25Encoder().fit(CORPUS)
    q = as_dict(encoder.encode_query("northgate payment"))
    assert q[token_index("northgate")] > q[token_index("payment")]


def test_stopword_only_query_is_empty_and_falsy() -> None:
    assert not BM25Encoder().fit(CORPUS).encode_query("the and of")


def test_stats_roundtrip() -> None:
    encoder = BM25Encoder().fit(CORPUS)
    restored = BM25Stats.from_json(encoder.stats.to_json())
    assert restored == encoder.stats
