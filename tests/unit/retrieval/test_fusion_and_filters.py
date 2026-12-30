from __future__ import annotations

import datetime as dt

import pytest
from pydantic import ValidationError

from bank_assistant.retrieval.filters import SearchFilters, matches_filter
from bank_assistant.retrieval.fusion import merge, min_max, rrf_fusion, weighted_fusion
from bank_assistant.retrieval.vector_index import VectorMatch


def m(id_: str, score: float) -> VectorMatch:
    return VectorMatch(id_, score, {}, "internal")


# --- fusion --------------------------------------------------------------------------------------


def test_min_max_handles_ties_and_single_values() -> None:
    assert min_max({"a": 2.0, "b": 4.0}) == {"a": 0.0, "b": 1.0}
    assert min_max({"a": 7.0}) == {"a": 1.0}
    assert min_max({}) == {}


def test_weighted_fusion_lets_a_clear_keyword_winner_beat_a_near_tie() -> None:
    # The INC-2026-0015 case: dense prefers the wrong incident by 0.003, BM25 is decisive.
    dense = [m("INC-2026-0030", 0.844), m("INC-2026-0015", 0.841), m("INC-2026-0051", 0.80)]
    sparse = [m("INC-2026-0015", 13.2), m("INC-2026-0022", 6.9)]
    ranked = weighted_fusion(merge(dense, sparse), alpha=0.5)
    assert ranked[0].id == "INC-2026-0015"
    assert ranked[0].dense_rank == 2
    assert ranked[0].sparse_rank == 1


@pytest.mark.parametrize(("alpha", "winner"), [(1.0, "d"), (0.0, "s")])
def test_alpha_extremes_reduce_to_one_side(alpha: float, winner: str) -> None:
    ranked = weighted_fusion(merge([m("d", 0.9), m("s", 0.1)], [m("s", 9.0), m("d", 1.0)]), alpha)
    assert ranked[0].id == winner


def test_rrf_uses_ranks_not_scores() -> None:
    ranked = rrf_fusion(merge([m("a", 0.99), m("b", 0.98)], [m("b", 50.0), m("c", 1.0)]))
    assert ranked[0].id == "b"  # ranked on both lists
    assert ranked[0].fused == pytest.approx(1 / 62 + 1 / 61)


def test_alpha_out_of_range_is_rejected() -> None:
    with pytest.raises(ValueError, match="alpha"):
        weighted_fusion(merge([m("a", 1.0)], []), alpha=1.5)


# --- filters -------------------------------------------------------------------------------------


def test_empty_filters_produce_no_pinecone_filter() -> None:
    assert SearchFilters().to_pinecone() is None


def test_filters_translate_to_pinecone_language() -> None:
    flt = SearchFilters(
        document_types=["incident"],
        date_from=dt.date(2025, 12, 11),
        date_to=dt.date(2026, 12, 11),
        attributes={"root_cause_category": ["tls_certificate_expiry"]},
    ).to_pinecone()
    assert flt == {
        "$and": [
            {"document_type": {"$in": ["incident"]}},
            {"created_ts": {"$gte": 1765411200}},
            {"created_ts": {"$lt": 1765497600 + 365 * 86400}},  # inclusive end date
            {"root_cause_category": {"$in": ["tls_certificate_expiry"]}},
        ]
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"access_level": "restricted"},  # clearance is never a request parameter
        {"attributes": {"owner": ["x"]}},  # only whitelisted attributes
        {"date_from": "2026-02-01", "date_to": "2026-01-01"},
        {"doc_ids": ["not an id"]},
    ],
)
def test_invalid_filters_are_rejected(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        SearchFilters.model_validate(bad)


def test_local_filter_evaluation_matches_pinecone_semantics() -> None:
    meta = {"document_type": "incident", "created_ts": 100, "tags": ["tls", "northgate"]}
    assert matches_filter(meta, {"document_type": "incident"})
    assert matches_filter(meta, {"tags": {"$in": ["northgate", "cards"]}})  # any element
    assert matches_filter(
        meta, {"$and": [{"created_ts": {"$gte": 100}}, {"created_ts": {"$lt": 101}}]}
    )
    assert not matches_filter(meta, {"$or": [{"document_type": "policy"}, {"tags": "cards"}]})
    assert not matches_filter({}, {"created_ts": {"$gte": 1}})
