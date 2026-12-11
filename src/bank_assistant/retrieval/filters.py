"""Search filters: a validated, typed front door to Pinecone's metadata filter language.

Agents (and later the RLM's generated code) will construct filters. Letting them write raw
Pinecone filter dicts would let a confused or manipulated model build arbitrary queries.
``SearchFilters`` only accepts known fields with validated values, and *it* writes the
Pinecone dict. Access level is deliberately **not** a filter field: clearance is enforced by
choosing namespaces, from the caller's identity, never from the request.

``matches_filter`` evaluates the same filter language in Python, so the in-memory index used in
tests behaves like Pinecone.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from bank_assistant.knowledge.models import Department, DocId, DocumentType, Tag

# Incident attributes that can be filtered; anything else is rejected.
FilterableAttribute = Literal["service", "severity", "root_cause_category"]


class SearchFilters(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    departments: list[Department] = Field(default_factory=list, max_length=8)
    document_types: list[DocumentType] = Field(default_factory=list, max_length=6)
    date_from: dt.date | None = None
    date_to: dt.date | None = None
    tags: list[Tag] = Field(default_factory=list, max_length=10)
    doc_ids: list[DocId] = Field(default_factory=list, max_length=50)
    attributes: dict[FilterableAttribute, list[str]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _date_range(self) -> Self:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError("date_from must not be after date_to")
        return self

    def is_empty(self) -> bool:
        return self.to_pinecone() is None

    def to_pinecone(self) -> dict[str, Any] | None:
        clauses: list[dict[str, Any]] = []
        if self.departments:
            clauses.append({"department": {"$in": [d.value for d in self.departments]}})
        if self.document_types:
            clauses.append({"document_type": {"$in": [t.value for t in self.document_types]}})
        if self.date_from:
            clauses.append({"created_ts": {"$gte": _epoch(self.date_from)}})
        if self.date_to:
            # Inclusive end date: everything before the next midnight.
            clauses.append({"created_ts": {"$lt": _epoch(self.date_to + dt.timedelta(days=1))}})
        if self.tags:
            clauses.append({"tags": {"$in": list(self.tags)}})
        if self.doc_ids:
            clauses.append({"doc_id": {"$in": list(self.doc_ids)}})
        for key, values in self.attributes.items():
            if values:
                clauses.append({key: {"$in": list(values)}})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}


def _epoch(day: dt.date) -> int:
    return int(dt.datetime.combine(day, dt.time(), tzinfo=dt.UTC).timestamp())


# --- local evaluation of Pinecone's filter language ---------------------------------------------


def matches_filter(metadata: Mapping[str, Any], flt: Mapping[str, Any]) -> bool:
    for key, condition in flt.items():
        if key == "$and":
            if not all(matches_filter(metadata, sub) for sub in condition):
                return False
        elif key == "$or":
            if not any(matches_filter(metadata, sub) for sub in condition):
                return False
        elif not _match_field(metadata.get(key), condition):
            return False
    return True


def _match_field(value: Any, condition: Any) -> bool:
    if not isinstance(condition, Mapping):
        condition = {"$eq": condition}
    # Pinecone: a list-valued field matches if ANY element satisfies the operator.
    values: Sequence[Any] = value if isinstance(value, list) else [value]
    for op, target in condition.items():
        if op == "$eq":
            ok = target in values
        elif op == "$ne":
            ok = target not in values
        elif op == "$in":
            ok = any(v in target for v in values)
        elif op == "$nin":
            ok = not any(v in target for v in values)
        elif op in ("$gt", "$gte", "$lt", "$lte"):
            ok = value is not None and _compare(op, value, target)
        else:
            raise ValueError(f"unsupported filter operator {op}")
        if not ok:
            return False
    return True


def _compare(op: str, value: Any, target: Any) -> bool:
    if op == "$gt":
        return bool(value > target)
    if op == "$gte":
        return bool(value >= target)
    if op == "$lt":
        return bool(value < target)
    return bool(value <= target)
