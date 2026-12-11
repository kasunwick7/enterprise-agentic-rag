"""Vector index port with a Pinecone adapter and an in-memory fake.

Both the dense and the sparse index implement the same port. They differ only in which vector
field a record carries (``values`` vs ``sparse``).

Pinecone details that shape this code:
- **Namespaces** partition an index. A query only ever sees one namespace, which is what makes
  them a hard security boundary (one namespace per access level, ADR 005).
- **Metadata** values must be strings, numbers, booleans or lists of strings; ``None`` is
  rejected, so we drop empty values.
- **Serverless indexes can list ids by prefix.** With ids like ``INC-2025-0012#003`` we can find
  every chunk of a document and delete stale ones when a document shrinks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from pinecone import PineconeAsyncio, ServerlessSpec

from bank_assistant.config import PineconeSettings
from bank_assistant.errors import ConfigurationError, VectorStoreError
from bank_assistant.logging_setup import get_logger
from bank_assistant.resilience import retrying
from bank_assistant.retrieval.bm25 import SparseVector
from bank_assistant.retrieval.filters import matches_filter

log = get_logger(__name__)
UPSERT_BATCH = 100


@dataclass(frozen=True)
class VectorRecord:
    id: str
    metadata: Mapping[str, Any]
    values: list[float] | None = None
    sparse: SparseVector | None = None


@dataclass(frozen=True)
class VectorMatch:
    id: str
    score: float
    metadata: Mapping[str, Any]
    namespace: str


class VectorIndex(Protocol):
    name: str

    async def upsert(self, records: Sequence[VectorRecord], namespace: str) -> None: ...

    async def list_ids(self, prefix: str, namespace: str) -> list[str]: ...

    async def delete(self, ids: Sequence[str], namespace: str) -> None: ...

    async def namespace_counts(self) -> dict[str, int]: ...

    async def query(
        self,
        *,
        namespace: str,
        top_k: int,
        vector: list[float] | None = None,
        sparse: SparseVector | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[VectorMatch]: ...


def clean_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Drop values Pinecone rejects (None, empty lists) and stringify list items."""
    out: dict[str, Any] = {}
    for key, value in metadata.items():
        if value is None or value == [] or value == ():
            continue
        out[key] = [str(v) for v in value] if isinstance(value, list | tuple) else value
    return out


# --- Pinecone ------------------------------------------------------------------------------------


class PineconeIndex:
    def __init__(self, name: str, index: Any, timeout_s: float) -> None:
        self.name = name
        self._index = index  # pinecone IndexAsyncio
        self._timeout = timeout_s

    def _to_pinecone(self, record: VectorRecord) -> dict[str, Any]:
        payload: dict[str, Any] = {"id": record.id, "metadata": clean_metadata(record.metadata)}
        if record.values is not None:
            payload["values"] = record.values
        if record.sparse is not None:
            payload["sparse_values"] = record.sparse.to_pinecone()
        return payload

    async def upsert(self, records: Sequence[VectorRecord], namespace: str) -> None:
        for start in range(0, len(records), UPSERT_BATCH):
            batch = [self._to_pinecone(r) for r in records[start : start + UPSERT_BATCH]]
            await self._call(
                "upsert",
                vectors=batch,
                namespace=namespace,
                show_progress=False,
                timeout=self._timeout,
            )

    async def list_ids(self, prefix: str, namespace: str) -> list[str]:
        ids: list[str] = []
        token: str | None = None
        while True:
            page = await self._call(
                "list_paginated",
                prefix=prefix,
                namespace=namespace,
                pagination_token=token,
                limit=100,
            )
            ids.extend(v.id for v in (page.vectors or []))
            token = page.pagination.next if page.pagination else None
            if not token:
                return ids

    async def delete(self, ids: Sequence[str], namespace: str) -> None:
        if ids:
            await self._call("delete", ids=list(ids), namespace=namespace)

    async def namespace_counts(self) -> dict[str, int]:
        stats = await self._call("describe_index_stats")
        return {ns: info.vector_count for ns, info in (stats.namespaces or {}).items()}

    async def query(
        self,
        *,
        namespace: str,
        top_k: int,
        vector: list[float] | None = None,
        sparse: SparseVector | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[VectorMatch]:
        response = await self._call(
            "query",
            namespace=namespace,
            top_k=top_k,
            vector=vector,
            sparse_vector=sparse.to_pinecone() if sparse else None,
            filter=dict(filter) if filter else None,
            include_metadata=True,
            timeout=self._timeout,
        )
        return [
            VectorMatch(m.id, float(m.score), dict(m.metadata or {}), namespace)
            for m in response.matches
        ]

    async def _call(self, method: str, **kwargs: Any) -> Any:
        try:
            async for attempt in retrying(attempts=3):
                with attempt:
                    return await getattr(self._index, method)(**kwargs)
        except Exception as exc:
            raise VectorStoreError(f"pinecone {self.name}.{method} failed: {exc!r}") from exc
        raise AssertionError("unreachable")  # pragma: no cover


@dataclass
class PineconeIndexes:
    """Owns the Pinecone client and both index handles; use as an async context manager."""

    api_key: str
    settings: PineconeSettings
    dense_dimensions: int
    _client: PineconeAsyncio | None = None
    _handles: list[Any] = field(default_factory=list)
    dense: PineconeIndex | None = None
    sparse: PineconeIndex | None = None

    async def __aenter__(self) -> PineconeIndexes:
        self._client = PineconeAsyncio(api_key=self.api_key)
        try:
            self.dense = await self._open(self.settings.dense_index, "dense")
            self.sparse = await self._open(self.settings.sparse_index, "sparse")
        except Exception:
            await self.__aexit__(None, None, None)
            raise
        return self

    @property
    def client(self) -> PineconeAsyncio:
        """The shared client, e.g. for the hosted reranker (``client.inference``)."""
        if self._client is None:
            raise RuntimeError("PineconeIndexes used outside 'async with'")
        return self._client

    async def __aexit__(self, *_: object) -> None:
        for handle in self._handles:
            await handle.close()
        if self._client is not None:
            await self._client.close()

    async def _open(self, name: str, vector_type: str) -> PineconeIndex:
        if self._client is None:
            raise RuntimeError("PineconeIndexes used outside 'async with'")
        try:
            if not await self._client.has_index(name):
                log.info("pinecone_create_index", index=name, vector_type=vector_type)
                await self._client.create_index(
                    name=name,
                    spec=ServerlessSpec(cloud=self.settings.cloud, region=self.settings.region),
                    vector_type=vector_type,
                    # Dense: cosine similarity. Sparse indexes only support dotproduct, which is
                    # exactly what BM25-as-vectors needs.
                    metric="cosine" if vector_type == "dense" else "dotproduct",
                    dimension=self.dense_dimensions if vector_type == "dense" else None,
                )
            description = await self._client.describe_index(name)
        except Exception as exc:
            raise VectorStoreError(f"cannot open Pinecone index {name}: {exc!r}") from exc
        if vector_type == "dense" and description.dimension != self.dense_dimensions:
            raise ConfigurationError(
                f"index {name} has dimension {description.dimension}, embeddings produce "
                f"{self.dense_dimensions}; use a new index name when changing embedding models"
            )
        if not description.host:
            raise VectorStoreError(f"Pinecone index {name} has no host yet; retry shortly")
        handle = self._client.IndexAsyncio(host=description.host)
        self._handles.append(handle)
        return PineconeIndex(name, handle, self.settings.timeout_s)


# --- in-memory fake (tests, offline development) -------------------------------------------------


class InMemoryIndex:
    def __init__(self, name: str = "memory") -> None:
        self.name = name
        self.namespaces: dict[str, dict[str, VectorRecord]] = {}

    async def upsert(self, records: Sequence[VectorRecord], namespace: str) -> None:
        bucket = self.namespaces.setdefault(namespace, {})
        for record in records:
            bucket[record.id] = record

    async def list_ids(self, prefix: str, namespace: str) -> list[str]:
        return sorted(i for i in self.namespaces.get(namespace, {}) if i.startswith(prefix))

    async def delete(self, ids: Sequence[str], namespace: str) -> None:
        bucket = self.namespaces.get(namespace, {})
        for record_id in ids:
            bucket.pop(record_id, None)

    async def namespace_counts(self) -> dict[str, int]:
        return {ns: len(records) for ns, records in self.namespaces.items() if records}

    async def query(
        self,
        *,
        namespace: str,
        top_k: int,
        vector: list[float] | None = None,
        sparse: SparseVector | None = None,
        filter: Mapping[str, Any] | None = None,
    ) -> list[VectorMatch]:
        """Brute-force search with the same semantics as Pinecone: cosine for dense records,
        dot product for sparse ones, and the same metadata filter language."""
        scored: list[VectorMatch] = []
        for record in self.namespaces.get(namespace, {}).values():
            if filter and not matches_filter(record.metadata, filter):
                continue
            if vector is not None and record.values is not None:
                score = _cosine(vector, record.values)
            elif sparse is not None and record.sparse is not None:
                score = _sparse_dot(sparse, record.sparse)
                if score <= 0:
                    continue  # sparse indexes only return records sharing a term
            else:
                continue
            scored.append(VectorMatch(record.id, score, record.metadata, namespace))
        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:top_k]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _sparse_dot(a: SparseVector, b: SparseVector) -> float:
    weights = dict(zip(b.indices, b.values, strict=True))
    return sum(v * weights.get(i, 0.0) for i, v in zip(a.indices, a.values, strict=True))
