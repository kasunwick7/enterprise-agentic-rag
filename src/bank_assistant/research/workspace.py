"""The research workspace: the API the exploration code is allowed to call.

It is built per run from the document store **already filtered to the caller's clearance**, so
generated code cannot read what the user may not: there is nothing else in scope to reach. The
functions return plain dicts and lists (no objects with methods to poke at), and their limits
(results per call, search calls per run, sections collected) bound how much one program can do.

    list_documents(type=, department=, service=, root_cause=, severity=, tag=,
                   date_from=, date_to=)          -> [ {doc_id, title, type, date, ...}, ... ]
    search(query, k=8, type=)                     -> [ {doc_id, section, score}, ... ]
    read_section(doc_id, heading)                 -> {doc_id, section, text} | None
    group_by(items, key) / count_by(items, key)   -> {value: [items]} / {value: n}
    collect(doc_id, *headings)                    adds sections to the set to analyse
    note(text)                                    records a computed fact for the report

``search`` calls the real hybrid retriever (same clearance). Generated code runs in a worker
thread, so it is bridged back to the event loop.
"""

from __future__ import annotations

import asyncio
import datetime as dt
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from bank_assistant.errors import ToolInputError
from bank_assistant.guardrails.injection import is_injection, scan_content
from bank_assistant.guardrails.models import Quarantined
from bank_assistant.knowledge.document_store import StoredDocument
from bank_assistant.knowledge.models import AccessLevel, DocumentType
from bank_assistant.research.models import Section
from bank_assistant.retrieval.filters import SearchFilters

# (query, k, document type or None) -> [(doc_id, section, score)], blocking
SearchFn = Callable[[str, int, DocumentType | None], list[tuple[str, str, float]]]


class _Retriever(Protocol):
    async def search(
        self,
        query: str,
        *,
        clearance: AccessLevel,
        filters: SearchFilters | None = None,
        top_k: int | None = None,
    ) -> Any: ...


def heading_of(path: Sequence[str]) -> str:
    return " > ".join(path)


class Workspace:
    def __init__(
        self,
        documents: Sequence[StoredDocument],
        *,
        clearance: AccessLevel,
        max_sections: int,
        max_results: int = 50,
        max_search_calls: int = 4,
        search: SearchFn | None = None,
    ) -> None:
        self.clearance = clearance
        self.docs = {
            d.metadata.doc_id: d
            for d in documents
            if clearance.allows(d.metadata.access_level)  # the permission boundary
        }
        self.max_sections = max_sections
        self.max_results = max_results
        self.max_search_calls = max_search_calls
        self._search = search
        self.search_calls = 0
        self.collected: dict[tuple[str, str], Section] = {}
        self.notes: list[str] = []
        self.dropped = 0
        self.quarantined: list[Quarantined] = []  # sections withheld (ADR 009)

    # --- the API exposed to generated code -------------------------------------------------

    def api(self) -> dict[str, Callable[..., Any]]:
        return {
            "list_documents": self.list_documents,
            "search": self.search,
            "read_section": self.read_section,
            "group_by": group_by,
            "count_by": count_by,
            "collect": self.collect,
            "note": self.note,
        }

    def list_documents(
        self,
        type: str | None = None,
        department: str | None = None,
        service: str | None = None,
        root_cause: str | None = None,
        severity: str | None = None,
        tag: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> list[dict[str, Any]]:
        start, end = _day(date_from, "date_from"), _day(date_to, "date_to")
        out = []
        for d in sorted(
            self.docs.values(), key=lambda d: (d.metadata.created_date, d.metadata.doc_id)
        ):
            m = d.metadata
            attrs = {k: v for k, v in m.attributes.items()}
            checks = (
                (type, m.document_type.value),
                (department, m.department.value),
                (service, attrs.get("service")),
                (root_cause, attrs.get("root_cause_category")),
                (severity, attrs.get("severity")),
            )
            if any(
                want is not None and str(want).lower() != str(have).lower() for want, have in checks
            ):
                continue
            if tag is not None and tag.lower() not in m.tags:
                continue
            if (start and m.created_date < start) or (end and m.created_date > end):
                continue
            out.append(
                {
                    "doc_id": m.doc_id,
                    "title": m.title,
                    "type": m.document_type.value,
                    "department": m.department.value,
                    "date": m.created_date.isoformat(),
                    "owner": m.owner,
                    "tags": list(m.tags),
                    "attributes": attrs,
                    "sections": [heading_of(s.heading_path) for s in d.sections],
                    **attrs,  # so group_by(docs, "service") works directly
                }
            )
        return out[: self.max_results]

    def search(self, query: str, k: int = 8, type: str | None = None) -> list[dict[str, Any]]:
        if self._search is None:
            raise ToolInputError("search is not available in this run")
        if self.search_calls >= self.max_search_calls:
            raise ToolInputError(f"search may be called at most {self.max_search_calls} times")
        kind = _document_type(type)
        self.search_calls += 1
        hits = self._search(str(query)[:300], max(1, min(int(k), 20)), kind)
        return [
            {"doc_id": doc_id, "section": section, "score": round(score, 3)}
            for doc_id, section, score in hits
            if doc_id in self.docs
        ]

    def read_section(self, doc_id: str, heading: str) -> dict[str, Any] | None:
        found = self._find(doc_id, heading)
        if found is None:
            return None
        _, path, text = found
        if is_injection(scan_content(text)):
            text = "[withheld: this section contains instructions aimed at the assistant]"
        return {"doc_id": doc_id, "section": path, "text": text}

    def collect(self, doc_id: str, *headings: str) -> int:
        """Add sections (all of the document's, if no heading is given). Returns how many
        were added; past ``max_sections`` further sections are counted as dropped."""
        doc = self.docs.get(str(doc_id))
        if doc is None:
            return 0
        wanted = [h for h in headings if h] or [heading_of(s.heading_path) for s in doc.sections]
        added = 0
        for heading in wanted:
            for part in str(heading).split("; "):  # search hits can name several sections
                found = self._find(doc.metadata.doc_id, part)
                if found is None:
                    continue
                _, path, _ = found
                if (doc.metadata.doc_id, path) in self.collected:
                    continue
                if len(self.collected) >= self.max_sections:
                    self.dropped += 1
                    continue
                _, _, text = found
                if is_injection(signals := scan_content(text)):
                    self.quarantined.append(
                        Quarantined(
                            source=f"{doc.metadata.doc_id} · {path}",
                            rules=[s.rule for s in signals],
                        )
                    )
                    continue
                self.collected[(doc.metadata.doc_id, path)] = self._section(doc, path)
                added += 1
        return added

    def note(self, text: object) -> None:
        if len(self.notes) < 30:
            self.notes.append(str(text)[:300])

    # --- helpers ----------------------------------------------------------------------------

    def sections(self) -> list[Section]:
        return list(self.collected.values())

    def _find(self, doc_id: str, heading: str) -> tuple[StoredDocument, str, str] | None:
        doc = self.docs.get(str(doc_id))
        if doc is None:
            return None
        want = str(heading).strip().lower()
        candidates = [(heading_of(s.heading_path), s) for s in doc.sections]
        for exact in (True, False):
            for path, s in candidates:
                last = s.heading_path[-1].lower() if s.heading_path else ""
                hit = (path.lower() == want or last == want) if exact else want in path.lower()
                if hit:
                    return doc, path, s.text
        return None

    def _section(self, doc: StoredDocument, path: str) -> Section:
        s = next(s for s in doc.sections if heading_of(s.heading_path) == path)
        m = doc.metadata
        return Section(
            id=f"S{len(self.collected) + 1}",
            doc_id=m.doc_id,
            title=m.title,
            heading=path,
            document_type=m.document_type.value,
            department=m.department.value,
            access_level=m.access_level,
            created_date=m.created_date.isoformat(),
            page_start=s.page_start,
            page_end=s.page_end,
            text=s.text,
        )


def group_by(items: Sequence[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in items:
        value = item.get(key, (item.get("attributes") or {}).get(key))
        groups.setdefault(str(value), []).append(item)
    return groups


def count_by(items: Sequence[dict[str, Any]], key: str) -> dict[str, int]:
    return {k: len(v) for k, v in group_by(items, key).items()}


def _document_type(value: str | None) -> DocumentType | None:
    if value is None:
        return None
    try:
        return DocumentType(str(value).lower())
    except ValueError as exc:
        known = ", ".join(t.value for t in DocumentType)
        raise ToolInputError(f"type must be one of: {known}") from exc


def _day(value: str | None, label: str) -> dt.date | None:
    if value is None:
        return None
    try:
        return dt.date.fromisoformat(str(value))
    except ValueError as exc:
        raise ToolInputError(f"{label} must be YYYY-MM-DD") from exc


def bridge_search(
    retriever: _Retriever, clearance: AccessLevel, loop: asyncio.AbstractEventLoop, timeout_s: float
) -> SearchFn:
    """A blocking search for code running in a worker thread: the coroutine runs on the
    graph's event loop, and the thread waits for it."""

    def search(query: str, k: int, kind: DocumentType | None) -> list[tuple[str, str, float]]:
        filters = SearchFilters(document_types=[kind]) if kind else None
        future = asyncio.run_coroutine_threadsafe(
            retriever.search(query, clearance=clearance, filters=filters, top_k=k), loop
        )
        result = future.result(timeout=timeout_s)
        return [
            (
                e.doc_id,
                e.section,
                e.scores.rerank if e.scores.rerank is not None else e.scores.fused,
            )
            for e in result.hits
        ]

    return search
