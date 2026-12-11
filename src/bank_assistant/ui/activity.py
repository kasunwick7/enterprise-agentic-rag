"""The activity panel's model: fold the turn's events into "what the agents are doing".

Pure Python, no Streamlit: easy to test, and the same reducer could drive another front end.
Each assistant message keeps a snapshot of its panel, so earlier turns can be inspected too.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

NODE_LABELS = {
    "begin_turn": "Memory load",
    "supervisor": "Supervisor",
    "retrieval_agent": "Retrieval agent",
    "response_agent": "Response agent",
    "summarize_memory": "Memory summary",
}

RunState = Literal["idle", "running", "completed", "failed"]
_FIELD_LABELS = {"document_type": "type", "root_cause_category": "root cause", "doc_id": "document"}


def describe_filters(flt: dict[str, Any] | None) -> str:
    """Pinecone filter dict -> "department: payments · created from 2025-12-11"."""
    if not flt:
        return ""
    clauses = flt.get("$and", [flt])
    parts: list[str] = []
    for clause in clauses:
        for name, condition in clause.items():
            label = _FIELD_LABELS.get(name, name.replace("_", " "))
            ops = condition if isinstance(condition, dict) else {"$eq": condition}
            for op, value in ops.items():
                if name == "created_ts":
                    day = dt.datetime.fromtimestamp(int(value), dt.UTC).date()
                    if op == "$lt":
                        day -= dt.timedelta(days=1)  # stored as an exclusive bound
                    parts.append(f"created {'from' if op.startswith('$g') else 'to'} {day}")
                elif op in ("$in", "$eq"):
                    values = value if isinstance(value, list) else [value]
                    parts.append(f"{label}: {', '.join(str(v) for v in values)}")
                else:
                    parts.append(f"{label} {op.lstrip('$')} {value}")
    return " · ".join(parts)


@dataclass
class NodeRun:
    node: str
    status: str  # started | completed | failed
    duration_ms: float | None = None
    recovery: bool = False

    @property
    def label(self) -> str:
        return NODE_LABELS.get(self.node, self.node)


@dataclass
class SearchRow:
    query: str
    hits: int | None = None
    top_docs: list[str] = field(default_factory=list)
    best_rerank: float | None = None
    filters: dict[str, Any] | None = None
    error: str | None = None
    degraded: list[str] = field(default_factory=list)


@dataclass
class ActivityPanel:
    state: RunState = "idle"
    active_node: str | None = None
    timeline: list[NodeRun] = field(default_factory=list)
    intent: str | None = None
    plan: list[str] = field(default_factory=list)  # routing messages
    searches: list[SearchRow] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)
    memory: list[str] = field(default_factory=list)
    validation: list[tuple[str, str]] = field(default_factory=list)  # (status, message)
    response: str = "waiting"
    tokens: int = 0
    errors: list[str] = field(default_factory=list)

    def apply(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "token":
            self.tokens += 1
            self.response = "streaming draft"
        elif kind == "final":
            self.state = "completed"
            self.active_node = None
            self.response = "final answer delivered"
            self.intent = event.get("intent") or self.intent
        elif kind == "error":
            self.state = "failed"
            self.active_node = None
            self.errors.append(str(event.get("message", "error")))
        elif kind == "activity":
            self.state = "running"
            self._activity(event)

    def _activity(self, e: dict[str, Any]) -> None:
        kind, status, node = e.get("kind"), e.get("status"), str(e.get("node", ""))
        message, data = str(e.get("message", "")), e.get("data") or {}
        if kind == "node":
            self._node(node, str(status), data)
        elif kind == "routing":
            if "intent" in data:
                self.intent = data["intent"]
            self.plan.append(message)
        elif kind == "retrieval":
            self._retrieval(message, status, data)
        elif kind == "tool":
            self.tools.append(message)
        elif kind == "memory":
            self.memory.append(message)
        elif kind == "validation":
            self.validation.append((str(status), message))
        elif kind == "response":
            self.response = message
        elif kind == "error":
            self.errors.append(message)

    def _node(self, node: str, status: str, data: dict[str, Any]) -> None:
        if status == "started":
            self.active_node = node
            self.timeline.append(NodeRun(node, "started"))
            return
        for run in reversed(self.timeline):
            if run.node == node and run.status == "started":
                run.status = status
                run.duration_ms = data.get("duration_ms")
                run.recovery = bool(data.get("recovery"))
                break
        if self.active_node == node:
            self.active_node = None

    def _retrieval(self, message: str, status: Any, data: dict[str, Any]) -> None:
        if "queries" in data:  # search step started
            self.searches.extend(SearchRow(query=q) for q in data["queries"])
            return
        if "hits" in data:  # one query finished: message is '"<query>": ...'
            query = message.split('": ', 1)[0].lstrip('"')
            row = next((r for r in self.searches if r.query == query and r.hits is None), None)
            if row is None:
                row = SearchRow(query=query)
                self.searches.append(row)
            row.hits = data.get("hits")
            row.top_docs = list(data.get("top_docs") or [])
            row.best_rerank = data.get("best_rerank")
            row.filters = data.get("filters")
            row.error = data.get("error")
            row.degraded = list(data.get("degraded") or [])

    def snapshot(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_snapshot(cls, data: dict[str, Any]) -> ActivityPanel:
        panel = cls(**{k: v for k, v in data.items() if k not in ("timeline", "searches")})
        panel.timeline = [NodeRun(**r) for r in data.get("timeline", [])]
        panel.searches = [SearchRow(**r) for r in data.get("searches", [])]
        panel.validation = [(str(s), str(m)) for s, m in data.get("validation", [])]
        return panel
