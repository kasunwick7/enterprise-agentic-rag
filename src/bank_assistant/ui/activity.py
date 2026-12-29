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
    "research_agent": "Research agent",
    "tool_agent": "Tool agent",
    "approval": "Human approval",
    "response_agent": "Response agent",
    "summarize_memory": "Memory summary",
    "recall_memory": "Recall saved notes",
    "save_memory": "Update saved notes",
    "input_guard": "Input guard",
    "refuse": "Refusal",
    "output_guard": "Output guard",
}

RunState = Literal["idle", "running", "paused", "completed", "failed"]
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
    title: str | None = None  # the server's label ("Research · analyse batch (depth 1)")
    task_id: str | None = None  # parallel runs of one node are told apart by task

    @property
    def label(self) -> str:
        return self.title or NODE_LABELS.get(self.node, self.node)

    @property
    def nested(self) -> bool:
        return "/" in self.node  # a step inside a subgraph (research)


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
class ToolRow:
    id: str
    tool: str
    message: str
    status: str = "started"  # started | completed | failed | awaiting approval
    args: str = ""
    error: str | None = None
    duration_ms: float | None = None


@dataclass
class ActivityPanel:
    state: RunState = "idle"
    active_node: str | None = None
    timeline: list[NodeRun] = field(default_factory=list)
    intent: str | None = None
    plan: list[str] = field(default_factory=list)  # routing messages
    searches: list[SearchRow] = field(default_factory=list)
    tools: list[str] = field(default_factory=list)  # tool-agent notes ("Working on: ...")
    tool_calls: list[ToolRow] = field(default_factory=list)
    research: list[tuple[str, str]] = field(default_factory=list)  # (status, message)
    research_code: str | None = None  # the exploration program, shown as code
    research_notes: list[str] = field(default_factory=list)  # facts the program computed
    approval: dict[str, Any] | None = None  # the action waiting for the user
    memory: list[str] = field(default_factory=list)
    validation: list[tuple[str, str]] = field(default_factory=list)  # (status, message)
    guards: list[tuple[str, str]] = field(default_factory=list)  # guardrail decisions
    resilience: list[tuple[str, str]] = field(default_factory=list)  # breakers, faults, budget
    response: str = "waiting"
    tokens: int = 0
    errors: list[str] = field(default_factory=list)

    def apply(self, event: dict[str, Any]) -> None:
        kind = event.get("event")
        if kind == "token":
            self.tokens += 1
            self.response = "streaming draft"
        elif kind == "approval":
            self.state = "paused"
            self.active_node = None
            self.approval = event.get("action")
            self.response = "waiting for your approval"
            row = self._tool_row(event.get("action") or {})
            row.status = "awaiting approval"
        elif kind == "final":
            self.state = "completed"
            self.approval = None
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
            self._tool(message, str(status), data)
        elif kind == "research":
            self.research.append((str(status), message))
            if data.get("code"):
                self.research_code = str(data["code"])
            if data.get("notes"):
                self.research_notes = [str(n) for n in data["notes"]]
        elif kind == "memory":
            self.memory.append(message)
        elif kind == "validation":
            self.validation.append((str(status), message))
        elif kind == "guard":
            self.guards.append((str(status), message))
        elif kind == "resilience":
            self.resilience.append((str(status), message))
        elif kind == "response":
            self.response = message
        elif kind == "error":
            self.errors.append(message)

    def _node(self, node: str, status: str, data: dict[str, Any]) -> None:
        task_id = data.get("task_id")
        if status == "started":
            self.active_node = node
            self.timeline.append(NodeRun(node, "started", title=data.get("label"), task_id=task_id))
            return
        for run in reversed(self.timeline):
            same = run.task_id == task_id if task_id and run.task_id else run.node == node
            if same and run.status == "started":
                run.status = status
                run.duration_ms = data.get("duration_ms")
                run.recovery = bool(data.get("recovery"))
                break
        if self.active_node == node:
            # Back to the enclosing node while a subgraph step finishes.
            self.active_node = node.split("/", 1)[0] if "/" in node else None

    def _tool(self, message: str, status: str, data: dict[str, Any]) -> None:
        if "id" not in data or data.get("approval") == "requested":
            if data.get("approval") != "requested":
                self.tools.append(message)
            return
        row = self._tool_row(data)
        if "args" in data:  # call started
            row.args = str(data["args"])
            row.message = message
            return
        row.status = status
        row.error = data.get("error")
        row.duration_ms = data.get("duration_ms")
        row.message = message

    def _tool_row(self, data: dict[str, Any]) -> ToolRow:
        rid, tool = str(data.get("id", "")), str(data.get("tool", ""))
        row = next((r for r in self.tool_calls if r.id == rid and r.tool == tool), None)
        if row is None:
            row = ToolRow(id=rid, tool=tool, message=str(data.get("summary") or tool))
            self.tool_calls.append(row)
        return row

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
        nested = ("timeline", "searches", "tool_calls")
        panel = cls(**{k: v for k, v in data.items() if k not in nested})
        panel.timeline = [NodeRun(**r) for r in data.get("timeline", [])]
        panel.searches = [SearchRow(**r) for r in data.get("searches", [])]
        panel.tool_calls = [ToolRow(**r) for r in data.get("tool_calls", [])]
        panel.validation = [(str(s), str(m)) for s, m in data.get("validation", [])]
        panel.research = [(str(s), str(m)) for s, m in data.get("research", [])]
        panel.guards = [(str(s), str(m)) for s, m in data.get("guards", [])]
        panel.resilience = [(str(s), str(m)) for s, m in data.get("resilience", [])]
        return panel
