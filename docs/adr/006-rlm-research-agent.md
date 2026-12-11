# ADR 006 — Recursive Language Model research agent

## Context
Some questions span many documents ("summarise all payment outages last year and find recurring
root causes"). Stuffing every document into one prompt is expensive, exceeds context limits and
degrades quality. The Recursive Language Model idea (Zhang & Khattab, 2025) is that the model
never sees the whole corpus: it writes code to explore it and recursively calls sub-models on
slices.

## Decision
The research agent is a LangGraph subgraph:

1. **plan:** the LLM writes a short Python search plan against a restricted API:
   `list_documents(filters)`, `search(query, filters, k)`, `read_section(doc_id, heading)`,
   `group_by(items, key)`.
2. **execute:** the plan is parsed to an AST and checked against an allowlist (no imports, no
   dunder attributes, no `open`/`exec`/`eval`), then run with a timeout. The API functions are
   already bound to the caller's permissions, so generated code cannot reach restricted data.
3. **map:** results are split into batches and fanned out with LangGraph's `Send` API to
   `analyze_batch` sub-agents running in parallel, capped by a semaphore to respect rate limits.
4. **recurse:** a sub-agent facing a batch that is still too large calls the research subgraph
   again with `depth + 1`. Maximum depth is 2, with a global budget of sub-calls.
5. **reduce:** findings are aggregated with their evidence ids and handed to the response agent.

## Consequences
- Every step is a visible node in LangSmith and the activity panel.
- In-process AST-validated execution is weaker isolation than a separate sandbox. We accept it
  here because the plan only orchestrates our own permission-bound functions. Free-form data
  analysis code runs in the isolated sandbox container instead (ADR 009).
