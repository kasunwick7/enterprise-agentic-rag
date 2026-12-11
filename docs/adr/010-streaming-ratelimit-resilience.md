# ADR 010 — Streaming, rate limiting and resilience

## Streaming
**Decision:** Server-Sent Events from FastAPI. Events are typed (`node_start`, `node_end`,
`tool_call`, `tool_result`, `retrieval`, `memory_update`, `validation`, `token`, `interrupt`,
`final`, `error`) and produced from LangGraph's
`astream(stream_mode=["updates", "messages", "custom"])`. HITL decisions go back through
`POST /v1/chat/{thread_id}/resume`.
**Why SSE over WebSockets:** traffic is one-way server → client; SSE is plain HTTP, proxy-friendly
and trivially consumed with `httpx` from Streamlit.

## Rate limiting
**Decision:** token bucket per user, stored in **Redis** and updated atomically by a Lua script,
so limits hold across multiple API replicas. An in-memory implementation backs tests. Capacity
and refill rate are configurable per role. Exceeding the limit returns HTTP 429 with
`Retry-After`.

## Resilience
**Decision:**
- A typed exception hierarchy (`AppError` and subclasses), mapped to RFC 9457 problem responses.
  Each error carries a safe user-facing message separate from internal detail.
- Retries with exponential backoff and jitter for transient errors only.
- A circuit breaker per external dependency (LLM, Pinecone, MCP, reranker).
- `asyncio.timeout` around every external call and tool.
- LLM fallbacks per slot (ADR 003).
- Graceful degradation, for example: Pinecone dense index down → sparse-only search with a
  notice; reranker down → fused order; MCP down → the agent continues without that tool.
- **Fault injection flags** (e.g. `FAULTS=pinecone_dense,mcp`) to demonstrate each path live.

## Consequences
- Redis becomes a required service in Compose.
- Fault injection code must never be active in production; it is disabled unless
  `ENVIRONMENT != prod`.
