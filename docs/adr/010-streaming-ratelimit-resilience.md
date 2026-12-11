# ADR 010 — Streaming, rate limiting and resilience

## Streaming
**Decision:** Server-Sent Events from FastAPI. Events are typed (`node_start`, `node_end`,
`tool_call`, `tool_result`, `retrieval`, `memory_update`, `validation`, `token`, `interrupt`,
`final`, `error`) and produced from LangGraph's
`astream(stream_mode=["updates", "messages", "custom"])`. HITL decisions go back through
`POST /v1/chat/{thread_id}/resume`.
**Why SSE over WebSockets:** traffic is one-way server → client; SSE is plain HTTP, proxy-friendly
and trivially consumed with `httpx` from Streamlit.

**As built (Phase 4):**
- FastAPI's native SSE (`response_class=EventSourceResponse` on a generator endpoint): keep-alive
  comments every 15 s and cancellation on client disconnect come built in. Disconnecting cancels
  the graph run.
- Four event types on the wire, `activity | token | final | error`, each with a sequence `id`.
  `activity` carries a `kind` (`node`, `routing`, `retrieval`, `tool`, `memory`, `validation`,
  `response`, `error`); `node` events come from LangGraph's `tasks` stream mode, so the panel's
  "active node" and per-node durations are exact.
- **Validate before streaming.** Once an SSE response starts, its status is 200. Everything that
  should be a 4xx (body schema, thread id, permission, a turn already running → 409) is checked
  in a dependency, before the response begins.
- One turn at a time per conversation (per-thread `asyncio.Lock`; Redis lock when scaled out),
  and a whole-turn timeout that ends the stream with a `turn_timeout` error event.
- Not resumable: after a dropped connection the client reloads the conversation from
  `GET /v1/threads/{id}/messages`. `final` is authoritative; tokens are a draft (ADR 009).

## Rate limiting
**Decision:** token bucket per user, stored in **Redis** and updated atomically by a Lua script,
so limits hold across multiple API replicas. An in-memory implementation backs tests. Capacity
and refill rate are configurable per role. Exceeding the limit returns HTTP 429 with
`Retry-After`.

**As built (Phase 5):** `limits/ratelimit.py`.
- **Buckets:** viewer 5 burst / 6 per min, analyst 10 / 12, admin 20 / 30.
- **Cost:** a chat turn costs 1, reads cost 0.1.
- **Key:** the user id, so the limit is per user, not per IP.
- **Lua script:** reads Redis's own `TIME`, so replicas with skewed clocks agree, and sets a
  TTL so idle buckets disappear.
- **Responses:** remaining budget in `X-RateLimit-Limit/Remaining`; a refusal is 429 with
  `Retry-After` (rounded up).
- **Redis down:** the limiter degrades to per-process buckets for 10 s at a time rather than
  failing open or closed.
- **Turn locks:** the same Redis also holds the one-turn-per-conversation locks
  (`SET NX PX`, token compare-and-delete on release, TTL = turn timeout + 30 s), with the
  same per-process fallback.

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
