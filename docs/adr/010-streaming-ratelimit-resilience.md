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

**As built (Phase 9):** `resilience/{retry, breaker, faults, guard, deadline}.py`.

*One wrapper for every outside call* (`Dependency.call`): open breaker → refuse at once; else
inside a hard timeout, an injected fault if any, then the real call; the outcome goes to the
breaker. Failures surface as the caller's own error type (an `EmbeddingError` that is also a
`CircuitOpenError`), so every fallback written in Phases 2-7 applies unchanged. Wrapped:
dense and sparse queries, query embedding, the reranker, each model candidate of each slot,
the MCP transport and the Python sandbox. Ingestion is not wrapped: a batch job should see the
real error.

*Breakers:* 3 transient failures in a row open one for 30 s, then one trial call (half-open).
Only transient errors count; a 400, a refused tool or failing user code means the service
answered. Per process (each replica learns an outage within 3 calls; sharing state in Redis
would couple every call to Redis) and, for models, per **slot and candidate**
(`llm.router.primary`), so one agent's failures do not pause another's model. An open primary
sends the slot straight to its fallback. Measured live: a dead dense index cost the first turn
its timeouts; later turns skipped it and took 7.8 s.

*Fault injection* (`RESILIENCE__FAULTS`, or `PUT /v1/ops/faults` / the sidebar's "Resilience
drills" for admins): targets are hierarchical names (`retrieval.dense`, `llm.primary`,
`mcp:timeout`, `node.research_agent`, `vector_db`), modes `error | timeout | slow`, optional
`@rate`. Faults run through the real timeouts, retries, breakers and fallbacks. Refused in
prod three ways: settings validation, a disabled injector, and graph nodes not wrapped with it.

*The butterfly effect.* The failure we design against is not one component failing but one
failure spreading. Four ways it spreads here, and what stops each:
1. **Through shared state.** LangGraph discards a failed node's writes; each node's error
   handler records an `AgentError` and routes somewhere safe (ADR 004), so a crashed agent
   cannot leave half a result for the next one. Tested by crashing every agent in turn: each
   turn still ends with an answer (`test_resilience_flow.py`).
2. **Through retries.** Node retries only for transient errors, never for an open circuit or a
   spent budget, and never for nodes whose work is not idempotent (tools, the answer).
3. **Through time.** Node timeouts add up to more than the turn (60 + 60 + 180 + 180 > 240 s),
   so a slow research step could spend the whole turn and the *answer* would be what timed
   out: the user gets nothing for the work that succeeded. A turn deadline (5 s before the
   hard timeout) caps work before the answer at *time left minus `answer_reserve_s`* (60 s),
   the supervisor stops dispatching below `min_step_s`, and the output guard skips grounding
   or a rewrite rather than delay the answer. The input guard and supervisor are never capped:
   a starved security check would fail closed and refuse everything, and the supervisor is the
   node that decides to answer now.
4. **Through health checks.** Readiness returned 503 when any dependency failed. Every replica
   sees the same Pinecone outage, so the orchestrator would pull all of them, turning a
   degraded service into none. Now only the checkpointer (needed by every turn) makes the API
   not ready; anything else, including open breakers, reports `degraded` with 200.

Drills found two flaws in the first budget design, both fixed: the answer node kept a margin
as large as its reserve, so it got no time at all; and capping the input guard made a short
turn refuse the user. Live drills also showed that the planner had no backup model, so every
free-tier 503 silently downgraded a turn to a plain search (no research, no tools); it now
fails over to Gemma like the guard and answer slots.

## Consequences
- Redis becomes a required service in Compose.
- Fault injection code must never be active in production; it is disabled unless
  `ENVIRONMENT != prod`.
