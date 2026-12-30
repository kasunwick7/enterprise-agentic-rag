# ADR 004 — Hand-built LangGraph supervisor graph

## Context
The assistant needs several specialised agents, transparent internal state for the UI, strict
authorization, and failure isolation between agents. Prebuilt agent libraries (e.g.
`deepagents`) are quick to start with but hide control flow we need to observe and secure.

## Decision
A hand-built `StateGraph`:

```
START → input_guard → load_memory → supervisor ─┬─▶ retrieval_agent ─┐
                                     ▲          ├─▶ research_agent (RLM subgraph)
                                     │          ├─▶ tool_agent ─▶ [HITL interrupt]
                                     └──────────┘   (loop until plan done / step budget)
          supervisor → response_agent → output_guard ─┬─▶ memory_write → END
                              ▲──── one regeneration ──┘
```

- The supervisor returns structured output (`intent`, `plan`, `next`) and routes with
  `Command(goto=…)`.
- State is typed with explicit reducers: `messages` (`add_messages`), `evidence` (dedupe by chunk
  id), `errors` (append-only), `step_count` (hard budget).
- **The caller's identity (user, role, clearance) lives in the runtime `context`, not in state.**
  Nodes act on LLM output and write state; context is set once by the caller, is read-only and
  is not stored in checkpoints, so the LLM cannot escalate its own privileges.
- **Failure isolation:** each sub-agent is a subgraph with private state and a narrow output
  schema. A node failure becomes an `errors` entry; the supervisor decides whether to retry,
  reroute, or degrade to a partial answer with a disclaimer. Transient errors use LangGraph
  `RetryPolicy`. This limits the "butterfly effect": one bad agent cannot corrupt shared state.
- Checkpointing via `AsyncPostgresSaver`, which session memory and HITL `interrupt()` require.

## Implementation notes (Phase 3)
- **Plan-and-execute supervisor.** One `router` call per turn produces intent + searches; later
  visits dispatch the plan in code (measured: 0.0 s) and call the LLM again only when evidence
  is weak (`max_replans`). A planner failure degrades to a search with the user's own words.
- **Error handlers, not try/except everywhere.** LangGraph 1.3 node `error_handler`s run after
  the node's `RetryPolicy` and `timeout` are exhausted. They must return `Command(goto=…)`: a plain
  update stops that branch. Each handler records an `AgentError` and routes somewhere safe; the
  response agent's handler emits a deterministic, cited fallback answer.
- **No node retry on the response agent:** tokens may already have streamed; model fallbacks
  handle provider failures inside the call instead.
- The retrieval agent is a single node with a narrow write set (`evidence`, `retrievals`,
  `errors`); the RLM research agent (Phase 7) will be the first real subgraph.
- Follow-ups answered from history reuse `previous_evidence`, so their citations still point to
  documents the model was actually shown.
- Checkpoint deserialisation is restricted to an allowlist of our state types.

## Consequences
- More code than a prebuilt agent, but every hop is visible in LangSmith and the activity panel.
- The step budget and recursion limits must be tuned; too low truncates research, too high
  wastes free-tier quota.
