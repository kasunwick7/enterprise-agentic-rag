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
- **The caller's identity (user, role, clearance) lives in the run `config`, not in state.** The
  LLM cannot write to config, so it cannot escalate its own privileges.
- **Failure isolation:** each sub-agent is a subgraph with private state and a narrow output
  schema. A node failure becomes an `errors` entry; the supervisor decides whether to retry,
  reroute, or degrade to a partial answer with a disclaimer. Transient errors use LangGraph
  `RetryPolicy`. This limits the "butterfly effect": one bad agent cannot corrupt shared state.
- Checkpointing via `AsyncPostgresSaver`, which session memory and HITL `interrupt()` require.

## Consequences
- More code than a prebuilt agent, but every hop is visible in LangSmith and the activity panel.
- The step budget and recursion limits must be tuned; too low truncates research, too high
  wastes free-tier quota.
