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

## As built (Phase 7)

Code: `src/bank_assistant/research/` (`workspace.py`, `interpreter.py`, `graph.py`, `agent.py`,
`prompts.py`). The supervisor routes to it by setting `research_task` (a standalone research
question) for questions that need many documents at once; ordinary questions still use searches.

```
supervisor ─▶ research_agent ─▶ supervisor ─▶ response_agent
                  │
                  └─ research subgraph:
       START ─┬─(question)──▶ plan ─▶ explore ─▶ dispatch ═╦═▶ analyze ×N (Send, parallel) ─┐
              │                                            ║                                ├─▶ reduce
              └─(delegated slice)─────────────▶ dispatch ══╩═▶ delegate ×M ─────────────────┘
                                                                 └─ the same subgraph, depth + 1
```

**The workspace** (the API the generated program may call) is built per run from the parsed
corpus (`JsonDocumentStore`, the ingestion output) **already filtered to the caller's
clearance**: a viewer's program has no confidential document in scope to reach. It offers
`list_documents(type, department, service, root_cause, severity, tag, date_from, date_to)`,
`search(query, k, type)` (the real hybrid retriever, same clearance, at most 4 calls),
`read_section`, `group_by`, `count_by`, `collect(doc_id, *headings)` and `note(text)`. The
planner prompt includes an overview of the visible corpus (document types, counts, their real
section headings), so it does not guess headings.

**The interpreter** runs in-process (in a worker thread) with these protections:
- an AST allowlist: no imports, `def`, `class`, `while`, `try`, `with`, and no `_`-prefixed
  names or attributes;
- method calls only from a short safe list;
- a trace hook that counts executed lines (50,000) and checks a deadline, which stops runaway
  loops and comprehensions;
- `+`, `*`, `**` and method calls rewritten to helpers that refuse to build values over 10,000
  items or 100,000 characters (`[0] * 10**9`, doubling loops);
- a capped `range`, and format specs limited to simple number formats.

`search` is bridged back to the event loop with `run_coroutine_threadsafe`.

**Batching and recursion.**
- `dispatch` packs the selected sections, in order, into balanced batches of up to `batch_chars`
  (4,000) characters.
- Up to `max_batches` (3) batches are analysed directly, in parallel.
- Anything larger is split into at most `max_batches` groups, each researched one level deeper
  by the same subgraph (`delegate`).
- Material is dropped, and reported as dropped, only at `max_depth` (2). Capacity is therefore
  4,000 × 3³ = 108,000 characters, about 2.5 times the current corpus.

**Budgets:**
- `max_llm_calls` (16) counts every research LLM call across all levels. It is held in a context
  variable, which `Send` tasks and nested invocations inherit.
- `max_parallel` (3) concurrent sub-calls, for provider rate limits.
- `max_sections` (40) per program, and `timeout_s` (180) for the whole step.

**Evidence.**
- Analysts cite section ids (`S4`), and ids that do not exist are dropped.
- Each cited section becomes an `Evidence` item.
- The response prompt gets `<research_findings>` with the ids rewritten to the same `[n]`
  numbers as the documents, so the existing citation check validates research claims too.
- Research sections come first, up to `max_research_evidence` (24).
- The facts the program computed (counts, groupings) are passed as notes that need no citation.

**Degradation (each tested):**

| Failure | Result |
|---|---|
| A broken program | One repair attempt, then a plain `search(question)` program |
| The planner is down | A plain search |
| A batch fails | It is skipped, and the gap is recorded |
| Every batch is empty or failed | The selected sections go to the answer directly |
| The call budget runs out | The remaining batches are skipped, and the gap is recorded |
| The whole research node crashes | Its error handler queues an ordinary search for the same question |

The answer's notes say what was limited.

**Streaming.** ChatService streams with `subgraphs=True`. Subgraph tasks arrive with a namespace
and are shown nested under the research agent ("Research · analyse batch (depth 1)"). Parallel
runs are told apart by task id. Tokens are streamed only from the root namespace's
`response_agent`, so analyst JSON never reaches the chat. The activity panel adds a Research
section with the steps, the computed notes and the exploration program.

**Observed live** (Gemini 3.5 Flash-Lite, analyst):
- "Recurring root causes of 2026 incidents and the services they hit" took 9 documents and
  17 sections in 2 parallel batches, 4 LLM calls and 18 s, and gave 7 causes, each cited.
- With forced small batches (900 characters, 2 batches), 40 sections across 13 documents
  recursed to depth 2 in 12 LLM calls. It linked open action items to later repeats: the
  deferred pool sizing before INC-2026-0004, and the open certificate rotation before
  INC-2026-0015.

**Deviation from the decision:** `search` takes only one filter, the document type (added 30
December 2026 so that programs can find what review meetings concluded; an open search for
recurring causes returned only incident reports). Other metadata filtering is done by
`list_documents`, which is exact, while `search` covers what metadata cannot express.
