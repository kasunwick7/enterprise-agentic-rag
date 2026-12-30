# ADR 012 — Enterprise tools, the analysis sandbox and human approval

## Context
Documents answer "what does the policy say". Staff also ask about live operations: is a
service degraded, how many payments failed on a date, which tickets are open. Administrators
want to act: block a card, close a ticket. Phase 6 adds three things:

- an **MCP server** with (fictional) enterprise data;
- a **Python analysis tool** for analysts;
- **admin tools** that change data, run only after a person approves them.

This is where an LLM agent can do real damage. It can leak data across roles, run hostile
code, or take an action nobody asked for. Each risk gets its own control, and no control
relies on the LLM behaving.

## Decision

### The MCP server is a separate process and a separate trust boundary
`uv run bank-mcp` serves streamable HTTP on `127.0.0.1:8100/mcp`, stateless, with JSON
responses. Each call stands alone, so the server can restart or scale without breaking
clients.

- **Data**: a seeded SQLite store (`data/state/enterprise.sqlite`, created on first start).
  It holds six services, a year of daily transaction statistics, tickets, cards and an audit
  log. It is deterministic and agrees with the knowledge base: failures spike on the dates of
  the corpus's incident reports, and post-incident tickets link to those incidents. Cards
  carry pseudonymous customer references and masked numbers, so no personal data exists.
- **Identity**: an *actor token*, a 60-second HS256 JWT carrying user, role, request id and,
  for writes, the approval digest. The API signs it with a secret only it and the MCP server
  hold. It travels in the MCP request's `_meta`, which code sets and the LLM never sees.
  - The user's Keycloak token is deliberately **not** forwarded ("token passthrough" is
    forbidden by the MCP spec). It is addressed to the API, and the MCP server, or anyone who
    stole it there, could replay it against the API.
  - Headers are not used for identity either: they are client-supplied input.
- **Authorization on the server**: every tool verifies the actor token and checks the role
  itself. A bug in the agent does not open the server.
- **Input validation**: arguments are typed. Service names are enums, card ids match a
  pattern, date ranges are capped at 92 days, and SQL uses bound parameters only.
- **Annotations**: read tools are `readOnlyHint`; writes are `destructiveHint`.

### Tools reach the LLM only through a reviewed allowlist
`tools/policy.py` maps each MCP tool to the permission it needs and to whether it needs
approval. The client lists the server's tools at runtime, caches them for 5 minutes, and
**ignores any tool not in the table**. A tool needs approval if the table says so **or** the
server does not mark it read-only. Both must agree a tool is harmless before it runs without
a person.

RBAC is enforced three times:

1. The **planner** and the tool agent are only told about the tools the role may use. A
   viewer's planner reads "no tools for this role", so it cannot plan a tool step.
2. The **executor** re-checks permission against the caller's `Principal`, from the runtime
   context, before running. This catches a model naming a tool it was never shown, whether
   from memory or a prompt injection. An unknown tool and a forbidden tool get the same
   answer.
3. The **MCP server** checks again on its side (above).

### The tool agent is a bounded ReAct loop
The supervisor's plan gains an optional `tool_task`: one standalone instruction with every
identifier and date the tool agent needs. The tool agent uses the `worker` model with the
role's tools bound, and has two budgets:

- `max_rounds` LLM calls per step;
- `max_calls_per_turn` tool calls per turn.

Results get ids `T1, T2, …`. The LLM sees them as tool messages. The response agent receives
them as escaped `<tool_result>` blocks, data like documents, and cites them as `[T1]`; the
citation check resolves those markers like `[n]`. A re-plan after weak search results never
repeats the tool step, which keeps a write from being requested twice.

### Analysis code runs in a throwaway container
`python_analysis` gets earlier results as `data["T1"]`, so the model computes on the real
numbers instead of retyping them. LLM-written code is untrusted, so it passes three layers:

1. **Static checks** (AST):
   - Only allow-listed imports: math, statistics, json, datetime, collections, itertools,
     functools, re, decimal, fractions, pandas, numpy.
   - No `open`, `eval`, `exec`, `__import__`, `getattr`/`setattr`, `type` and similar.
   - No name or attribute starting with `_`. This closes the `().__class__.__mro__` route.
   - No pandas or numpy file methods (`read_*`, `to_csv`, `load`).
2. **Restricted runner** in the sandbox: minimal builtins, and an import hook with the same
   allow-list.
3. **Isolation**: `docker run --rm` with the container `helix-sandbox:2` (in the Compose stack, a
   long-running container with the same limits: [ADR 014](014-containerised-deployment.md)):
   - No network: `--network none`.
   - Read-only root filesystem, plus a 16 MB noexec `/tmp`.
   - Resource caps: 256 MB memory, half a CPU, 64 processes.
   - `--cap-drop ALL`, `no-new-privileges`, user `nobody`.
   - The container is killed at the timeout.

Layers 1 and 2 can be bypassed in theory: CPython was never designed to sandbox itself.
Layer 3 is the boundary. `TOOLS__SANDBOX__MODE=local` runs layers 1 and 2 in a subprocess
for machines without Docker, and settings refuse it in `prod`.

### Writes pause the graph until a person decides (human in the loop)
- **The pause**: the tool loop never runs a tool that needs approval. It records a
  `pending_action` and ends the step, and the graph goes to the `approval` node, which calls
  `interrupt()`. Because the run is checkpointed (Postgres), the pause survives restarts and
  can wait.
- **Why approval is its own node**: on resume, LangGraph re-runs the interrupted node from its
  start. With `interrupt()` first in its own node, nothing before the pause can run twice.
- **The card**: the API ends the turn with an `approval` event instead of `final`. Its summary
  is built from the arguments by code, not written by the LLM.
- **While paused**: new messages get 409. `GET /threads/{id}/messages` returns the pending
  action, so the UI can restore the card after a reload.
- **The decision**: `POST /v1/threads/{id}/approval` takes `{approved, comment}` and nothing
  else. Extra fields are refused, and the decision applies to the action stored in the
  checkpoint, so a client cannot approve something other than what was shown. Its SSE stream
  continues the same turn and ends with `final`.
- **On approval**: the executor signs an actor token whose `approved` claim is
  `sha256(tool + canonical arguments)`. The MCP server runs the write only if the digest
  matches the exact call, and audits every attempt, allowed or refused.
- **On rejection**: a `ToolResult(approval="rejected")` is recorded; nothing reaches the
  server. The answer must say so: the response prompt forbids claiming an action happened
  unless its result has `status="ok"`.
- **Expiry**: an approval older than `TOOLS__APPROVAL_TTL_S` (15 min) counts as a rejection.

### Failure isolation
- MCP down: the catalog is empty and is retried after 15 s, not a full TTL. A call fails as
  a `ToolResult` with an error, and the answer carries a "tool calls failed" note.
- A crash in the tool agent or the approval node goes through their error handlers back to
  the supervisor, like the other agents (ADR 004).
- Health: `/health/ready` checks the MCP server (a fresh listing) and that the sandbox image
  exists.

## Consequences
- **What the user sees**: operational questions get numbers with citations to the exact tool
  call. Analysis is reproducible from the logged code and inputs, and every write has a
  person's yes and an audit record.
- **Self-approval**: the person who asked also approves. That is "human confirms", not four
  eyes. A second-approver rule (a different admin) would change `ApprovalNode`'s decision
  check and the API's resume authorization, not the flow.
- **Latency**: the sandbox adds about 0.5 s warm (2 s cold) per analysis. A pool of
  pre-started containers would cut that, at the cost of reuse risks.
- **One action at a time**: a turn requests at most one write. A batch ("block these five
  cards") would need a multi-action card. That is deliberately not built: every write gets
  its own decision.
- **Secret sharing**: the actor-token secret is shared between two services. Production would
  use asymmetric keys (API signs, MCP verifies with a public key), or mTLS plus a token
  exchange with the identity provider.
