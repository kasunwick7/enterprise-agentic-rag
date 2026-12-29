# ADR 007 — Memory design

## Context
The assistant must keep user context, previous questions and relevant past interactions across
turns in a session; long-term memory across sessions is a bonus.

## Decision
| Layer          | Implementation                                       | Why |
|----------------|------------------------------------------------------|-----|
| Session        | LangGraph checkpointer keyed by `<user_id>::<thread_id>`: SQLite until Phase 5, then `AsyncPostgresSaver` | Durable multi-turn state. Also required for HITL pause/resume. Scoping the key by user means a guessed thread id never exposes someone else's conversation. |
| Context window | Summarisation node once messages exceed a token budget | Long sessions stay cheap and focused. |
| User context   | Profile from the auth token (role, department, clearance) | Personalisation and authorization from a trusted source. |
| Long-term      | `AsyncPostgresStore` with pgvector, namespace `(user_id, "memories")` | Facts and preferences extracted after each turn, recalled by similarity in later sessions. |

Long-term memory lives in Postgres, **not** Pinecone:
- User data stays separate from the company knowledge base.
- "Forget me" is a single delete scoped to one namespace.
- It shares the database we already run for checkpoints.

The last answer's evidence (`previous_evidence`) is also kept, so a follow-up answered from
history is grounded in the same documents. Assistant messages carry their sources, so "[1]" in an
earlier answer can be resolved by later turns.

Memory writes are explicit graph nodes, so every update shows in the activity panel and in
LangSmith. Extracted memories are validated (no secrets, no PII beyond what the profile already
holds) before storage.

## Consequences
- Postgres becomes a required service (already needed for checkpoints).

## As built (Phase 5)
`MEMORY__CHECKPOINTER=postgres` uses `AsyncPostgresSaver` over a psycopg connection pool
(`autocommit`, `dict_row`, `prepare_threshold=0` so it also works behind PgBouncer), with the same
restricted serializer as SQLite. `setup()` creates and migrates the tables at startup. A live test
proves a conversation survives a restart (a new pool) and that deleting a thread removes it.

## As built (Phase 10): long-term memory
`memory/{models, store, extract, nodes}.py`, on LangGraph's `BaseStore` with the checkpointer's
backend (in-memory, SQLite, or Postgres with pgvector). A note is one short sentence of kind
`preference`, `fact` or `project`.

*Recall* (`recall_memory`, after the input guard). Preferences always apply: "prefers bullet
points" is never similar to a question about incidents, so similarity search would never find it.
Facts and projects are ranked by similarity, but only when there are more than `recall_k`; most
users cost one database read and no embedding call. If embeddings are down, the newest are used.

*Save* (`save_memory`, after the output guard). A cheap pattern gate decides whether the message says
anything about the user, so plain questions cost no model call. The `memory` model then proposes
add / update / delete against the existing notes, shown to it as M1, M2, ... so a made-up id cannot
touch anything. Updating instead of only adding is what keeps "moved to payments" from sitting
next to "works in cards".

*Memory poisoning* is the risk that is new here: one message can influence every later
conversation. What prevents it:
1. The extractor reads **only the user's own message**. Not the answer, documents or tool output:
   a poisoned document cannot plant a note, and restricted content cannot outlive the clearance it
   was read with.
2. The model proposes, code decides: card and identity numbers, secrets, instructions, links and
   **claims about role or access** are refused.
3. Notes are escaped data in the prompts, are never citable, and never grant anything. Role and
   clearance come from the token, every turn.
4. A refused message is never read for notes.

*Isolation.* `UserMemory` is the only code that builds a namespace, from a hash of the
authenticated id: store namespaces are dotted and matched by prefix, so a raw id containing a dot
could address someone else's notes. The API has no parameter for whose notes to read.

*Control.* "What I remember" in the sidebar lists the notes; users delete one or all of them
(`/v1/memories`). Notes are capped per user, oldest dropped first.

*Failure.* Both nodes are best effort. With the store down, the turn runs as for a new user and the
answer is not marked degraded; only the activity panel mentions it.

### Trade-offs
- The answer waits for `save_memory` when the gate opens (about one model call), because the write is
  a visible, traced node rather than a hidden background task.
- The gate is English only. A message in another language is answered but not remembered.
- Deleting notes does not rewrite old conversations: what was said there stays until that
  conversation is deleted, and its last checkpoint holds the notes recalled for it.
- Changing the embedding model or its dimensions needs the store's vector table rebuilt.
