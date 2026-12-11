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
- Memory extraction costs one cheap `worker` call per turn; it can be disabled by config.
