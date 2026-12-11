# ADR 007 — Memory design

## Context
The assistant must keep user context, previous questions and relevant past interactions across
turns in a session; long-term memory across sessions is a bonus.

## Decision
| Layer          | Implementation                                       | Why |
|----------------|------------------------------------------------------|-----|
| Session        | LangGraph `AsyncPostgresSaver`, keyed by `thread_id` | Durable multi-turn state. Also required for HITL pause/resume. |
| Context window | Summarisation node once messages exceed a token budget | Long sessions stay cheap and focused. |
| User context   | Profile from the auth token (role, department, clearance) | Personalisation and authorization from a trusted source. |
| Long-term      | `AsyncPostgresStore` with pgvector, namespace `(user_id, "memories")` | Facts and preferences extracted after each turn, recalled by similarity in later sessions. |

Long-term memory lives in Postgres, **not** Pinecone:
- User data stays separate from the company knowledge base.
- "Forget me" is a single delete scoped to one namespace.
- It shares the database we already run for checkpoints.

Memory writes are explicit graph nodes, so every update shows in the activity panel and in
LangSmith. Extracted memories are validated (no secrets, no PII beyond what the profile already
holds) before storage.

## Consequences
- Postgres becomes a required service (already needed for checkpoints).
- Memory extraction costs one cheap `worker` call per turn; it can be disabled by config.
