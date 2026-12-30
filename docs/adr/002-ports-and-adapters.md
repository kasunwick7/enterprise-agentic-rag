# ADR 002 — Ports and adapters

## Context
The system talks to many external services (LLM providers, Pinecone, a reranker, an MCP server,
Redis, Postgres, Keycloak). Each one can fail, be slow, be swapped, or be unavailable in tests.

## Decision
Every external dependency sits behind a small **port** (a `typing.Protocol`) owned by our domain
code. Concrete **adapters** implement the port (e.g. `PineconeDenseIndex`, `InMemoryDenseIndex`).
Wiring happens in one place (the FastAPI lifespan / a container module), never inside business
logic.

## Consequences
- Unit tests run against in-memory fakes: fast, offline, deterministic.
- Fault injection for the resilience demo is just another adapter (a wrapper that raises).
- Swapping a vendor touches one adapter, not the agents.
- Cost: one extra layer of indirection. We keep ports minimal (only the methods we use) so the
  layer stays thin.
