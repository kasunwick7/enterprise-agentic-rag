# ADR 011 — Local infrastructure with Docker Compose

## Context
Phase 5 adds three stateful services: Keycloak (identity), Redis (rate limits, turn locks) and
Postgres (checkpoints; long-term memory later). Developers need them running with one command,
without hand-made configuration, and without secrets in a public repository.

## Decision
- **`infra/compose.yaml`** runs `pgvector/pgvector:pg18`, `redis:8.12-alpine` and
  `quay.io/keycloak/keycloak:26.8.2` (pinned), each with a health check. `--wait` returns only
  when all three are healthy. Ports bind to **127.0.0.1 only**.
- **Generated secrets.** `uv run bank-dev-setup` writes `infra/.env` (database, Redis and
  Keycloak passwords, the UI client secret, the demo users' password) and
  `.streamlit/secrets.toml` (the UI's OIDC settings), all random, both git-ignored. Re-running
  never rotates existing secrets, because the data volumes were created with them.
- **Realm as code.** `infra/keycloak/helix-realm.json` (generated once, then edited as JSON)
  holds roles, clients, the user profile and demo users. Secrets enter through Keycloak's
  `${ENV}` placeholders at import. Import runs only when the realm doesn't exist yet.
- **One Postgres, two databases.** Keycloak gets its own database and login (init script), so
  neither the identity provider nor the assistant can read the other's tables.
- **The app reads `infra/.env` too** (`env_file=("infra/.env", ".env")`, the repo `.env`
  wins): starting the infrastructure switches the app to Keycloak, Postgres and Redis.
  Without it, the app falls back to static users, SQLite and in-process limits, so the
  offline tests and a quick start need no Docker.
- **Fixed issuer.** `KC_HOSTNAME=http://localhost:8080` makes every token carry the same `iss`,
  whether Keycloak is reached from the host or (Phase 11) from another container, which uses
  `AUTH__KEYCLOAK__INTERNAL_URL` for the JWKS only.

## Consequences
- Docker Desktop is required for the full stack (not for unit tests).
- Changing the realm file means recreating Keycloak's data:
  `docker compose -f infra/compose.yaml down -v`.
- Local URLs use `127.0.0.1`, not `localhost`. On Windows, `localhost` tries IPv6 first, and a
  refused IPv6 connection takes about 2 s, which is longer than the 0.5 s Redis timeout.
- psycopg's async driver cannot use Windows' default Proactor event loop. Entry points and
  tests run on the selector loop (`bank_assistant/aio.py`).
